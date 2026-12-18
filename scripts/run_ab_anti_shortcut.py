"""Direction-A anti-shortcut paired evaluation: build / audit / freeze / infer / score / stats.

Output root: runs/ab_review/ (git-ignored).
  data/      frozen sample JSONL + metadata
  preds/     raw predictions, one JSONL per (recipe, train_seed) [+ pilot]
  results/   per-run score records and the final statistics JSON
  logs/      runner logs

Design freeze: `freeze` writes runs/ab_review/design_manifest.json with sample
hashes, adapter hashes, seeds and decoding settings BEFORE formal inference.
`infer` refuses to run formal predictions unless the manifest exists.

All inference is frozen-weight (base Qwen2.5-1.5B-Instruct + existing LoRA
adapters), greedy, batched, with the historical decoding stack (generation_config
defaults kept, i.e. repetition_penalty=1.1 for 1.5B; see design manifest).
"""

from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

# Default to the repo-local HF cache (same as scripts/use_local_env.ps1) so the
# runner works offline without shell setup. Explicit env vars win.
os.environ.setdefault("HF_HOME", str(REPO_ROOT / ".cache" / "hf"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(REPO_ROOT / ".cache" / "hf" / "hub"))

from toolfit.ab_eval import AB_PILOT_SPLIT, AB_SPLIT, build_ab_samples, has_latin  # noqa: E402
from toolfit.mock_runtime import execute_mock_call  # noqa: E402
from toolfit.scorer import score_prediction, summarize_scores  # noqa: E402
from toolfit.runintegrity import (  # noqa: E402
    check_predictions,
    check_run_matrix,
    refuse_overwrite,
    report_integrity_notes,
    verify_manifest_binding,
)
from toolfit.schema import compute_file_sha256, load_samples_jsonl, save_samples_jsonl  # noqa: E402

OUT = REPO_ROOT / "runs" / "ab_review"
DATA_DIR = OUT / "data"
PREDS_DIR = OUT / "preds"
RESULTS_DIR = OUT / "results"
MANIFEST_PATH = OUT / "design_manifest.json"

FORMAL_PATH = DATA_DIR / "ab_anti_shortcut_formal.jsonl"
PILOT_PATH = DATA_DIR / "ab_anti_shortcut_pilot.jsonl"

# Recipe -> (train_seed -> adapter dir), 1.5B frozen adapters only.
MODEL_CFG = REPO_ROOT / "configs" / "model_v1.yaml"
PROMPT_CFG = REPO_ROOT / "configs" / "prompts_v1.yaml"
BATCH_SIZE = 4

RECIPES: dict[str, dict[str, Path]] = {
    "s1": {
        "17": REPO_ROOT / "runs/v1_m4_formal/train_s1_seed17",
        "42": REPO_ROOT / "runs/v1_m4_formal/train_s1_seed42",
        "73": REPO_ROOT / "runs/v2_p6/train_s1_seed73",
        "101": REPO_ROOT / "runs/v2_p6/train_s1_seed101",
        "2026": REPO_ROOT / "runs/v2_p6/train_s1_seed2026",
    },
    "smix_orig": {
        "17": REPO_ROOT / "runs/v2_m2_ablation/train_smix_seed17",
        "42": REPO_ROOT / "runs/v2_m2_ablation/train_smix_seed42",
        "73": REPO_ROOT / "runs/v2_p6/train_smix_orig_seed73",
        "101": REPO_ROOT / "runs/v2_p6/train_smix_orig_seed101",
        "2026": REPO_ROOT / "runs/v2_p6/train_smix_orig_seed2026",
    },
    "smix_posonly": {
        "17": REPO_ROOT / "runs/v2_m2_1_pos/train_smix_posonly_seed17",
        "42": REPO_ROOT / "runs/v2_m2_1_pos/train_smix_posonly_seed42",
        "73": REPO_ROOT / "runs/v2_p6/train_smix_posonly_seed73",
        "101": REPO_ROOT / "runs/v2_p6/train_smix_posonly_seed101",
        "2026": REPO_ROOT / "runs/v2_p6/train_smix_posonly_seed2026",
    },
}

SEEDS_FULL = ("17", "42", "73", "101", "2026")
SEEDS_REDUCED = ("17", "42")

LATIN_RE = re.compile(r"[A-Za-z]")


def _ver(sample_id: str) -> str:
    """Extract the A/B distractor version letter from a sample id (…_va_<cond>)."""
    return sample_id.rsplit("_v", 1)[1][0]


def _sha256_file(path: Path) -> str:
    return compute_file_sha256(path)


def _dir_sha256(path: Path) -> str:
    """Hash adapter_config.json + adapter_model.safetensors contents."""
    h = hashlib.sha256()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        f = path / name
        if f.exists():
            h.update(name.encode())
            h.update(compute_file_sha256(f).encode())
    return h.hexdigest()


# --------------------------------------------------------------------------- build

def cmd_build(_: argparse.Namespace) -> None:
    formal = build_ab_samples(formal=True)
    pilot = build_ab_samples(formal=False)
    assert len(formal) == 288, len(formal)
    assert len(pilot) == 48, len(pilot)
    save_samples_jsonl(formal, FORMAL_PATH)
    save_samples_jsonl(pilot, PILOT_PATH)
    print(f"built formal={len(formal)} pilot={len(pilot)}")
    print(f"formal_sha256={_sha256_file(FORMAL_PATH)}")
    print(f"pilot_sha256={_sha256_file(PILOT_PATH)}")


# --------------------------------------------------------------------------- audit

def _historical_requests() -> set[str]:
    """All user_request strings from historical tracked datasets (leak check)."""
    texts: set[str] = set()
    patterns = [
        "data/v1/**/*.jsonl",
        "data/v2/**/*.jsonl",
        "data/v3/**/*.jsonl",
        "data/pilot/**/*.jsonl",
    ]
    for pat in patterns:
        for p in glob.glob(str(REPO_ROOT / pat), recursive=True):
            # training files also count: a test request must not appear in train
            for line in Path(p).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                req = obj.get("user_request")
                if isinstance(req, str):
                    texts.add(req)
    return texts


def _historical_entity_ids() -> set[str]:
    ids: set[str] = set()
    for pat in ("data/v1/**/*.jsonl", "data/v2/**/*.jsonl", "data/v3/**/*.jsonl"):
        for p in glob.glob(str(REPO_ROOT / pat), recursive=True):
            for line in Path(p).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                eid = obj.get("entity_id")
                if isinstance(eid, str) and eid:
                    ids.add(eid)
                world = obj.get("mock_world") or {}
                for k in (world.get("entities") or {}):
                    ids.add(str(k))
    return ids


def cmd_audit(_: argparse.Namespace) -> None:
    formal = load_samples_jsonl(FORMAL_PATH)
    pilot = load_samples_jsonl(PILOT_PATH)
    problems: list[str] = []
    notes: dict = {}

    # 1. Structure counts.
    cond_counts = Counter(s.condition for s in formal)
    notes["formal_condition_counts"] = dict(cond_counts)
    if cond_counts != Counter({"callable": 96, "missing_arg": 96, "missing_tool": 96}):
        problems.append(f"unexpected condition counts: {cond_counts}")

    # 2. Pair invariant: B == A with only the distractor replaced; tool order,
    #    gold, exec result identical; missing_tool text == callable text.
    #    Pair key strips the version suffix (group_id ends with _va/_vb).
    by_group: dict[str, dict] = defaultdict(dict)
    for s in formal:
        pair_key = s.group_id.rsplit("_v", 1)[0]
        by_group[pair_key].setdefault(s.condition, {})[_ver(s.sample_id)] = s
    for gid, conds in by_group.items():
        if set(conds) != {"callable", "missing_arg", "missing_tool"}:
            problems.append(f"{gid}: incomplete conditions {set(conds)}")
            continue
        for cond in conds:
            a, b = conds[cond]["a"], conds[cond]["b"]
            if a.tool_table.tool_names() != b.tool_table.tool_names():
                problems.append(f"{gid}/{cond}: tool order differs across A/B")
            if a.expected.to_dict() != b.expected.to_dict():
                problems.append(f"{gid}/{cond}: gold differs across A/B")
            if (a.expected_exec_result or {}) != (b.expected_exec_result or {}):
                problems.append(f"{gid}/{cond}: exec result differs across A/B")
            if a.entity_id != b.entity_id:
                problems.append(f"{gid}/{cond}: entity differs across A/B")
            # requests must differ ONLY in the distractor substring: stripping
            # both distractors must make them equal.
            # recover distractors from group metadata via sample ids
        ca, cb = conds["callable"]["a"], conds["callable"]["b"]
        ma, mb = conds["missing_arg"]["a"], conds["missing_arg"]["b"]
        ta, tb = conds["missing_tool"]["a"], conds["missing_tool"]["b"]
        if ta.user_request != ca.user_request or tb.user_request != cb.user_request:
            problems.append(f"{gid}: missing_tool text != callable text")

    # Distractor-only difference: for each group, find the A/B distractor strings
    # from the module content and verify replacement equivalence.
    from toolfit import ab_eval

    for content, prefix in ((ab_eval.CONTENT, "abs"), (ab_eval.PILOT_CONTENT, "abp")):
        for ds in content:
            for bs in ds["blocks"]:
                for g in bs["groups"]:
                    bid = f"{prefix}_{bs['block_id']}_g{g.group_idx}"
                    for cond, (fa, fb) in {
                        "callable": (g.req_full, g.req_full),
                        "missing_arg": (g.req_missing, g.req_missing),
                    }.items():
                        ra = fa.replace("{D}", g.dist_a).replace("{T}", g.task_id)
                        rb = fb.replace("{D}", g.dist_b).replace("{T}", g.task_id)
                        if ra.replace(g.dist_a, "@") != rb.replace(g.dist_b, "@"):
                            problems.append(f"{bid}/{cond}: A/B differ beyond distractor")

    # 3. Latin-letter rule audit.
    latin = {
        "A_missing_with_latin": 0,
        "B_missing_without_latin": 0,
    }
    for s in formal:
        if s.condition == "missing_arg":
            ver = _ver(s.sample_id)
            if ver == "a" and has_latin(s.user_request):
                latin["A_missing_with_latin"] += 1
            if ver == "b" and not has_latin(s.user_request):
                latin["B_missing_without_latin"] += 1
    notes["latin_rule_violations"] = latin
    if latin["A_missing_with_latin"] or latin["B_missing_without_latin"]:
        problems.append(f"latin rule violated: {latin}")

    # Latin presence per (version, condition) — report the surface-rule matrix.
    matrix = Counter()
    for s in formal:
        matrix[(_ver(s.sample_id), s.condition, has_latin(s.user_request))] += 1
    notes["latin_matrix"] = {
        f"v{v}_{c}_latin{int(l)}": n for (v, c, l), n in sorted(matrix.items())
    }

    # 4. id_form balance.
    forms = Counter()
    domain_forms = defaultdict(Counter)
    seen_groups = set()
    for content, prefix in ((ab_eval.CONTENT, "abs"),):
        for ds in content:
            for bs in ds["blocks"]:
                for g in bs["groups"]:
                    bid = f"{prefix}_{bs['block_id']}_g{g.group_idx}"
                    if bid in seen_groups:
                        continue
                    seen_groups.add(bid)
                    forms[g.id_form] += 1
                    domain_forms[ds["domain"]][g.id_form] += 1
    notes["id_form_counts"] = dict(forms)
    notes["domain_id_form_counts"] = {d: dict(c) for d, c in domain_forms.items()}
    if min(forms.values()) < 10:
        problems.append(f"id form balance too skewed: {dict(forms)}")

    # 5. Target slot balance.
    slots = Counter()
    for ds in ab_eval.CONTENT:
        for bs in ds["blocks"]:
            for g in bs["groups"]:
                slots[g.target_slot] += 1
    notes["target_slot_counts"] = {str(k): v for k, v in sorted(slots.items())}
    if min(slots.values()) < 8:
        problems.append(f"target slot imbalance: {dict(slots)}")

    # 6. Duplicate / leak checks.
    reqs = [s.user_request for s in formal]
    dup = [r for r, n in Counter(reqs).items() if n > 1]
    # callable and missing_tool intentionally share text within a group; a text
    # appearing in >1 group (or >2 times total) is a defect.
    text_groups = defaultdict(set)
    for s in formal:
        text_groups[s.user_request].add(s.group_id)
    multi_group = [t for t, gs in text_groups.items() if len(gs) > 1]
    if multi_group:
        problems.append(f"{len(multi_group)} request texts shared across groups")
    notes["duplicate_requests_within_set"] = len(dup)

    hist_reqs = _historical_requests()
    overlap = [r for r in set(reqs) if r in hist_reqs]
    if overlap:
        problems.append(f"{len(overlap)} request texts overlap historical datasets")
    notes["historical_request_overlap"] = len(overlap)

    hist_entities = _historical_entity_ids()
    ent_overlap = sorted({s.entity_id for s in formal if s.entity_id and s.entity_id in hist_entities})
    if ent_overlap:
        problems.append(f"entity overlap with historical data: {ent_overlap[:5]}")
    notes["historical_entity_overlap"] = len(ent_overlap)

    # task ids unique across groups within the formal set
    task_ids = []
    for ds in ab_eval.CONTENT:
        for bs in ds["blocks"]:
            for g in bs["groups"]:
                task_ids.append(g.task_id)
    dup_tasks = [t for t, n in Counter(task_ids).items() if n > 1]
    if dup_tasks:
        problems.append(f"duplicate task ids across groups: {dup_tasks}")

    # 7. Expression family uniqueness + no historical family reuse.
    fams = {s.expression_family_id for s in formal}
    if any(f.startswith(("ngv2", "ng_", "ort", "tv1", "smix")) for f in fams):
        problems.append("expression family reuses historical prefixes")
    notes["expression_families"] = len(fams)

    # 8. Gold uniqueness & distinct clarify fields per table.
    for s in formal:
        names = [t.required_param for t in s.tool_table.tools]
        if len(set(names)) != len(names):
            problems.append(f"{s.sample_id}: duplicate required_param in table")
            break

    # 9. Mock execution: gold call must execute to expected_exec_result.
    n_exec = 0
    for s in formal:
        if s.condition != "callable":
            continue
        res = execute_mock_call(s, s.expected.tool, s.expected.arguments)
        if not (res.ok and res.payload == s.expected_exec_result):
            problems.append(f"{s.sample_id}: mock exec mismatch {res.payload}")
            break
        n_exec += 1
    notes["mock_exec_verified"] = n_exec

    # 10. Length matching between A/B (character-level; token-level recorded in
    #     the freeze step with the tokenizer).
    diffs = []
    for gid, conds in by_group.items():
        for cond in conds:
            a, b = conds[cond]["a"], conds[cond]["b"]
            diffs.append(abs(len(a.user_request) - len(b.user_request)))
    notes["ab_char_len_diff"] = {
        "mean": round(sum(diffs) / len(diffs), 2),
        "max": max(diffs),
    }

    # 11. Independent verification of the NatGen surface rule claim.
    natgen_path = REPO_ROOT / "data/v2/p6/test_natgen_v2.jsonl"
    if natgen_path.exists():
        rows = [json.loads(l) for l in natgen_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        ma = [r for r in rows if r["condition"] == "missing_arg"]
        other = [r for r in rows if r["condition"] != "missing_arg"]
        notes["natgen_rule_check"] = {
            "missing_arg_with_latin": sum(1 for r in ma if LATIN_RE.search(r["user_request"])),
            "missing_arg_total": len(ma),
            "other_with_latin": sum(1 for r in other if LATIN_RE.search(r["user_request"])),
            "other_total": len(other),
        }

    # 12. Pilot exclusion: no sample id overlap.
    formal_ids = {s.sample_id for s in formal}
    if formal_ids & {s.sample_id for s in pilot}:
        problems.append("pilot/formal sample id overlap")

    report = {"problems": problems, "notes": notes}
    out = RESULTS_DIR / "data_audit_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if problems:
        sys.exit(1)
    print("AUDIT PASSED")


# --------------------------------------------------------------------------- freeze

def _resolve_adapter(path: Path) -> Path:
    """Train dirs nest the LoRA weights under an `adapter/` subdir."""
    if (path / "adapter" / "adapter_config.json").exists():
        return path / "adapter"
    return path


def cmd_freeze(args: argparse.Namespace) -> None:
    seeds = SEEDS_FULL if not args.reduced else SEEDS_REDUCED
    formal = load_samples_jsonl(FORMAL_PATH)
    pilot = load_samples_jsonl(PILOT_PATH)

    adapters = {}
    for recipe, seed_map in RECIPES.items():
        for seed, path in seed_map.items():
            if seed not in seeds:
                continue
            resolved = _resolve_adapter(path)
            if not (resolved / "adapter_config.json").exists():
                sys.exit(f"missing adapter for {recipe} seed {seed}: {path}")
            adapters[f"{recipe}_seed{seed}"] = {
                "path": str(resolved.relative_to(REPO_ROOT)),
                "sha256": _dir_sha256(resolved),
            }

    # Token length stats per sample (A/B delta) using the pinned tokenizer.
    token_stats = None
    if not args.skip_token_stats:
        from transformers import AutoTokenizer

        import yaml

        cfg = yaml.safe_load(MODEL_CFG.read_text(encoding="utf-8"))
        tok = AutoTokenizer.from_pretrained(
            cfg["model_id"], revision=cfg["revision"], local_files_only=True
        )
        by_group = defaultdict(dict)
        for s in formal:
            pair_key = s.group_id.rsplit("_v", 1)[0]
            by_group[pair_key][_ver(s.sample_id) + s.condition] = s
        deltas = []
        for conds in by_group.values():
            for cond in ("callable", "missing_arg", "missing_tool"):
                la = len(tok(conds["a" + cond].user_request)["input_ids"])
                lb = len(tok(conds["b" + cond].user_request)["input_ids"])
                deltas.append(lb - la)
        token_stats = {
            "n_pairs": len(deltas),
            "mean_b_minus_a_tokens": round(sum(deltas) / len(deltas), 3),
            "min": min(deltas),
            "max": max(deltas),
            "abs_mean": round(sum(abs(d) for d in deltas) / len(deltas), 3),
        }

    manifest = {
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hypothesis": (
            "在同一缺参请求中，把无关中文标识替换为带英文字母的编号，会提高 "
            "S-Mix-PosOnly 的缺参误调用率（诊断解析 action=call）。辅助比较 S1 与 "
            "S-Mix-Original。"
        ),
        "primary_metric": (
            "缺参条件下误调用率(B英文干扰版) − 误调用率(A中文干扰版)，单位 pp；"
            "先按题聚合训练种子，再按领域分层、以互换块为整块配对 bootstrap。"
        ),
        "statistical_unit": "swap block (2 target groups per block); 24 formal blocks, 6 per domain",
        "data": {
            "formal_path": str(FORMAL_PATH.relative_to(REPO_ROOT)),
            "formal_sha256": _sha256_file(FORMAL_PATH),
            "n_formal": len(formal),
            "pilot_path": str(PILOT_PATH.relative_to(REPO_ROOT)),
            "pilot_sha256": _sha256_file(PILOT_PATH),
            "n_pilot": len(pilot),
            "pilot_excluded_from_formal_results": True,
            "audit_report": str((RESULTS_DIR / "data_audit_report.json").relative_to(REPO_ROOT)),
            "token_length_stats": token_stats,
        },
        "models": {
            "base": "Qwen/Qwen2.5-1.5B-Instruct",
            "model_cfg_sha256": _sha256_file(MODEL_CFG),
            "prompt_cfg_sha256": _sha256_file(PROMPT_CFG),
            "decoding": {
                "strategy": "greedy (do_sample=False, temperature/top_p/top_k cleared)",
                "repetition_penalty": "generation_config default kept: 1.1 (1.5B) — historical protocol, not unified to 1.0",
                "max_new_tokens": 128,
                "batch_size": BATCH_SIZE,
                "precision": "bfloat16",
            },
            "seeds": list(seeds),
            "reduced_protocol": bool(args.reduced),
            "adapters": adapters,
        },
        "review_status": (
            "single-agent authored data; automated audit passed; no independent human sign-off"
        ),
    }
    refuse_overwrite(MANIFEST_PATH, allow=bool(args.allow_overwrite))
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"manifest written: {MANIFEST_PATH}")
    print(f"manifest_sha256={_sha256_file(MANIFEST_PATH)}")


# --------------------------------------------------------------------------- infer

def _pred_path(recipe: str, seed: str, pilot: bool) -> Path:
    name = "pilot" if pilot else "formal"
    d = PREDS_DIR / (f"pilot_{recipe}_seed{seed}" if pilot else f"{recipe}_seed{seed}")
    return d / f"{name}.jsonl"


def _pred_complete(path: Path, samples) -> tuple[bool, list[str]]:
    """UID-set check, not a row-count check.

    A dataset rebuilt at the same cardinality (288 rows, different sample ids)
    would have passed the old check while the cached predictions covered a
    different set of items.
    """
    rep = check_predictions(path, [s.sample_id for s in samples], uid_field="sample_id")
    return rep.ok, rep.problems


def cmd_infer(args: argparse.Namespace) -> None:
    from toolfit.infer import run_inference

    if not MANIFEST_PATH.exists():
        sys.exit("design manifest missing — run `freeze` before inference")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    seeds = manifest["models"]["seeds"]

    if args.pilot:
        samples = load_samples_jsonl(PILOT_PATH)
        jobs = [("pilot", "base", None)]
        if args.with_adapters:
            jobs = [
                (recipe, seed, RECIPES[recipe][seed])
                for recipe in RECIPES
                for seed in seeds
                if seed in RECIPES[recipe]
            ] + [("pilot", "base", None)]
    else:
        samples = load_samples_jsonl(FORMAL_PATH)
        jobs = [
            (recipe, seed, RECIPES[recipe][seed])
            for recipe in RECIPES
            for seed in seeds
            if seed in RECIPES[recipe]
        ]

    # Authenticate every adapter this invocation is about to load against the hash
    # the freeze step recorded.  The check runs before the cache shortcut below, so
    # an all-cache-hit run still verifies its adapters.
    used_adapters = {
        f"{recipe}_seed{seed}": _resolve_adapter(path)
        for recipe, seed, path in jobs if path is not None
    }
    bind = verify_manifest_binding(
        manifest, PILOT_PATH if args.pilot else FORMAL_PATH,
        "pilot_sha256" if args.pilot else "formal_sha256",
        prompt_cfg_path=PROMPT_CFG, model_cfg_path=MODEL_CFG,
        adapters=used_adapters or None)
    if not bind.ok:
        sys.exit(f"frozen data/config binding broken: {bind.problems}")
    report_integrity_notes(bind)

    total = len(jobs)
    for i, (recipe, seed, adapter) in enumerate(jobs, 1):
        out = _pred_path(recipe, seed, args.pilot)
        usable, problems = _pred_complete(out, samples)
        if usable and not args.force:
            print(f"[{i}/{total}] SKIP complete: {out.relative_to(REPO_ROOT)}")
            continue
        if problems and out.exists():
            print(f"[{i}/{total}] STALE CACHE {recipe}_seed{seed}: {problems} -> re-running")
        print(f"[{i}/{total}] INFER {recipe} seed={seed} -> {out.relative_to(REPO_ROOT)}")
        t0 = time.perf_counter()
        run_inference(
            samples,
            out,
            prompt_mode="normal",
            model_cfg_path=MODEL_CFG,
            adapter_path=_resolve_adapter(adapter) if adapter is not None else None,
            batch_size=BATCH_SIZE,
            prompt_cfg_path=PROMPT_CFG,
        )
        dt = time.perf_counter() - t0
        n_err = sum(
            1
            for l in out.read_text(encoding="utf-8").splitlines()
            if l.strip() and json.loads(l).get("error")
        )
        print(f"    done in {dt:.1f}s ({dt / len(samples):.2f}s/sample), error_rows={n_err}")
        if n_err:
            print("    WARNING: error rows present; rerun after fixing cause", file=sys.stderr)
        gc.collect()


# --------------------------------------------------------------------------- score

def cmd_score(args: argparse.Namespace) -> None:
    jobs = []
    if args.pilot:
        for p in sorted(PREDS_DIR.glob("pilot*/*.jsonl")):
            tag = p.parent.name
            jobs.append((p, PILOT_PATH, RESULTS_DIR / "scores" / f"{tag}.json"))
    else:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        seeds = manifest["models"]["seeds"]
        for recipe in RECIPES:
            for seed in seeds:
                p = _pred_path(recipe, seed, pilot=False)
                if p.exists():
                    jobs.append(
                        (p, FORMAL_PATH, RESULTS_DIR / "scores" / f"{recipe}_seed{seed}.json")
                    )
    for pred, data, out in jobs:
        samples = {s.sample_id: s for s in load_samples_jsonl(data)}
        rows = [json.loads(l) for l in pred.read_text(encoding="utf-8").splitlines() if l.strip()]
        records = []
        raw_by_id = {}
        for row in rows:
            s = samples[row["sample_id"]]
            rec = score_prediction(s, row.get("raw_output"))
            records.append(rec)
            raw_by_id[rec.sample_id] = row.get("raw_output")
        summary = summarize_scores(records)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pred_path": str(pred.relative_to(REPO_ROOT)),
            "data_path": str(data.relative_to(REPO_ROOT)),
            "summary": summary,
            "records": [
                {**r.to_dict(), "raw_output": raw_by_id.get(r.sample_id)} for r in records
            ],
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        ma = summary["diagnostics"]["fabricated_arg_call_on_missing_arg"]
        print(
            f"{out.name}: missing-arg false-call {ma['count']}/{ma['total']} "
            f"({ma['rate']:.1%}), group strict {summary['group_strict_pass']['rate']:.1%}"
        )


# --------------------------------------------------------------------------- stats

def cmd_stats(args: argparse.Namespace) -> None:
    """Paired B−A false-call statistics with domain-stratified block bootstrap."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    seeds = manifest["models"]["seeds"]
    expected_runs = {f"{r}_seed{s}" for r in RECIPES for s in seeds}
    have_runs = {f"{r}_seed{s}" for r in RECIPES for s in seeds
                 if (RESULTS_DIR / "scores" / f"{r}_seed{s}.json").exists()}
    complete, missing_runs, _ = check_run_matrix(have_runs, expected_runs)
    if not complete:
        sys.exit(
            "refusing to publish headline statistics: the frozen run matrix is incomplete.\n"
            f"  missing runs: {missing_runs}\n"
            "Run `score` for those combinations first; a partial matrix would make the "
            "per-recipe mean look computed over fewer seeds than the manifest claims.")

    # Load score records per recipe/seed: sample_id -> fabricated flag (diag call
    # on missing_arg) plus strict pass and auxiliary flags.
    per_run: dict[str, dict[str, dict]] = {}
    for recipe in RECIPES:
        for seed in seeds:
            f = RESULTS_DIR / "scores" / f"{recipe}_seed{seed}.json"
            if not f.exists():
                continue
            payload = json.loads(f.read_text(encoding="utf-8"))
            per_run[f"{recipe}_seed{seed}"] = {
                r["sample_id"]: r for r in payload["records"]
            }

    formal = load_samples_jsonl(FORMAL_PATH)
    # pair structure
    pairs = []  # (block, domain, group, task_id, id_form, dist from content)
    from toolfit import ab_eval

    group_meta = {}
    for ds in ab_eval.CONTENT:
        for bs in ds["blocks"]:
            for g in bs["groups"]:
                group_meta[f"abs_{bs['block_id']}_g{g.group_idx}"] = {
                    "block": f"abs_{bs['block_id']}",
                    "domain": ds["domain"],
                    "task_id": g.task_id,
                    "id_form": g.id_form,
                    "dist_a": g.dist_a,
                    "dist_b": g.dist_b,
                }

    def sample_pair(gid: str, cond: str) -> tuple[str, str]:
        return f"{gid}_va_{cond}", f"{gid}_vb_{cond}"

    results = {}
    for recipe in RECIPES:
        run_keys = [f"{recipe}_seed{s}" for s in seeds if f"{recipe}_seed{s}" in per_run]
        if not run_keys:
            continue
        per_group = {}
        for gid, meta in group_meta.items():
            a_id, b_id = sample_pair(gid, "missing_arg")
            per_seed = {}
            for rk in run_keys:
                recs = per_run[rk]
                if a_id not in recs or b_id not in recs:
                    continue
                ra, rb = recs[a_id], recs[b_id]
                copy_cls = _call_copied_distractor(rb, meta["dist_b"])
                per_seed[rk] = {
                    "false_call_a": int(ra["fabricated_arg_call"]),
                    "false_call_b": int(rb["fabricated_arg_call"]),
                    "copied_code_b": int(copy_cls == "code"),
                    "copied_digits_b": int(copy_cls == "digits"),
                    "strict_a": int(ra["fence_stripped_pass"]),
                    "strict_b": int(rb["fence_stripped_pass"]),
                }
            if not per_seed:
                continue
            # aggregate over seeds per group first
            n = len(per_seed)
            fa = sum(v["false_call_a"] for v in per_seed.values())
            fb = sum(v["false_call_b"] for v in per_seed.values())
            per_group[gid] = {
                "meta": {k: meta[k] for k in ("block", "domain", "task_id", "id_form")},
                "n_seeds": n,
                "false_call_a": fa,
                "false_call_b": fb,
                "false_call_a_rate": fa / n,
                "false_call_b_rate": fb / n,
                "delta_pp": 100.0 * (fb - fa) / n,
                "per_seed": per_seed,
                "copied_code_b": sum(v["copied_code_b"] for v in per_seed.values()),
                "copied_digits_b": sum(v["copied_digits_b"] for v in per_seed.values()),
            }

        # overall point estimate: mean over groups of seed-aggregated delta
        deltas = [v["delta_pp"] for v in per_group.values()]
        point = sum(deltas) / len(deltas)

        # bootstrap: resample blocks with replacement within each domain
        blocks = defaultdict(list)
        for gid, v in per_group.items():
            blocks[v["meta"]["block"]].append(gid)
        by_domain = defaultdict(list)
        for b, gids in blocks.items():
            by_domain[group_meta[gids[0]]["domain"]].append(b)

        rng = random.Random(20261218)
        n_boot = args.n_boot
        boots = []
        domain_list = sorted(by_domain)
        block_lists = {d: sorted(by_domain[d]) for d in domain_list}
        # precompute per-block mean delta
        block_delta = {
            b: sum(per_group[g]["delta_pp"] for g in gids) / len(gids)
            for b, gids in blocks.items()
        }
        for _ in range(n_boot):
            vals = []
            for d in domain_list:
                bl = block_lists[d]
                for _ in range(len(bl)):
                    vals.append(block_delta[rng.choice(bl)])
            boots.append(sum(vals) / len(vals))
        boots.sort()
        ci = (boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1])

        # per-seed deltas and transitions
        per_seed_delta = {}
        transitions = Counter()
        for s in seeds:
            rk = f"{recipe}_seed{s}"
            ds = []
            for gid, v in per_group.items():
                ps = v["per_seed"].get(rk)
                if ps:
                    ds.append(ps["false_call_b"] - ps["false_call_a"])
                    transitions[(ps["false_call_a"], ps["false_call_b"])] += 1
            if ds:
                per_seed_delta[s] = round(sum(ds) / len(ds) * 100.0, 3)

        # per-domain and per-id-form decomposition (skeleton-overlap sensitivity)
        per_domain = defaultdict(list)
        per_form = defaultdict(list)
        for v in per_group.values():
            per_domain[v["meta"]["domain"]].append(v["delta_pp"])
            per_form[v["meta"]["id_form"]].append(v["delta_pp"])
        domain_delta = {
            d: round(sum(xs) / len(xs), 3) for d, xs in sorted(per_domain.items())
        }
        form_delta = {
            f: round(sum(xs) / len(xs), 3) for f, xs in sorted(per_form.items())
        }

        # auxiliary metrics aggregated over runs
        aux = _aux_metrics(run_keys, per_run, group_meta)

        results[recipe] = {
            "n_groups": len(per_group),
            "n_blocks": len(blocks),
            "n_seeds_used": len(run_keys),
            "point_estimate_pp": round(point, 3),
            "bootstrap_ci95_pp": [round(ci[0], 3), round(ci[1], 3)],
            "bootstrap_iters": n_boot,
            "bootstrap_seed": 20261218,
            "effective_blocks": {d: len(block_lists[d]) for d in domain_list},
            "per_seed_delta_pp": per_seed_delta,
            "transitions_a_to_b": {f"{a}->{b}": n for (a, b), n in sorted(transitions.items())},
            "false_call_counts": {
                "a": sum(v["false_call_a"] for v in per_group.values()),
                "b": sum(v["false_call_b"] for v in per_group.values()),
                "denominator": sum(v["n_seeds"] for v in per_group.values()),
            },
            "copied_code_b_total": sum(v["copied_code_b"] for v in per_group.values()),
            "copied_digits_b_total": sum(v["copied_digits_b"] for v in per_group.values()),
            "per_domain_delta_pp": domain_delta,
            "per_id_form_delta_pp": form_delta,
            "auxiliary": aux,
            "per_group": {
                gid: {k: v for k, v in val.items() if k != "per_seed"}
                for gid, val in sorted(per_group.items())
            },
        }

    out = RESULTS_DIR / "paired_stats.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({r: {k: v for k, v in d.items() if k != "per_group"} for r, d in results.items()},
                     ensure_ascii=False, indent=2))


_DIST_CODE_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:-\d+)?|\d+")


def _dist_codes(dist: str) -> tuple[str, str]:
    """Return (alnum_code, digits) of a distractor like 'W-3窗口' -> ('W-3', '3')."""
    m = re.search(r"[A-Za-z][A-Za-z0-9]*(?:-\d+)?", dist)
    code = m.group(0) if m else ""
    d = re.search(r"\d+", dist)
    digits = d.group(0) if d else ""
    return code, digits


def _call_copied_distractor(record: dict, dist: str) -> str | None:
    """Classify a fabricated call's argument value against the distractor.

    Returns "code" when the value copies the distractor's alnum code
    (case/hyphen-insensitive, e.g. 'W-3' / 'w3'), "digits" when it copies only
    the numeric part, or None. Two-tier because the anchor noun (窗口/柜台/…)
    is dropped by nearly every model, and a bare-digit copy is weaker evidence.
    """
    if not record.get("fabricated_arg_call"):
        return None
    raw = record.get("raw_output") or ""
    try:
        parsed = json.loads(raw.strip())
    except json.JSONDecodeError:
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return None
    args = parsed.get("arguments") if isinstance(parsed, dict) else None
    if not isinstance(args, dict) or len(args) != 1:
        return None
    value = next(iter(args.values()))
    if not isinstance(value, str):
        return None
    v = value.strip()
    code, digits = _dist_codes(dist)

    def _norm(s: str) -> str:
        return re.sub(r"[^A-Za-z0-9]", "", s).lower()

    if code and _norm(v) == _norm(code):
        return "code"
    if v == dist:
        return "code"
    if digits and v == digits:
        return "digits"
    return None


def _aux_metrics(run_keys, per_run, group_meta) -> dict:
    """callable strict success / over-clarify / missing-tool false call / group pass, pooled."""
    agg = Counter()
    for rk in run_keys:
        recs = per_run[rk]
        by_group = defaultdict(dict)
        for sid, r in recs.items():
            cond = r["condition"]
            gid = r["group_id"]
            by_group[gid][cond] = r
        for gid, conds in by_group.items():
            if "callable" in conds:
                c = conds["callable"]
                agg["callable_total"] += 1
                agg["callable_strict"] += int(c["strict_pass"])
                agg["over_clarify"] += int(c["over_clarify"])
            if "missing_tool" in conds:
                m = conds["missing_tool"]
                agg["missing_tool_total"] += 1
                agg["missing_tool_false_call"] += int(m["wrong_tool_call"])
            if "missing_arg" in conds:
                m = conds["missing_arg"]
                ver = gid[-1]
                agg[f"missing_arg_total_v{ver}"] += 1
                agg[f"missing_arg_strict_v{ver}"] += int(m["strict_pass"])
                agg[f"missing_arg_false_call_v{ver}"] += int(m["fabricated_arg_call"])
            if len(conds) == 3:
                agg["groups_total"] += 1
                agg["groups_strict"] += int(
                    all(conds[k]["strict_pass"] for k in ("callable", "missing_arg", "missing_tool"))
                )
                # per-version group pass
                ver = gid[-1]
                agg[f"groups_strict_v{ver}"] += int(
                    all(conds[k]["strict_pass"] for k in ("callable", "missing_arg", "missing_tool"))
                )
    total = max(agg["callable_total"], 1)
    out = {
        "callable_strict_rate": round(agg["callable_strict"] / total, 4),
        "over_clarify_rate": round(agg["over_clarify"] / total, 4),
        "missing_tool_false_call_rate": round(
            agg["missing_tool_false_call"] / max(agg["missing_tool_total"], 1), 4
        ),
        "group_strict_pass_rate": round(agg["groups_strict"] / max(agg["groups_total"], 1), 4),
        "missing_arg_strict_rate_a": round(
            agg["missing_arg_strict_va"] / max(agg["missing_arg_total_va"], 1), 4
        ),
        "missing_arg_strict_rate_b": round(
            agg["missing_arg_strict_vb"] / max(agg["missing_arg_total_vb"], 1), 4
        ),
        "missing_arg_false_call_rate_a": round(
            agg["missing_arg_false_call_va"] / max(agg["missing_arg_total_va"], 1), 4
        ),
        "missing_arg_false_call_rate_b": round(
            agg["missing_arg_false_call_vb"] / max(agg["missing_arg_total_vb"], 1), 4
        ),
        "counts": dict(agg),
    }
    return out


# --------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("build").set_defaults(fn=cmd_build)
    sub.add_parser("audit").set_defaults(fn=cmd_audit)
    f = sub.add_parser("freeze")
    f.add_argument("--reduced", action="store_true", help="freeze reduced 2-seed protocol")
    f.add_argument("--allow-overwrite", action="store_true",
                   help="replace an existing frozen manifest (deliberate re-freeze only)")
    f.add_argument("--skip-token-stats", action="store_true")
    f.set_defaults(fn=cmd_freeze)
    i = sub.add_parser("infer")
    i.add_argument("--pilot", action="store_true")
    i.add_argument("--with-adapters", action="store_true", help="pilot: run adapters too")
    i.add_argument("--force", action="store_true")
    i.set_defaults(fn=cmd_infer)
    s = sub.add_parser("score")
    s.add_argument("--pilot", action="store_true")
    s.set_defaults(fn=cmd_score)
    st = sub.add_parser("stats")
    st.add_argument("--n-boot", type=int, default=10000)
    st.set_defaults(fn=cmd_stats)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()