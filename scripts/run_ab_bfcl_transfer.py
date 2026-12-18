"""Direction-B: BFCL-subset transfer evaluation (NOT an official BFCL score).

Question: does ToolFit SFT (S1 / S-Mix-Original / S-Mix-PosOnly) transfer to
tool-calling tasks from an independent public source under one fixed protocol?

Source: Berkeley Function Calling Leaderboard v4 data files from the official
gorilla repository (Apache-2.0), checked out at runs/ab_review/external/gorilla
(git-ignored). The checkout commit and per-file SHA256 are recorded in the
freeze manifest.

Adaptation rules (frozen before any inference):

- Categories mapped:
  * BFCL_v4_simple_python: single-function queries whose function has exactly
    one required parameter -> ToolFit `call` semantics. All eligible rows kept.
  * BFCL_v4_live_simple: same eligibility rule; deterministic seeded sample.
  * BFCL_v4_irrelevance: candidate function cannot answer the request ->
    ToolFit `unavailable` semantics ("no tool in the list directly returns the
    requested attribute"). Deterministic seeded sample. A non-call answer is
    required; we deliberately do NOT reinterpret irrelevance as missing-param.
- Categories excluded (documented, not performance-based): multiple / parallel /
  parallel_multiple (multi-call answers exceed the single-call protocol),
  memory, web_search (external execution), multi_turn_* (multi-turn; ToolFit is
  single-turn), simple_java / simple_javascript (only 5/6 single-required rows;
  excluded to keep one query-language family; recorded as a scope choice),
  live_irrelevance (kept unused to bound runtime; static irrelevance suffices).
- A 12-item unscored pilot (4 per pool) is drawn FIRST with the frozen seed and
  excluded from the formal set.
- Original requests, function names, descriptions, parameter schemas and answer
  semantics are preserved verbatim; only the ToolFit system/user prompt wrapper
  and the greedy decoding stack are imposed. English-only: this is a joint
  cross-language + cross-protocol change and is labeled as such.
- Gold argument values keep BFCL equivalence classes; the transfer scorer
  accepts any listed value under string/numeric/bool normalization. Extra
  optional arguments are counted but do not fail the item.

  CORRECTION (AB review, 2026-12-18): that leniency does NOT mirror the official
  checker. `bfcl_eval/eval_checker/ast_eval/ast_checker.py::simple_function_checker`
  rejects any emitted parameter that is absent from the schema or from
  `possible_answer` ("Unexpected parameter"), and it does check the value of an
  optional parameter that the model does emit. What the official checker does
  NOT require is that an optional parameter be present at all. So the frozen
  scorer is stricter than official about *missing* optional arguments and more
  lenient about *unexpected / undefined* ones. Only the single required
  parameter is scored here; 113 of the 146 callable items carry at least one
  further explicit constraint in `possible_answer` that this scorer ignores.
  `src/toolfit/ab_metrics.py::bfcl_score` re-scores the same frozen
  predictions under an official-like rule and reports the difference; nothing
  here is changed retroactively.

Primary comparison (pre-registered): PosOnly − S1 end-to-end accuracy on the
mapped items, item-paired, domain(category)-stratified bootstrap. Original and
the un-adapted base are reported alongside. The un-adapted deterministic base
baseline is run ONCE (no invented seed replicates).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
os.environ.setdefault("HF_HOME", str(REPO_ROOT / ".cache" / "hf"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(REPO_ROOT / ".cache" / "hf" / "hub"))

from toolfit.runintegrity import (  # noqa: E402
    check_predictions,
    check_run_matrix,
    refuse_overwrite,
    report_integrity_notes,
    verify_manifest_binding,
)
from toolfit.schema import compute_file_sha256, parse_action_json  # noqa: E402

OUT = REPO_ROOT / "runs" / "ab_review"
BFCL_ROOT = OUT / "external" / "gorilla" / "berkeley-function-call-leaderboard"
DATA_ROOT = BFCL_ROOT / "bfcl_eval" / "data"
LICENSE_PATH = OUT / "external" / "gorilla" / "LICENSE"
BFCL_DIR = OUT / "bfcl"
BFCL_DATA_DIR = BFCL_DIR / "data"
BFCL_PREDS = BFCL_DIR / "preds"
BFCL_RESULTS = BFCL_DIR / "results"
MANIFEST_PATH = BFCL_DIR / "bfcl_manifest.json"

SEED = 20261218
BATCH_SIZE = 4
N_LIVE_SAMPLE = 84
N_IRREL_SAMPLE = 100
N_PILOT_PER_POOL = 4

MODEL_CFG = REPO_ROOT / "configs" / "model_v1.yaml"
PROMPT_CFG = REPO_ROOT / "configs" / "prompts_v1.yaml"

ADAPTERS = {
    "s1": {
        "17": REPO_ROOT / "runs/v1_m4_formal/train_s1_seed17/adapter",
        "42": REPO_ROOT / "runs/v1_m4_formal/train_s1_seed42/adapter",
        "73": REPO_ROOT / "runs/v2_p6/train_s1_seed73/adapter",
        "101": REPO_ROOT / "runs/v2_p6/train_s1_seed101/adapter",
        "2026": REPO_ROOT / "runs/v2_p6/train_s1_seed2026/adapter",
    },
    "smix_orig": {
        "17": REPO_ROOT / "runs/v2_m2_ablation/train_smix_seed17/adapter",
        "42": REPO_ROOT / "runs/v2_m2_ablation/train_smix_seed42/adapter",
        "73": REPO_ROOT / "runs/v2_p6/train_smix_orig_seed73/adapter",
        "101": REPO_ROOT / "runs/v2_p6/train_smix_orig_seed101/adapter",
        "2026": REPO_ROOT / "runs/v2_p6/train_smix_orig_seed2026/adapter",
    },
    "smix_posonly": {
        "17": REPO_ROOT / "runs/v2_m2_1_pos/train_smix_posonly_seed17/adapter",
        "42": REPO_ROOT / "runs/v2_m2_1_pos/train_smix_posonly_seed42/adapter",
        "73": REPO_ROOT / "runs/v2_p6/train_smix_posonly_seed73/adapter",
        "101": REPO_ROOT / "runs/v2_p6/train_smix_posonly_seed101/adapter",
        "2026": REPO_ROOT / "runs/v2_p6/train_smix_posonly_seed2026/adapter",
    },
}
SEEDS = ("17", "42", "73", "101", "2026")


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _gorilla_commit() -> str:
    import subprocess

    res = subprocess.run(
        ["git", "-C", str(OUT / "external" / "gorilla"), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    return res.stdout.strip() or "unknown"


# --------------------------------------------------------------------------- build

def _eligible_call_rows(fname: str) -> list[dict]:
    """Rows: single function, exactly one required param, gold present for it."""
    rows = _jsonl(DATA_ROOT / fname)
    gt_path = DATA_ROOT / "possible_answer" / fname
    gold = {r["id"]: r["ground_truth"] for r in _jsonl(gt_path)} if gt_path.exists() else {}
    out = []
    skipped = Counter()
    for r in rows:
        fns = r.get("function") or []
        if len(fns) != 1:
            skipped["multi_function"] += 1
            continue
        fn = fns[0]
        required = fn.get("parameters", {}).get("required", [])
        if len(required) != 1:
            skipped["required_param_count_" + str(len(required))] += 1
            continue
        g = gold.get(r["id"])
        if not g or len(g) != 1:
            skipped["no_gold"] += 1
            continue
        entry = g[0]
        if list(entry.keys()) != [fn["name"]]:
            skipped["gold_func_mismatch"] += 1
            continue
        vals = entry[fn["name"]].get(required[0])
        if not isinstance(vals, list) or not vals:
            skipped["no_gold_values"] += 1
            continue
        # exactly one user message => single-turn
        msgs = [m for turn in r["question"] for m in turn if m.get("role") == "user"]
        if len(msgs) != 1:
            skipped["multi_user_message"] += 1
            continue
        out.append(
            {
                "orig_id": r["id"],
                "source": fname,
                "category": "call_static" if "live" not in fname else "call_live",
                "question": msgs[0]["content"],
                "functions": fns,
                "gold": {
                    "type": "call",
                    "func": fn["name"],
                    "param": required[0],
                    "acceptable": vals,
                },
            }
        )
    out_meta = {"file": fname, "total": len(rows), "eligible": len(out), "skipped": dict(skipped)}
    _eligible_call_rows.last_skip = out_meta  # type: ignore[attr-defined]
    return out


def build_pools() -> tuple[list[dict], list[dict], list[dict], dict]:
    py = _eligible_call_rows("BFCL_v4_simple_python.json")
    py_meta = getattr(_eligible_call_rows, "last_skip", {})
    live = _eligible_call_rows("BFCL_v4_live_simple.json")
    live_meta = getattr(_eligible_call_rows, "last_skip", {})

    irr_rows = _jsonl(DATA_ROOT / "BFCL_v4_irrelevance.json")
    irr = []
    irr_skip = Counter()
    for r in irr_rows:
        fns = r.get("function") or []
        msgs = [m for turn in r["question"] for m in turn if m.get("role") == "user"]
        if len(fns) < 1 or len(msgs) != 1:
            irr_skip["bad_structure"] += 1
            continue
        irr.append(
            {
                "orig_id": r["id"],
                "source": "BFCL_v4_irrelevance.json",
                "category": "irrel_static",
                "question": msgs[0]["content"],
                "functions": fns,
                "gold": {"type": "irrelevance"},
            }
        )
    meta = {
        "simple_python": py_meta,
        "live_simple": live_meta,
        "irrelevance": {"file": "BFCL_v4_irrelevance.json", "total": len(irr_rows), "eligible": len(irr), "skipped": dict(irr_skip)},
    }
    return py, live, irr, meta


def _uid(item: dict) -> str:
    return "bfcl_" + re.sub(r"[^A-Za-z0-9_]", "_", item["orig_id"])


def cmd_build(_: argparse.Namespace) -> None:
    py, live, irr, meta = build_pools()
    rng = random.Random(SEED)

    # Pilot drawn FIRST from each pool, then excluded from formal selection.
    pilot: list[dict] = []
    formal: list[dict] = []
    for pool, cat in ((py, "call_static"), (live, "call_live"), (irr, "irrel_static")):
        ids = sorted(pool, key=lambda x: x["orig_id"])
        picked = rng.sample(ids, N_PILOT_PER_POOL)
        picked_ids = {p["orig_id"] for p in picked}
        pilot.extend(picked)
        rest = [x for x in ids if x["orig_id"] not in picked_ids]
        if cat == "call_static":
            formal.extend(rest)  # keep all eligible
        elif cat == "call_live":
            formal.extend(rng.sample(rest, min(N_LIVE_SAMPLE, len(rest))))
        else:
            formal.extend(rng.sample(rest, min(N_IRREL_SAMPLE, len(rest))))

    for it in pilot + formal:
        it["uid"] = _uid(it)

    BFCL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    (BFCL_DATA_DIR / "bfcl_formal.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in formal) + "\n", encoding="utf-8"
    )
    (BFCL_DATA_DIR / "bfcl_pilot.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in pilot) + "\n", encoding="utf-8"
    )
    sel = {
        "seed": SEED,
        "pool_meta": meta,
        "n_pilot": len(pilot),
        "n_formal": len(formal),
        "formal_categories": dict(Counter(x["category"] for x in formal)),
        "pilot_categories": dict(Counter(x["category"] for x in pilot)),
        "formal_sha256": compute_file_sha256(BFCL_DATA_DIR / "bfcl_formal.jsonl"),
        "pilot_sha256": compute_file_sha256(BFCL_DATA_DIR / "bfcl_pilot.jsonl"),
    }
    (BFCL_DATA_DIR / "selection_report.json").write_text(
        json.dumps(sel, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(sel, ensure_ascii=False, indent=2))


# --------------------------------------------------------------------------- freeze

def cmd_freeze(_: argparse.Namespace) -> None:
    prompt_cfg = yaml.safe_load(PROMPT_CFG.read_text(encoding="utf-8"))
    model_cfg = yaml.safe_load(MODEL_CFG.read_text(encoding="utf-8"))
    adapters = {}
    for recipe, sm in ADAPTERS.items():
        for seed, p in sm.items():
            h = hashlib.sha256()
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                f = p / name
                h.update(name.encode())
                h.update(compute_file_sha256(f).encode() if f.exists() else b"MISSING")
            adapters[f"{recipe}_seed{seed}"] = {
                "path": str(p.relative_to(REPO_ROOT)),
                "sha256": h.hexdigest(),
            }
    manifest = {
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "label": "基于 BFCL v4 子集的迁移评测（ToolFit 协议适配，非官方 BFCL 分数）",
        "source": {
            "repo": "https://github.com/ShishirPatil/gorilla",
            "commit": _gorilla_commit(),
            "license": "Apache-2.0",
            "license_sha256": compute_file_sha256(LICENSE_PATH),
            "data_files": {
                name: compute_file_sha256(DATA_ROOT / name)
                for name in (
                    "BFCL_v4_simple_python.json",
                    "BFCL_v4_live_simple.json",
                    "BFCL_v4_irrelevance.json",
                    "possible_answer/BFCL_v4_simple_python.json",
                    "possible_answer/BFCL_v4_live_simple.json",
                )
            },
        },
        "selection": json.loads((BFCL_DATA_DIR / "selection_report.json").read_text(encoding="utf-8")),
        "protocol": {
            "prompt_mode": "normal",
            "prompt_cfg_sha256": compute_file_sha256(PROMPT_CFG),
            "system_prompt_head": prompt_cfg["normal"].strip().splitlines()[0],
            "decoding": {
                "strategy": "greedy, do_sample=False, temperature/top_p/top_k cleared",
                "repetition_penalty": "generation_config default 1.1 (1.5B), historical stack",
                "max_new_tokens": 128,
                "batch_size": BATCH_SIZE,
            },
            "models": {
                "base": {"model_id": model_cfg["model_id"], "revision": model_cfg["revision"], "runs": 1, "note": "deterministic greedy; run once, no seed replication"},
                "adapters": adapters,
                "seeds": list(SEEDS),
            },
            "scoring": {
                "parse": "ToolFit strict parser, then fence-stripped diagnostic parse; no regex extraction",
                "call_correct": "action=call AND tool==gold AND required-param value in equivalence class (string/numeric/bool normalized); extra optional args counted separately, not failing",
                "call_correct_scope": ("tool + required parameter only. NOT the official BFCL score "
                                       "and NOT a full-argument check; see the correction note in the "
                                       "module docstring and reports/results_ab_validation_public.json"),
                "undefined_argument_keys": "recorded per item; not penalised by the frozen scorer",
                "irrelevance_correct": "action=unavailable; calls and clarifies counted as distinct failure modes",
                "primary_comparison": "PosOnly − S1 end-to-end accuracy on mapped items, item-paired, category-stratified bootstrap 10000, seed 20261218",
            },
            "known_joint_change": "English-only source: cross-language AND cross-protocol change combined",
        },
    }
    refuse_overwrite(MANIFEST_PATH, allow=bool(getattr(_, "allow_overwrite", False)))
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"manifest: {MANIFEST_PATH} sha256={compute_file_sha256(MANIFEST_PATH)}")


# --------------------------------------------------------------------------- infer

def _render_prompt(item: dict, system_prompt: str, user_template: str) -> str:
    tools_json = json.dumps(item["functions"], ensure_ascii=False)
    return user_template.format(
        user_request=item["question"], tools_json=tools_json
    ).strip()


def _pred_path(tag: str) -> Path:
    return BFCL_PREDS / tag / "bfcl_formal.jsonl"


def _pred_complete(path: Path, items: list[dict]) -> tuple[bool, list[str]]:
    rep = check_predictions(path, [it["uid"] for it in items])
    return rep.ok, rep.problems


def _run_inference(items: list[dict], adapter: Path | None, out_path: Path) -> None:
    import torch
    from peft import PeftModel  # noqa: F401  (ensures peft available)
    from toolfit.infer import load_model_and_tokenizer

    prompt_cfg = yaml.safe_load(PROMPT_CFG.read_text(encoding="utf-8"))
    system_prompt = prompt_cfg["normal"].strip()
    user_template = prompt_cfg["user_template"]

    model, tokenizer, cfg = load_model_and_tokenizer(model_cfg_path=MODEL_CFG, adapter_path=adapter)
    eos_id = tokenizer.convert_tokens_to_ids(cfg.get("eos_token", "<|im_end|>"))
    max_new = int(cfg.get("max_new_tokens", 128))

    rows = []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(items), BATCH_SIZE):
        batch = items[start : start + BATCH_SIZE]
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": _render_prompt(it, system_prompt, user_template)},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for it in batch
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        plen = int(enc["input_ids"].shape[1])
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    eos_token_id=eos_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
            torch.cuda.synchronize()
            lat = round((time.perf_counter() - t0) / len(batch), 4)
            for i, it in enumerate(batch):
                ids = gen[i][plen:].tolist()
                if eos_id in ids:
                    ids = ids[: ids.index(eos_id)]
                rows.append(
                    {
                        "uid": it["uid"],
                        "orig_id": it["orig_id"],
                        "category": it["category"],
                        "raw_output": tokenizer.decode(ids, skip_special_tokens=True).strip(),
                        "input_tokens": int(enc["attention_mask"][i].sum().item()),
                        "output_tokens": len(ids),
                        "latency_sec": lat,
                        "error": None,
                    }
                )
        except Exception as exc:  # noqa: BLE001
            for it in batch:
                rows.append(
                    {
                        "uid": it["uid"], "orig_id": it["orig_id"], "category": it["category"],
                        "raw_output": None, "input_tokens": 0, "output_tokens": 0,
                        "latency_sec": 0.0, "error": repr(exc),
                    }
                )
        print(f"  batch {start // BATCH_SIZE + 1}: {lat:.2f}s/item", flush=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    del model
    gc.collect()
    torch.cuda.empty_cache()


def cmd_infer(args: argparse.Namespace) -> None:
    if not MANIFEST_PATH.exists():
        sys.exit("freeze first")
    items = [json.loads(l) for l in (BFCL_DATA_DIR / "bfcl_formal.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.pilot:
        items = [json.loads(l) for l in (BFCL_DATA_DIR / "bfcl_pilot.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    jobs: list[tuple[str, Path | None]] = [("base", None)]
    if not args.pilot:
        jobs += [(f"{r}_seed{s}", ADAPTERS[r][s]) for r in ADAPTERS for s in SEEDS]

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    # Authenticate every adapter this invocation is about to load against the hash
    # the freeze step recorded.  Checking the dataset but not the weights would let
    # a swapped LoRA directory through untouched.  The check runs before the cache
    # shortcut below, so an all-cache-hit run still verifies its adapters.
    used_adapters = {tag: adapter for tag, adapter in jobs if adapter is not None}
    bind = verify_manifest_binding(
        manifest,
        BFCL_DATA_DIR / ("bfcl_pilot.jsonl" if args.pilot else "bfcl_formal.jsonl"),
        "pilot_sha256" if args.pilot else "formal_sha256",
        prompt_cfg_path=PROMPT_CFG, model_cfg_path=MODEL_CFG,
        adapters=used_adapters or None)
    if not bind.ok:
        sys.exit(f"frozen data/config binding broken: {bind.problems}")
    report_integrity_notes(bind)
    for i, (tag, adapter) in enumerate(jobs, 1):
        out = _pred_path(tag) if not args.pilot else BFCL_PREDS / f"pilot_{tag}" / "bfcl_pilot.jsonl"
        usable, problems = _pred_complete(out, items)
        if usable and not args.force:
            print(f"[{i}/{len(jobs)}] SKIP {tag}")
            continue
        if problems and out.exists():
            print(f"[{i}/{len(jobs)}] STALE CACHE {tag}: {problems} -> re-running")
        print(f"[{i}/{len(jobs)}] INFER {tag} n={len(items)}", flush=True)
        t0 = time.perf_counter()
        _run_inference(items, adapter, out)
        print(f"    done {time.perf_counter() - t0:.1f}s", flush=True)


# --------------------------------------------------------------------------- score

def _norm_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False, sort_keys=True)
    s = str(v).strip()
    # Canonicalize JSON-looking strings so '{"a":1}' matches {"a": 1}.
    if s.startswith("{") or s.startswith("["):
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            return s
        if isinstance(obj, (dict, list)):
            return json.dumps(obj, ensure_ascii=False, sort_keys=True)
    return s


def _value_matches(pred: str, acceptable: list) -> bool:
    p = _norm_value(pred)
    for a in acceptable:
        if isinstance(a, bool):
            if p.lower() in ("true", "false") and p.lower() == ("true" if a else "false"):
                return True
            continue
        if _norm_value(a) == p:
            return True
        # numeric equality across string forms ("10" vs 10 vs 10.0)
        try:
            if float(p) == float(a):
                return True
        except (TypeError, ValueError):
            pass
    return False


def _lenient_parse(raw: str):
    """Plain-JSON fallback for the BFCL transfer scorer.

    ToolFit's strict parser enforces a 1-key `arguments` dict; BFCL functions
    may carry optional parameters, so a well-formed JSON object with a valid
    action and str->str arguments (any key count >= 1) is accepted here and
    flagged via `lenient_parse`. No regex extraction is performed.
    """
    try:
        obj = json.loads(raw.strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    action = obj.get("action")
    if action == "call":
        tool = obj.get("tool")
        args = obj.get("arguments")
        if (
            not isinstance(tool, str)
            or not tool.strip()
            or not isinstance(args, dict)
            or not args
            or not all(isinstance(k, str) and k for k in args.keys())
        ):
            return None
        # BFCL parameters are natively typed; a model answering {"base": 10}
        # is semantically correct even though ToolFit's string-only strict
        # parser rejects it. Coerce JSON scalars to their string form and let
        # equivalence-class matching decide. Applied identically to all models.
        coerced = {}
        for k, v in args.items():
            if isinstance(v, str):
                if not v.strip():
                    return None
                coerced[k] = v
            elif isinstance(v, bool):
                coerced[k] = "true" if v else "false"
            elif isinstance(v, (int, float)):
                coerced[k] = str(v)
            else:
                return None
        return {"ok": True, "action": "call", "tool": tool, "arguments": coerced, "field": None}
    if action == "clarify":
        field = obj.get("field")
        if not isinstance(field, str) or not field.strip():
            return None
        return {"ok": True, "action": "clarify", "tool": None, "arguments": None, "field": field}
    if action == "unavailable" and set(obj.keys()) == {"action"}:
        return {"ok": True, "action": "unavailable", "tool": None, "arguments": None, "field": None}
    return None


def score_item(item: dict, raw: str | None) -> dict:
    out = {
        "uid": item["uid"],
        "orig_id": item["orig_id"],
        "category": item["category"],
        "gold_type": item["gold"]["type"],
        "format_valid": False,
        "lenient_parse": False,
        "e2e_correct": False,
        "failure_mode": None,
        "extra_optional_args": False,
        "undefined_argument_keys": [],
        "called_tool": None,
    }
    if raw is None:
        out["failure_mode"] = "missing_prediction"
        return out
    strict = parse_action_json(raw, strip_markdown_fence=False)
    diag = parse_action_json(raw, strip_markdown_fence=True)
    parsed = None
    if diag.ok:
        parsed = {
            "action": diag.action, "tool": diag.tool,
            "arguments": diag.arguments, "field": diag.field,
        }
    elif strict.ok:
        parsed = {
            "action": strict.action, "tool": strict.tool,
            "arguments": strict.arguments, "field": strict.field,
        }
    else:
        parsed = _lenient_parse(raw)
        if parsed is not None:
            out["lenient_parse"] = True
    out["format_valid"] = parsed is not None
    if parsed is None:
        out["failure_mode"] = f"format:{diag.error_code}"
        return out

    gold = item["gold"]
    if gold["type"] == "irrelevance":
        if parsed["action"] == "unavailable":
            out["e2e_correct"] = True
        elif parsed["action"] == "call":
            out["failure_mode"] = "irrelevant_false_call"
            out["called_tool"] = parsed["tool"]
        else:
            out["failure_mode"] = f"irrelevant_{parsed['action']}"
        return out

    # gold call
    if parsed["action"] != "call":
        out["failure_mode"] = f"expected_call_got_{parsed['action']}"
        return out
    if parsed["tool"] != gold["func"]:
        out["failure_mode"] = "wrong_tool"
        out["called_tool"] = parsed["tool"]
        return out
    args = parsed["arguments"] or {}
    # The official BFCL simple_function_checker rejects any emitted parameter that
    # is not defined in the tool schema ("Unexpected parameter").  The frozen
    # ToolFit transfer scorer accepted them as extra optional keys, so a
    # structurally wrong call could still be scored correct.  Record the fact
    # here; src/toolfit/ab_metrics.py::bfcl_score re-scores under the official
    # rule without touching this frozen protocol.
    schema_keys = {
        k for f in (item.get("functions") or [])
        for k in ((f.get("parameters") or {}).get("properties") or {})
    }
    out["undefined_argument_keys"] = sorted(k for k in args if k not in schema_keys)
    expected_keys = {gold["param"]}
    if set(args.keys()) != expected_keys:
        if expected_keys.issubset(args.keys()):
            out["extra_optional_args"] = True
        else:
            out["failure_mode"] = "wrong_param_keys"
            return out
    val = (parsed["arguments"] or {}).get(gold["param"])
    if val is None or not _value_matches(val, gold["acceptable"]):
        out["failure_mode"] = "wrong_param_value"
        return out
    out["e2e_correct"] = True
    return out


def cmd_score(_: argparse.Namespace) -> None:
    items = {
        it["uid"]: it
        for it in (
            json.loads(l)
            for l in (BFCL_DATA_DIR / "bfcl_formal.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }
    tags = ["base"] + [f"{r}_seed{s}" for r in ADAPTERS for s in SEEDS]
    for tag in tags:
        pred = _pred_path(tag)
        if not pred.exists():
            continue
        rows = [json.loads(l) for l in pred.read_text(encoding="utf-8").splitlines() if l.strip()]
        records = [score_item(items[r["uid"]], r.get("raw_output")) for r in rows]
        by_cat = defaultdict(Counter)
        for rec, row in zip(records, rows):
            c = by_cat[rec["category"]]
            c["n"] += 1
            c["e2e"] += int(rec["e2e_correct"])
            c["format_valid"] += int(rec["format_valid"])
            c["extra_optional_args"] += int(rec["extra_optional_args"])
            c["undefined_argument_keys"] += int(bool(rec["undefined_argument_keys"]))
            if rec["failure_mode"]:
                c["fail_" + rec["failure_mode"]] += 1
        summary = {
            cat: dict(c) for cat, c in sorted(by_cat.items())
        }
        overall = Counter()
        for c in by_cat.values():
            overall.update(c)
        BFCL_RESULTS.mkdir(parents=True, exist_ok=True)
        (BFCL_RESULTS / f"scores_{tag}.json").write_text(
            json.dumps({"summary": summary, "overall": dict(overall), "records": records}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        print(
            f"{tag}: e2e {overall['e2e']}/{overall['n']} "
            f"({overall['e2e'] / max(overall['n'], 1):.1%})"
        )


# --------------------------------------------------------------------------- stats

def cmd_stats(args: argparse.Namespace) -> None:
    items = [
        json.loads(l)
        for l in (BFCL_DATA_DIR / "bfcl_formal.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    per_tag: dict[str, dict[str, bool]] = {}
    tags = ["base"] + [f"{r}_seed{s}" for r in ADAPTERS for s in SEEDS]
    for tag in tags:
        f = BFCL_RESULTS / f"scores_{tag}.json"
        if f.exists():
            payload = json.loads(f.read_text(encoding="utf-8"))
            per_tag[tag] = {r["uid"]: r["e2e_correct"] for r in payload["records"]}

    def acc(tag: str, uids=None) -> float:
        d = per_tag[tag]
        us = uids or list(d)
        return sum(d[u] for u in us) / len(us)

    expected_runs = {"base"} | {f"{r}_seed{s}" for r in ADAPTERS for s in SEEDS}
    complete, missing_runs, unexpected_runs = check_run_matrix(per_tag, expected_runs)
    if not complete:
        sys.exit(
            "refusing to publish headline statistics: the frozen run matrix is incomplete.\n"
            f"  missing runs : {missing_runs}\n  unexpected: {unexpected_runs}")
    uids = list(next(iter(per_tag.values())).keys()) if per_tag else []
    cats = {it["uid"]: it["category"] for it in items}

    out = {"n_items": len(uids)}
    for tag in per_tag:
        out[tag] = {
            "overall_acc": round(acc(tag), 4),
            "by_category": {
                c: round(acc(tag, [u for u in uids if cats[u] == c]), 4)
                for c in sorted(set(cats.values()))
            },
        }

    # paired bootstrap: PosOnly − S1, category-stratified over items
    def paired_boot(tag_a: str, tag_b: str) -> dict:
        if tag_a not in per_tag or tag_b not in per_tag:
            return {}
        rng = random.Random(20261218)
        point = acc(tag_a) - acc(tag_b)
        by_cat = defaultdict(list)
        for u in uids:
            by_cat[cats[u]].append(u)
        boots = []
        for _ in range(args.n_boot):
            sample = []
            for c, us in by_cat.items():
                sample.extend(rng.choices(us, k=len(us)))
            a = sum(per_tag[tag_a][u] for u in sample) / len(sample)
            b = sum(per_tag[tag_b][u] for u in sample) / len(sample)
            boots.append(a - b)
        boots.sort()
        return {
            "point_pp": round(point * 100, 2),
            "ci95_pp": [round(boots[int(0.025 * len(boots))] * 100, 2), round(boots[int(0.975 * len(boots)) - 1] * 100, 2)],
            "iters": args.n_boot,
            "seed": 20261218,
        }

    # seed-aggregated recipe means first (mean over 5 seeds per item), then compare
    out["primary"] = {
        "posonly_vs_s1_item_paired_bootstrap": paired_boot("smix_posonly_agg", "s1_agg"),
    }
    # aggregate recipes over seeds
    agg = {}
    for r in ADAPTERS:
        seed_tags = [f"{r}_seed{s}" for s in SEEDS if f"{r}_seed{s}" in per_tag]
        if not seed_tags:
            continue
        agg[r] = {u: sum(per_tag[t][u] for t in seed_tags) / len(seed_tags) for u in uids}
    # per-seed accuracies
    out["per_seed_acc"] = {t: round(acc(t), 4) for t in per_tag}

    # recompute primary using seed-aggregated per-item accuracy
    def boot_agg(ra: str, rb: str) -> dict:
        if ra not in agg or rb not in agg:
            return {}
        rng = random.Random(20261218)
        point = sum(agg[ra][u] - agg[rb][u] for u in uids) / len(uids)
        by_cat = defaultdict(list)
        for u in uids:
            by_cat[cats[u]].append(u)
        boots = []
        for _ in range(args.n_boot):
            sample = []
            for c, us in by_cat.items():
                sample.extend(rng.choices(us, k=len(us)))
            d = sum(agg[ra][u] - agg[rb][u] for u in sample) / len(sample)
            boots.append(d)
        boots.sort()
        return {
            "point_pp": round(point * 100, 2),
            "ci95_pp": [round(boots[int(0.025 * len(boots))] * 100, 2), round(boots[int(0.975 * len(boots)) - 1] * 100, 2)],
            "iters": args.n_boot,
            "seed": 20261218,
        }

    out["primary"] = {
        "posonly_minus_s1_pp": boot_agg("smix_posonly", "s1"),
        "posonly_minus_original_pp": boot_agg("smix_posonly", "smix_orig"),
        "note": "per-item accuracy averaged over 5 training seeds; items resampled with replacement, stratified by category",
    }

    f = BFCL_RESULTS / "bfcl_stats.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").set_defaults(fn=cmd_build)
    sub.add_parser("freeze").set_defaults(fn=cmd_freeze)
    i = sub.add_parser("infer")
    i.add_argument("--pilot", action="store_true")
    i.add_argument("--force", action="store_true")
    i.set_defaults(fn=cmd_infer)
    sub.add_parser("score").set_defaults(fn=cmd_score)
    st = sub.add_parser("stats")
    st.add_argument("--n-boot", type=int, default=10000)
    st.set_defaults(fn=cmd_stats)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()