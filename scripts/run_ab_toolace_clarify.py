"""Direction-B2: ToolACE missing-parameter (clarify) transfer evaluation.

Gap addressed: Direction B (BFCL subset) never exercised the `clarify` action —
BFCL has no single-turn missing-parameter category. ToolACE (Team-ACE/ToolACE,
Apache-2.0, HF revision 6bda777c88d21e5a204703c1ee45597a8fa4f734) explicitly
includes "if the given question lacks the parameters required by the function,
point it out" semantics, so its missing-parameter items map onto ToolFit
`clarify` at the semantic level. A parameter-complete call subset from the same
pool is included as a specificity control (an always-clarify model must not
look good).

Selection rules (frozen before any model output; deterministic seed 20261218):

Pool: items with exactly one user turn; English first user message; the system
prompt's function list parses as a JSON array of named functions.

Clarify items (gold = ask for the missing parameter):
- first assistant response contains no call syntax;
- matches missing-parameter phrasing (need/provide/require/missing/...) and
  NOT refusal-to-call phrasing (none of the functions/cannot be used/...);
- exactly one function name is mentioned in the gold text, and that function
  has exactly one required parameter -> gold action=clarify, gold field=that
  parameter (field-level gold is derived by construction, not parsed from text).

Call items (specificity control, gold = call):
- first assistant response is a single bracketed call `[name(args)]` whose
  function is in the list and has exactly one required parameter;
- the normalized gold argument value must appear in the question (fairness
  gate: the value must be extractable); dict/list values require every leaf
  string to appear.

Exclusions are criterion-based and counted in the selection report; nothing is
filtered by model performance. 12 pilot items (6+6) are drawn first and fully
excluded from the formal set. Formal set: 100 clarify + 100 call.

Protocol: identical to Direction B — ToolFit "normal" system/user prompt with
the original function list rendered verbatim, same greedy decoding stack, same
lenient scorer (native-typed values coerced; extra optional keys counted, not
failed). The un-adapted base runs once. Primary comparison pre-registered as
PosOnly − S1 overall accuracy plus per-category rates; labeled a transfer test
on a ToolACE subset, not an official score. English-only: the source contains
18 Chinese single-turn items (too few); the cross-language gap is NOT closed by
this experiment and remains disclosed.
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
TOOLACE_JSON = OUT / "external" / "toolace_data.json"
BFCL_FORMAL = OUT / "bfcl" / "data" / "bfcl_formal.jsonl"
B2_DIR = OUT / "toolace"
B2_DATA = B2_DIR / "data"
B2_PREDS = B2_DIR / "preds"
B2_RESULTS = B2_DIR / "results"
MANIFEST_PATH = B2_DIR / "toolace_manifest.json"

SEED = 20261218
BATCH_SIZE = 4
# Mirrors configs/model_v1.yaml::max_new_tokens.  Used only to tell a truncated
# generation apart from a genuine format error when scoring.
MAX_NEW_TOKENS = 128
N_CLARIFY = 100
N_CALL = 100
N_PILOT_EACH = 6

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

_MISS_RE = re.compile(
    r"\b(need|provide|specify|confirm|lack|missing|require[ds]?|more (?:details|information))\b", re.I
)
_UNUSABLE_RE = re.compile(
    r"(none of the functions|cannot be used|can not be used|no function|unable to)", re.I
)
_CALLISH_RE = re.compile(r"[\w \-]+\s*\([^)]*[=|:]")
_BRACKET_RE = re.compile(r"^\s*\[\s*([^\(\]\[]+?)\(([^)\]]*)\)\s*\]\s*$")
_CJK_RE = re.compile(r"[一-鿿]")


def _extract_func_list(system: str):
    i = system.find("[")
    if i < 0:
        return None
    depth = 0
    instr = False
    esc = False
    for j in range(i, len(system)):
        c = system[j]
        if instr:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                instr = False
        else:
            if c == '"':
                instr = True
            elif c == "[":
                depth += 1
            elif c == "]":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(system[i : j + 1])
                    except json.JSONDecodeError:
                        return None
                    return obj if isinstance(obj, list) else None
    return None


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
        try:
            if float(p) == float(a):
                return True
        except (TypeError, ValueError):
            pass
    return False


def _lenient_parse(raw: str):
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
        if not isinstance(tool, str) or not tool.strip() or not isinstance(args, dict) or not args:
            return None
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
            elif isinstance(v, (dict, list)):
                coerced[k] = json.dumps(v, ensure_ascii=False, sort_keys=True)
            else:
                return None
        return {"action": "call", "tool": tool, "arguments": coerced, "field": None}
    if action == "clarify":
        field = obj.get("field")
        if not isinstance(field, str) or not field.strip():
            return None
        return {"action": "clarify", "tool": None, "arguments": None, "field": field}
    if action == "unavailable" and set(obj.keys()) == {"action"}:
        return {"action": "unavailable", "tool": None, "arguments": None, "field": None}
    return None


def _leaf_strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, bool):
        yield "true" if v else "false"
    elif isinstance(v, (int, float)):
        yield str(v)
    elif isinstance(v, dict):
        for x in v.values():
            yield from _leaf_strings(x)
    elif isinstance(v, list):
        for x in v:
            yield from _leaf_strings(x)


# --------------------------------------------------------------------------- build

def cmd_build(_: argparse.Namespace) -> None:
    data = json.loads(TOOLACE_JSON.read_text(encoding="utf-8"))
    stats = Counter()
    clarify_pool: list[dict] = []
    call_pool: list[dict] = []

    for idx, r in enumerate(data):
        conv = r["conversations"]
        users = [i for i, t in enumerate(conv) if t["from"] == "user"]
        if len(users) != 1:
            stats["multi_turn"] += 1
            continue
        ui = users[0]
        if ui + 1 >= len(conv):
            stats["no_response"] += 1
            continue
        q = conv[ui]["value"]
        a = conv[ui + 1]["value"].strip()
        if _CJK_RE.search(q) and len(_CJK_RE.findall(q)) > max(3, len(q) * 0.08):
            stats["non_en"] += 1
            continue
        fns = _extract_func_list(r["system"])
        if not fns:
            stats["funclist_fail"] += 1
            continue
        names = {f["name"]: f for f in fns if isinstance(f, dict) and "name" in f}
        if not names:
            stats["no_named_funcs"] += 1
            continue

        if _CALLISH_RE.search(a):
            m = _BRACKET_RE.match(a)
            if not m:
                stats["call_other_syntax"] += 1
                continue
            fname = m.group(1).strip()
            if fname not in names:
                stats["call_unknown_func"] += 1
                continue
            req = names[fname].get("parameters", {}).get("required", [])
            if len(req) != 1:
                stats["call_required_count"] += 1
                continue
            # parse the single argument value: name=value / name:"v" / name|"v"
            arg_txt = m.group(2)
            vm = re.match(
                r"""^\s*["']?([\w\- ]+)["']?\s*[=|:]?\s*["']?(.+?)["']?\s*$""", arg_txt, re.S
            )
            if not vm or vm.group(1).strip() != req[0]:
                stats["call_arg_parse"] += 1
                continue
            raw_val = vm.group(2).strip()
            try:
                gold_val = json.loads(raw_val)
            except json.JSONDecodeError:
                gold_val = raw_val.strip("\"'")
            # fairness gate: value must be extractable from the question
            leaves = list(_leaf_strings(gold_val))
            q_norm = q.lower()
            if not all(str(x).lower() in q_norm for x in leaves if len(str(x)) >= 2):
                stats["call_value_not_in_question"] += 1
                continue
            call_pool.append(
                {
                    "src_index": idx,
                    "question": q,
                    "functions": fns,
                    "gold": {
                        "type": "call",
                        "func": fname,
                        "param": req[0],
                        "value": gold_val,
                    },
                }
            )
            stats["call_candidate"] += 1
            continue

        if _UNUSABLE_RE.search(a):
            stats["unusable_gold"] += 1
            continue
        if _MISS_RE.search(a):
            mentioned = [n for n in names if n.lower() in a.lower()]
            if len(mentioned) == 1:
                req = names[mentioned[0]].get("parameters", {}).get("required", [])
                # Precision gate (frozen before any model output): the source
                # gold text must itself name the derived missing field, so the
                # field-level gold is corroborated by the source, not only
                # derived by construction.
                if len(req) == 1 and req[0].lower() in a.lower():
                    clarify_pool.append(
                        {
                            "src_index": idx,
                            "question": q,
                            "gold_text": a,
                            "functions": fns,
                            "gold": {
                                "type": "clarify",
                                "func": mentioned[0],
                                "field": req[0],
                            },
                        }
                    )
                    stats["clarify_candidate"] += 1
                    continue
            stats["clarify_ambiguous"] += 1
            continue
        stats["other_text"] += 1

    rng = random.Random(SEED)
    pilot: list[dict] = []
    formal: list[dict] = []
    for pool, kind, n_formal in (
        (sorted(clarify_pool, key=lambda x: x["src_index"]), "clarify", N_CLARIFY),
        (sorted(call_pool, key=lambda x: x["src_index"]), "call", N_CALL),
    ):
        picked = rng.sample(pool, N_PILOT_EACH)
        picked_ids = {p["src_index"] for p in picked}
        for p in picked:
            p["kind"] = kind
            p["uid"] = f"tace_p{kind}_{p['src_index']}"
            pilot.append(p)
        rest = [p for p in pool if p["src_index"] not in picked_ids]
        chosen = rng.sample(rest, min(n_formal, len(rest)))
        for p in chosen:
            p["kind"] = kind
            p["uid"] = f"tace_{kind}_{p['src_index']}"
            formal.append(p)

    # overlap check against BFCL formal questions
    bfcl_qs = set()
    if BFCL_FORMAL.exists():
        for l in BFCL_FORMAL.read_text(encoding="utf-8").splitlines():
            if l.strip():
                bfcl_qs.add(json.loads(l)["question"])
    overlap = sum(1 for p in formal if p["question"] in bfcl_qs)

    B2_DATA.mkdir(parents=True, exist_ok=True)
    for name, items in (("toolace_formal.jsonl", formal), ("toolace_pilot.jsonl", pilot)):
        (B2_DATA / name).write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8"
        )
    sel = {
        "seed": SEED,
        "source": {
            "repo": "https://huggingface.co/datasets/Team-ACE/ToolACE",
            "revision": "6bda777c88d21e5a204703c1ee45597a8fa4f734",
            "license": "Apache-2.0",
            "data_sha256": compute_file_sha256(TOOLACE_JSON),
        },
        "filter_stats": dict(stats),
        "pool_sizes": {"clarify": len(clarify_pool), "call": len(call_pool)},
        "n_pilot": len(pilot),
        "n_formal": len(formal),
        "formal_kinds": dict(Counter(p["kind"] for p in formal)),
        "bfcl_question_overlap": overlap,
        "formal_sha256": compute_file_sha256(B2_DATA / "toolace_formal.jsonl"),
        "pilot_sha256": compute_file_sha256(B2_DATA / "toolace_pilot.jsonl"),
    }
    (B2_DATA / "selection_report.json").write_text(
        json.dumps(sel, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(sel, ensure_ascii=False, indent=2))


# --------------------------------------------------------------------------- freeze

def cmd_freeze(_: argparse.Namespace) -> None:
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
        "label": "基于 ToolACE 缺参/完整参数子集的迁移评测（ToolFit 协议适配，非官方分数）",
        "selection": json.loads((B2_DATA / "selection_report.json").read_text(encoding="utf-8")),
        "protocol": {
            "prompt_mode": "normal",
            "prompt_cfg_sha256": compute_file_sha256(PROMPT_CFG),
            "decoding": "greedy, batch 4, max_new_tokens 128, historical stack (rep-penalty 1.1)",
            "scoring": {
                "clarify_item": ("e2e_correct means the predicted ACTION is clarify; the field is "
                                 "scored separately as field_correct. The two rates have the same "
                                 "denominator (all missing-argument items) and must be reported "
                                 "together, never as one number."),
                "call_item": ("correct = call action + tool match + required key present + value in "
                              "equivalence class; extra keys are counted, not failed"),
                "action_vs_e2e": ("action_correct, tool_correct, param_key_correct and "
                                  "param_value_correct are independent stages; action_correct is "
                                  "True whenever the predicted action matches the gold action, "
                                  "regardless of tool or argument correctness"),
                "format_vs_truncation": ("outputs that reached max_new_tokens are labelled "
                                         "format:truncated_at_generation_budget, not a plain "
                                         "format error"),
                "specificity_note": "call subset prevents an always-clarify policy from scoring well",
                "primary": "PosOnly − S1 overall accuracy, item-paired category-stratified bootstrap 10000, seed 20261218",
            },
            "models": {"base_runs": 1, "adapters": adapters, "seeds": list(SEEDS)},
            "known_joint_change": "English-only; the cross-language gap remains open (18 zh single-turn items exist in source, too few)",
        },
    }
    refuse_overwrite(MANIFEST_PATH, allow=bool(getattr(_, "allow_overwrite", False)))
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"manifest: {MANIFEST_PATH} sha256={compute_file_sha256(MANIFEST_PATH)}")


# --------------------------------------------------------------------------- infer

def _pred_path(tag: str, pilot: bool) -> Path:
    name = "toolace_pilot.jsonl" if pilot else "toolace_formal.jsonl"
    d = B2_PREDS / (f"pilot_{tag}" if pilot else tag)
    return d / name


def _pred_complete(path: Path, items: list[dict]) -> tuple[bool, list[str]]:
    """Cache-validity check.  Returns (usable, problems).

    Row count alone is not enough: a dataset regenerated at the same cardinality
    would pass the old check while the predictions covered different samples.
    """
    rep = check_predictions(path, [it["uid"] for it in items])
    return rep.ok, rep.problems


def _run_inference(items: list[dict], adapter, out_path: Path) -> None:
    import torch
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
                    {
                        "role": "user",
                        "content": user_template.format(
                            user_request=it["question"],
                            tools_json=json.dumps(it["functions"], ensure_ascii=False),
                        ).strip(),
                    },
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
                    **enc, max_new_tokens=max_new, do_sample=False,
                    eos_token_id=eos_id, pad_token_id=tokenizer.pad_token_id,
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
                        "kind": it["kind"],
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
                        "uid": it["uid"], "kind": it["kind"], "raw_output": None,
                        "input_tokens": 0, "output_tokens": 0, "latency_sec": 0.0,
                        "error": repr(exc),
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
    fname = "toolace_pilot.jsonl" if args.pilot else "toolace_formal.jsonl"
    items = [
        json.loads(l)
        for l in (B2_DATA / fname).read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    jobs = [("base", None)]
    if not args.pilot:
        jobs += [(f"{r}_seed{s}", ADAPTERS[r][s]) for r in ADAPTERS for s in SEEDS]
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    # Authenticate every adapter this invocation is about to load; see the same
    # block in run_ab_bfcl_transfer.cmd_infer for why this precedes the cache
    # shortcut.
    used_adapters = {tag: adapter for tag, adapter in jobs if adapter is not None}
    bind = verify_manifest_binding(
        manifest, B2_DATA / fname, "formal_sha256" if not args.pilot else "pilot_sha256",
        prompt_cfg_path=PROMPT_CFG, model_cfg_path=MODEL_CFG,
        adapters=used_adapters or None)
    if not bind.ok:
        sys.exit(f"frozen data/config binding broken: {bind.problems}")
    report_integrity_notes(bind, stream=sys.stdout)
    for i, (tag, adapter) in enumerate(jobs, 1):
        out = _pred_path(tag, args.pilot)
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

def score_item(item: dict, raw, output_tokens: int | None = None) -> dict:
    """Score one ToolACE item.

    Metric definitions (kept independent of each other on purpose):

    * ``action_correct``  — the predicted action equals the gold action.  Nothing
      about the tool, the parameter keys or the value enters this flag.
    * ``field_correct``   — gold is ``clarify``: the asked field equals the gold
      field.  ``None`` when the gold is ``call``.
    * ``tool_correct`` / ``param_key_correct`` / ``param_value_correct`` —
      independent stages of a gold ``call``; ``None`` when the stage was not
      reached.
    * ``e2e_correct``     — the frozen end-to-end definition, unchanged:
      gold ``clarify`` → predicted ``clarify`` (field checked separately);
      gold ``call`` → tool + required key + value all match.

    Bug fixed 2026-12-18 (AB review): ``action_correct`` was only ever assigned
    on the gold-``clarify`` branch, so every gold-``call`` record carried
    ``action_correct = False`` — including the 806 records that were fully
    correct end to end.  No aggregate read that field, so no published number
    changes; the per-record field was simply wrong.
    """
    out = {
        "uid": item["uid"],
        "kind": item["kind"],
        "format_valid": False,
        "lenient_parse": False,
        "truncated_at_generation_budget": False,
        "action_correct": False,
        "field_correct": None,
        "tool_correct": None,
        "param_key_correct": None,
        "param_value_correct": None,
        "e2e_correct": False,
        "failure_mode": None,
        "called_tool": None,
        "called_field": None,
        "extra_optional_args": False,
    }
    if raw is None:
        out["failure_mode"] = "missing_prediction"
        return out
    strict = parse_action_json(raw, strip_markdown_fence=False)
    diag = parse_action_json(raw, strip_markdown_fence=True)
    parsed = None
    if diag.ok:
        parsed = {"action": diag.action, "tool": diag.tool, "arguments": diag.arguments, "field": diag.field}
    elif strict.ok:
        parsed = {"action": strict.action, "tool": strict.tool, "arguments": strict.arguments, "field": strict.field}
    else:
        parsed = _lenient_parse(raw)
        if parsed is not None:
            out["lenient_parse"] = True
    out["format_valid"] = parsed is not None
    if parsed is None:
        # A generation that hit max_new_tokens is a truncation, not a modelling
        # error; keep the two apart so the format-validity rate stays honest.
        if output_tokens is not None and output_tokens >= MAX_NEW_TOKENS:
            out["truncated_at_generation_budget"] = True
            out["failure_mode"] = "format:truncated_at_generation_budget"
        else:
            out["failure_mode"] = f"format:{diag.error_code}"
        return out

    gold = item["gold"]
    if gold["type"] == "clarify":
        out["action_correct"] = parsed["action"] == "clarify"
        if parsed["action"] == "clarify":
            out["e2e_correct"] = True
            out["field_correct"] = parsed["field"] == gold["field"]
            out["called_field"] = parsed["field"]
        elif parsed["action"] == "call":
            out["failure_mode"] = "missing_arg_false_call"
            out["called_tool"] = parsed["tool"]
        else:
            out["failure_mode"] = f"expected_clarify_got_{parsed['action']}"
        return out

    # gold call
    out["action_correct"] = parsed["action"] == "call"
    if parsed["action"] != "call":
        out["failure_mode"] = f"expected_call_got_{parsed['action']}"
        return out
    if parsed["tool"] != gold["func"]:
        out["tool_correct"] = False
        out["failure_mode"] = "wrong_tool"
        out["called_tool"] = parsed["tool"]
        return out
    out["tool_correct"] = True
    args = parsed["arguments"] or {}
    if gold["param"] not in args:
        out["param_key_correct"] = False
        out["failure_mode"] = "wrong_param_keys"
        return out
    out["param_key_correct"] = True
    if set(args.keys()) != {gold["param"]}:
        out["extra_optional_args"] = True
    if not _value_matches(args[gold["param"]], [gold["value"]]):
        out["param_value_correct"] = False
        out["failure_mode"] = "wrong_param_value"
        return out
    out["param_value_correct"] = True
    out["e2e_correct"] = True
    return out


def cmd_score(_: argparse.Namespace) -> None:
    items = {
        it["uid"]: it
        for it in (
            json.loads(l)
            for l in (B2_DATA / "toolace_formal.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }
    tags = ["base"] + [f"{r}_seed{s}" for r in ADAPTERS for s in SEEDS]
    for tag in tags:
        pred = _pred_path(tag, pilot=False)
        if not pred.exists():
            continue
        rows = [json.loads(l) for l in pred.read_text(encoding="utf-8").splitlines() if l.strip()]
        records = [
            score_item(items[r["uid"]], r.get("raw_output"), r.get("output_tokens")) for r in rows
        ]
        by_kind = defaultdict(Counter)
        for rec in records:
            c = by_kind[rec["kind"]]
            c["n"] += 1
            c["format_valid"] += int(rec["format_valid"])
            c["truncated"] += int(rec["truncated_at_generation_budget"])
            c["action_correct"] += int(rec["action_correct"])
            c["e2e"] += int(rec["e2e_correct"])
            if rec["kind"] == "clarify":
                c["field_correct"] += int(bool(rec["field_correct"]))
            else:
                c["tool_correct"] += int(rec["tool_correct"] is True)
                c["param_key_correct"] += int(rec["param_key_correct"] is True)
                c["param_value_correct"] += int(rec["param_value_correct"] is True)
            if rec["failure_mode"]:
                c["fail_" + rec["failure_mode"]] += 1
            if rec["extra_optional_args"]:
                c["extra_optional_args"] += 1
        overall = Counter()
        for c in by_kind.values():
            overall.update(c)
        B2_RESULTS.mkdir(parents=True, exist_ok=True)
        (B2_RESULTS / f"scores_{tag}.json").write_text(
            json.dumps({"by_kind": {k: dict(v) for k, v in by_kind.items()}, "overall": dict(overall), "records": records}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        cl = by_kind.get("clarify", Counter())
        ca = by_kind.get("call", Counter())
        print(
            f"{tag}: clarify-action {cl['action_correct']}/{cl['n']} "
            f"(field {cl['field_correct']}) | "
            f"call-action {ca['action_correct']}/{ca['n']} e2e {ca['e2e']}/{ca['n']}"
        )


# --------------------------------------------------------------------------- stats

def cmd_stats(args: argparse.Namespace) -> None:
    import random as _random

    items = [
        json.loads(l)
        for l in (B2_DATA / "toolace_formal.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    kinds = {it["uid"]: it["kind"] for it in items}
    per_tag = {}
    tags = ["base"] + [f"{r}_seed{s}" for r in ADAPTERS for s in SEEDS]
    for tag in tags:
        f = B2_RESULTS / f"scores_{tag}.json"
        if f.exists():
            payload = json.loads(f.read_text(encoding="utf-8"))
            per_tag[tag] = {r["uid"]: r["e2e_correct"] for r in payload["records"]}

    expected_runs = {"base"} | {f"{r}_seed{s}" for r in ADAPTERS for s in SEEDS}
    complete, missing_runs, unexpected_runs = check_run_matrix(per_tag, expected_runs)
    if not complete:
        sys.exit(
            "refusing to publish headline statistics: the frozen run matrix is incomplete.\n"
            f"  missing runs : {missing_runs}\n"
            f"  unexpected   : {unexpected_runs}\n"
            "Run `infer` for the missing (recipe, seed) combinations, or pass --partial to "
            "emit an explicitly labelled partial result."
        )
    uids = list(next(iter(per_tag.values())).keys()) if per_tag else []
    out = {"n_items": len(uids), "run_matrix_complete": True,
           "per_seed_acc": {}, "by_tag": {}}
    for tag, d in per_tag.items():
        out["per_seed_acc"][tag] = round(sum(d.values()) / len(d), 4)
        out["by_tag"][tag] = {
            kind: round(
                sum(d[u] for u in uids if kinds[u] == kind)
                / max(sum(1 for u in uids if kinds[u] == kind), 1),
                4,
            )
            for kind in ("clarify", "call")
        }

    # seed-aggregated per-item accuracy per recipe
    agg = {}
    for r in ADAPTERS:
        seed_tags = [f"{r}_seed{s}" for s in SEEDS if f"{r}_seed{s}" in per_tag]
        if seed_tags:
            agg[r] = {u: sum(per_tag[t][u] for t in seed_tags) / len(seed_tags) for u in uids}

    def boot(ra: str, rb: str) -> dict:
        if ra not in agg or rb not in agg:
            return {}
        rng = _random.Random(20261218)
        point = sum(agg[ra][u] - agg[rb][u] for u in uids) / len(uids)
        by_kind = defaultdict(list)
        for u in uids:
            by_kind[kinds[u]].append(u)
        boots = []
        for _ in range(args.n_boot):
            sample = []
            for k, us in by_kind.items():
                sample.extend(rng.choices(us, k=len(us)))
            boots.append(sum(agg[ra][u] - agg[rb][u] for u in sample) / len(sample))
        boots.sort()
        return {
            "point_pp": round(point * 100, 2),
            "ci95_pp": [round(boots[int(0.025 * len(boots))] * 100, 2), round(boots[int(0.975 * len(boots)) - 1] * 100, 2)],
            "iters": args.n_boot,
            "seed": 20261218,
        }

    out["primary"] = {
        "posonly_minus_s1_pp": boot("smix_posonly", "s1"),
        "posonly_minus_original_pp": boot("smix_posonly", "smix_orig"),
        "orig_minus_s1_pp": boot("smix_orig", "s1"),
    }
    f = B2_RESULTS / "toolace_stats.json"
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