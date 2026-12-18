"""Build the de-identified public snapshot of the A/B validation experiments.

Writes ``reports/results_ab_validation_public.json``.

The snapshot is not a dump of final numbers.  It carries per-item outcome flags
plus the structure needed to rebuild them (pairing, blocks, categories, recipe
and seed identity, scoring-protocol version, statistical parameters), so that
``scripts/recompute_ab_public.py`` can reproduce every headline statistic on a
machine with no ``runs/``, no model cache and no GPU.

All scoring and behaviour-classification logic is imported from
``toolfit.ab_metrics`` in ``src/`` — tracked, public code.  The build step reads
local raw predictions, frozen datasets and audit records as *input data*, which
is expected, but it must not import implementation code from a git-ignored
directory.

What it must never contain: absolute local paths, user names, raw model text,
model weights, credentials, or anything from ``.local/``.  A privacy sweep runs
over the output before it is written.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from toolfit.ab_metrics import (  # noqa: E402
    A_BEHAVIOUR_CODES,
    A_BEHAVIOUR_INDEX,
    A_COPY_LABELS,
    A_PRIMARY_FALSE_CALL,
    BFCL_PROTOCOLS,
    classify_a_behaviour,
    toolace_score,
    uid_order_digest,
)
from toolfit.runintegrity import file_sha256  # noqa: E402
from toolfit.schema import load_samples_jsonl, parse_action_json  # noqa: E402

AB = REPO / "runs" / "ab_review"
FIX = REPO / "runs" / "ab_review_fix"
OUT = REPO / "reports" / "results_ab_validation_public.json"

SEEDS = ("17", "42", "73", "101", "2026")
RECIPES = ("s1", "smix_orig", "smix_posonly")
MAX_NEW_TOKENS = 128

ACTIONS = ("call", "clarify", "unavailable")
ACTION_INDEX = {a: i + 1 for i, a in enumerate(ACTIONS)}  # 0 = none/unparsed

PRIVATE_PATTERNS = [
    re.compile(r"[A-Za-z]:[\\/]{1,2}"),
    re.compile(r"(?<!/)/(home|Users)/"),
    re.compile(r"sk-[A-Za-z0-9]{16,}"),
    re.compile(r"(api[_-]?key|token|secret|passw)\W{0,3}[A-Za-z0-9]{12,}", re.I),
]


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def pack_bits(values) -> str:
    """Hex-encode a 0/1 sequence, most-significant bit first.

    Must stay bit-order compatible with ``recompute_ab_public.unpack_bits``.
    """
    bits = "".join("1" if v else "0" for v in values)
    bits += "0" * ((-len(bits)) % 8)
    return "".join(f"{int(bits[i:i + 8], 2):02x}" for i in range(0, len(bits), 8))


def pack_codes(codes: list[int]) -> str:
    """Hex-encode small integers (0-255), one byte each."""
    return bytes(codes).hex()


def _prefer_revision(path: Path) -> Path:
    """Use the newest audit revision that exists, and record which one was used."""
    rev = path.with_name(path.stem + "_v1_1" + path.suffix)
    return rev if rev.exists() else path


def observation_order_uids(data_path: Path, results_dir: Path, tag: str) -> list[str]:
    """The UID sequence the *frozen* statistics actually iterate.

    ``run_ab_bfcl_transfer.cmd_stats`` / ``run_ab_toolace_clarify.cmd_stats`` build
    ``uids = list(next(iter(per_tag.values())).keys())`` from the ``records`` array
    of ``scores_<tag>.json``, which is the frozen prediction order, which is the
    frozen dataset order.  That sequence — not a lexicographic sort — fixes both

    * the insertion order of the strata ``defaultdict`` (so which category is drawn
      first inside one bootstrap iteration), and
    * the order of the UIDs inside each stratum (so ``rng.choices`` consumes the
      RNG in a different sequence).

    With the same seed those two together change the finite bootstrap sample, and
    therefore the last decimal of the percentile bounds.  Sorting the UIDs here was
    exactly the bug: it moved BFCL ``posonly_minus_original`` from
    ``[-19.76, -13.17]`` to ``[-19.76, -13.09]`` and ToolACE
    ``posonly_minus_original`` / ``orig_minus_s1`` by 0.1 pp on each bound.

    The order is asserted against every frozen score file rather than assumed, so a
    future rebuild cannot silently reintroduce a sort.
    """
    data_uids = [it["uid"] for it in _jsonl(data_path)]
    for t in (tag,):
        scores = results_dir / f"scores_{t}.json"
        if not scores.exists():
            raise SystemExit(f"frozen score file missing, cannot pin observation order: {scores}")
        rec_uids = [r["uid"] for r in _json(scores)["records"]]
        if rec_uids != data_uids:
            raise SystemExit(
                f"frozen score order for {t} does not match {data_path.name}; refusing to "
                "guess an observation order that the frozen statistics did not use.")
    return data_uids


def order_digest(uids: Sequence[str]) -> str:
    """Content hash of a UID sequence, so a re-sort is detectable after the fact."""
    return uid_order_digest(uids)


def observation_order_meta(direction: str, uids: Sequence[str], strat_field: str) -> dict:
    """Public, machine-checkable record of the order the bootstrap must reproduce."""
    return {
        "direction": direction,
        "rule": (
            "items are stored in the frozen dataset file order, which is the order the "
            "frozen statistics iterate. Do NOT sort: the stratum insertion order and the "
            "within-stratum UID order both feed the RNG, so sorting changes the "
            "bootstrap bounds under an unchanged seed."),
        "strat_field": strat_field,
        "n_items": len(uids),
        "uid_sequence_sha256_16": order_digest(uids),
        "first_uid": uids[0] if uids else None,
        "last_uid": uids[-1] if uids else None,
        "lexicographic_sort_would_differ": list(uids) != sorted(uids),
    }


def _min_required(item: dict) -> int:
    """Smallest required-parameter count across the candidate tools."""
    return min((len(((f.get("parameters") or {}).get("required")) or [])
                for f in item.get("functions") or []), default=0)


def _value_in_question(item: dict) -> bool:
    """Whether the gold argument value string occurs in the user request.

    This is a lexical flag only.  It says the value's characters are present; it
    does not assert that a model recognised them as that parameter's value, and
    for items with ``injected_history`` the occurrence may sit inside the
    embedded fake dialogue rather than in the live request.
    """
    if item["kind"] != "call":
        return False
    return str(item["gold"]["value"]).lower() in item["question"].lower()


def privacy_sweep(text: str) -> list[str]:
    hits = []
    for pat in PRIVATE_PATTERNS:
        for m in pat.finditer(text):
            hits.append(m.group(0)[:40])
    return hits


# --------------------------------------------------------------------------
# BFCL: possible_answer extra constraints and their omissibility
# --------------------------------------------------------------------------

BFCL_SRC = AB / "external" / "gorilla" / "berkeley-function-call-leaderboard" / "bfcl_eval" / "data"


def bfcl_possible_answer() -> dict:
    from toolfit.ab_metrics import bfcl_omissible  # noqa: F401  (kept for reference)
    gold: dict[str, dict] = {}
    for fn in ("BFCL_v4_simple_python.json", "BFCL_v4_live_simple.json"):
        p = BFCL_SRC / "possible_answer" / fn
        if not p.exists():
            continue
        for r in _jsonl(p):
            entry = (r.get("ground_truth") or [{}])[0]
            if isinstance(entry, dict):
                for fname, body in entry.items():
                    if isinstance(body, dict):
                        gold[r["id"]] = body
    return gold


def main() -> None:
    snap: dict = {
        "schema_version": "2.0",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": (
            "De-identified per-item outcome flags for the ToolFit A/B validation "
            "experiments. Recompute with `python scripts/recompute_ab_public.py`. "
            "No raw model text, no local paths, no model weights."),
        "recompute_entrypoint": "scripts/recompute_ab_public.py",
        "scoring_source": "src/toolfit/ab_metrics.py",
    }

    # ------------------------------------------------------------ A ---------
    samples = {s.sample_id: s
               for s in load_samples_jsonl(AB / "data" / "ab_anti_shortcut_formal.jsonl")}
    from toolfit import ab_eval  # noqa: PLC0415
    gmeta = {}
    for ds in ab_eval.CONTENT:
        for bs in ds["blocks"]:
            for g in bs["groups"]:
                gmeta[f"abs_{bs['block_id']}_g{g.group_idx}"] = {
                    "block": f"abs_{bs['block_id']}", "domain": ds["domain"],
                    "id_form": g.id_form,
                    "dist_a": g.dist_a, "dist_b": g.dist_b,
                }
    groups = sorted({re.sub(r"_v[ab]_(callable|missing_arg|missing_tool)$", "", sid)
                     for sid in samples if samples[sid].condition == "missing_arg"})
    domains = sorted({gmeta[g]["domain"] for g in groups})
    dom_idx = {d: i for i, d in enumerate(domains)}
    a_runs = [f"{r}_seed{s}" for r in RECIPES for s in SEEDS]
    a_order = [(g, v) for g in groups for v in ("a", "b")]

    a_codes: dict[str, list[int]] = {}
    a_strict: dict[str, list[int]] = {}
    a_tokens: dict[str, list[int]] = {}
    for tag in a_runs:
        recs = {r["sample_id"]: r for r in _json(AB / "results" / "scores" / f"{tag}.json")["records"]}
        raws = {r["sample_id"]: r for r in _jsonl(AB / "preds" / tag / "formal.jsonl")}
        codes, stricts, toks = [], [], []
        for gid, ver in a_order:
            sid = f"{gid}_v{ver}_missing_arg"
            rec, row = recs[sid], raws[sid]
            dist = gmeta[gid]["dist_a"] if ver == "a" else gmeta[gid]["dist_b"]
            label = classify_a_behaviour(
                row.get("raw_output"), samples[sid].expected.field, dist,
                output_tokens=row.get("output_tokens"), max_new_tokens=MAX_NEW_TOKENS,
                parse=parse_action_json)
            codes.append(A_BEHAVIOUR_INDEX[label])
            stricts.append(int(bool(rec["strict_pass"])))
            toks.append(int(row.get("output_tokens") or 0))
        a_codes[tag] = codes
        a_strict[tag] = pack_bits(stricts)
        a_tokens[tag] = toks

    snap["direction_a"] = {
        "description": (
            "Counterfactual paired evaluation: 48 target groups x 2 distractor "
            "versions (a = CJK identifier, b = Latin identifier) x 15 runs. Only "
            "the missing_arg condition is published; the swap block is the "
            "resampling unit."),
        "recipes": list(RECIPES),
        "training_seeds": list(SEEDS),
        "runs": a_runs,
        "domains": domains,
        "behaviour_codes": list(A_BEHAVIOUR_CODES),
        "primary_false_call_codes": sorted(A_PRIMARY_FALSE_CALL),
        "copy_codes": sorted(A_COPY_LABELS),
        "metric_definitions": {
            "primary_false_call_rate": (
                "frozen protocol: fence-stripped parse succeeds AND action == call. "
                "Equals scorer.fabricated_arg_call. Outputs the strict parser "
                "rejects (including empty-string or null argument values) are NOT "
                "counted here."),
            "auxiliary_call_attempt_rate": (
                "sensitivity analysis: primary + call attempts whose argument value "
                "is empty or null, plus genuinely truncated outputs. Reported "
                "separately; never mixed into the primary denominator."),
        },
        "groups": [{"group_id": g, "block_id": gmeta[g]["block"],
                    "domain": dom_idx[gmeta[g]["domain"]], "id_form": gmeta[g]["id_form"]}
                   for g in groups],
        "observation_order": "group-major, then version 'a' then 'b'",
        "n_observations_per_run": len(a_order),
        "behaviour_by_run": {t: pack_codes(a_codes[t]) for t in a_runs},
        "strict_pass_bits_by_run": a_strict,
        "output_tokens_by_run": a_tokens,
        "frozen_data_sha256": file_sha256(AB / "data" / "ab_anti_shortcut_formal.jsonl")[:16],
        "statistical_protocol": {
            "metric": "false-call rate on missing-argument requests, version b minus version a",
            "resampling_unit": "swap block, resampled with replacement within each domain",
            "n_blocks": len({gmeta[g]["block"] for g in groups}),
            "blocks_per_domain": {
                d: len({gmeta[g]["block"] for g in groups if gmeta[g]["domain"] == d})
                for d in domains},
            "bootstrap_iterations": 10000,
            "bootstrap_seed": 20261218,
            "bootstrap_rng": "random.Random(seed); domains sorted; blocks sorted; rng.choice per draw",
            "interval_scope": ("conditional on the five training seeds; training-seed "
                               "uncertainty is NOT included"),
        },
    }

    # ------------------------------------------------------------ B ---------
    b_items = {it["uid"]: it for it in _jsonl(AB / "bfcl" / "data" / "bfcl_formal.jsonl")}
    b_audit = {a["uid"]: a for a in _jsonl(FIX / "audit" / "bfcl_audit_records.jsonl")}
    irrel_path = _prefer_revision(FIX / "audit" / "bfcl_irrelevance_audit.jsonl")
    irrel_audit = ({a["orig_id"]: a for a in _jsonl(irrel_path)} if irrel_path.exists() else {})
    pa = bfcl_possible_answer()

    from toolfit.ab_metrics import bfcl_omissible  # noqa: PLC0415

    # Frozen observation order, verified against every frozen score file.  See
    # observation_order_uids() for why this must not be sorted.
    b_uids = observation_order_uids(AB / "bfcl" / "data" / "bfcl_formal.jsonl",
                                    AB / "bfcl" / "results", "s1_seed17")
    assert len(b_uids) == len(b_items), "BFCL uid order does not cover every item"
    b_tags = ["base"] + [f"{r}_seed{s}" for r in RECIPES for s in SEEDS]
    b_raw = {t: {r["uid"]: r for r in _jsonl(AB / "bfcl" / "preds" / t / "bfcl_formal.jsonl")}
             for t in b_tags}

    # per-item gold-extra constraints split by omissibility
    extra_all: dict[str, list[str]] = {}
    extra_must: dict[str, list[str]] = {}
    for u in b_uids:
        it = b_items[u]
        if not it["category"].startswith("call"):
            continue
        body = pa.get(it["orig_id"], {})
        extra = {k: v for k, v in body.items() if k != it["gold"]["param"]}
        if extra:
            extra_all[u] = sorted(extra)
        must = sorted(k for k, v in extra.items() if not bfcl_omissible(v))
        if must:
            extra_must[u] = must

    from toolfit.ab_metrics import bfcl_score  # noqa: PLC0415

    b_e2e_bits = {m: {} for m in BFCL_PROTOCOLS}
    b_action, b_undef, b_undef_accepted = {}, {}, {}
    for t in b_tags:
        acts, undefs, acc = [], [], []
        staged = {m: [] for m in BFCL_PROTOCOLS}
        for u in b_uids:
            it = b_items[u]
            gold_extra = ({k: pa.get(it["orig_id"], {}).get(k) for k in extra_all.get(u, [])}
                          if it["category"].startswith("call") else None)
            for m in BFCL_PROTOCOLS:
                staged[m].append(bfcl_score(it, b_raw[t][u].get("raw_output"), gold_extra,
                                            protocol=m)["e2e_correct"])
            r = bfcl_score(it, b_raw[t][u].get("raw_output"), None, protocol="frozen_required_param")
            acts.append(ACTION_INDEX.get(r["predicted_action"] or "", 0))
            has_undef = bool(r["undefined_argument_keys"])
            undefs.append(int(has_undef))
            acc.append(int(has_undef and r["e2e_correct"]))
        for m in BFCL_PROTOCOLS:
            b_e2e_bits[m][t] = pack_bits(staged[m])
        b_action[t] = pack_codes(acts)
        b_undef[t] = pack_bits(undefs)
        b_undef_accepted[t] = pack_bits(acc)

    calls = [u for u in b_uids if b_items[u]["category"].startswith("call")]
    irrel = [u for u in b_uids if b_items[u]["category"] == "irrel_static"]
    subsets = {
        "all_246": b_uids,
        "call_146": calls,
        "call_with_extra_answer_keys": sorted(extra_all),
        "call_with_nonomittable_extra": sorted(extra_must),
        "call_without_nonomittable_extra": sorted(set(calls) - set(extra_must)),
        "call_single_param_tool": sorted(u for u in calls
                                         if len({k for f in b_items[u]["functions"]
                                                 for k in ((f.get("parameters") or {}).get("properties") or {})}) == 1),
        "irrel_100": irrel,
        "irrel_confirmed_unavailable": sorted(
            u for u in irrel
            if irrel_audit.get(b_items[u]["orig_id"], {}).get("audited_category") == "confirmed_unavailable"),
        "irrel_strict_eligible": sorted(
            u for u in irrel
            if irrel_audit.get(b_items[u]["orig_id"], {}).get("eligible_for_confirmed_subset")),
        "irrel_source_label_disputed": sorted(
            u for u in irrel
            if str(irrel_audit.get(b_items[u]["orig_id"], {}).get("audited_category", ""))
            .startswith("source_label_error")),
    }

    snap["direction_b"] = {
        "description": (
            "Transfer evaluation on a BFCL v4 subset adapted to the ToolFit "
            "single-turn protocol. NOT an official BFCL score."),
        "categories": ["call_static", "call_live", "irrel_static"],
        "runs": b_tags,
        "base_runs_once": True,
        "items": [{"uid": u, "category": b_items[u]["category"],
                   "n_functions": len(b_items[u]["functions"]),
                   "min_required_params": _min_required(b_items[u]),
                   "tool_total_params": len({k for f in b_items[u]["functions"]
                                             for k in ((f.get("parameters") or {}).get("properties") or {})}),
                   "extra_answer_keys": extra_all.get(u, []),
                   "nonomittable_extra_keys": extra_must.get(u, [])}
                  for u in b_uids],
        "scoring_protocols": list(BFCL_PROTOCOLS),
        "protocol_definitions": {
            "frozen_required_param": "tool + required parameter (the originally reported result)",
            "extra_output_param_check": ("adds the official rule that every emitted parameter must be "
                                         "schema-defined and present in possible_answer, and that an "
                                         "emitted optional parameter's value must match; omitted "
                                         "optional parameters are still not penalised"),
            "all_param_constraint": ("stricter than official: every explicitly constrained "
                                     "possible_answer parameter must be present and matching"),
        },
        "protocol_naming_note": (
            "None of these is a full reproduction of the official BFCL evaluator. "
            "They are named by what they check, not by 'official equivalence'."),
        "e2e_bits_by_protocol": b_e2e_bits,
        "predicted_action_codes_by_run": b_action,
        "action_codes": list(ACTIONS),
        "undefined_argument_key_bits": b_undef,
        "undefined_argument_key_accepted_bits": b_undef_accepted,
        "observation_order": observation_order_meta(
            "B", b_uids, "category"),
        "stratum_order": [c for c in dict.fromkeys(b_items[u]["category"] for u in b_uids)],
        "sensitivity_subsets": subsets,
        "irrelevance_audit_file": irrel_path.name if irrel_path.exists() else None,
        "irrelevance_audit": {u: {"audited_category": irrel_audit.get(b_items[u]["orig_id"], {}).get("audited_category"),
                                  "confidence": irrel_audit.get(b_items[u]["orig_id"], {}).get("confidence")}
                              for u in irrel} if irrel_audit else {},
        "frozen_data_sha256": file_sha256(AB / "bfcl" / "data" / "bfcl_formal.jsonl")[:16],
        "statistical_protocol": {
            "metric": "end-to-end accuracy, item-paired",
            "resampling_unit": "item, stratified by category",
            "bootstrap_iterations": 10000, "bootstrap_seed": 20261218,
            "interval_scope": "per-item accuracy averaged over five training seeds",
        },
    }

    # ----------------------------------------------------------- B2 ---------
    b2_items = {it["uid"]: it for it in _jsonl(AB / "toolace" / "data" / "toolace_formal.jsonl")}
    b2_audit_path = _prefer_revision(FIX / "audit" / "toolace_audit_records.jsonl")
    b2_audit = {a["uid"]: a for a in _jsonl(b2_audit_path)}
    b2_uids = observation_order_uids(AB / "toolace" / "data" / "toolace_formal.jsonl",
                                     AB / "toolace" / "results", "s1_seed17")
    assert len(b2_uids) == len(b2_items), "ToolACE uid order does not cover every item"
    b2_tags = b_tags
    b2_raw = {t: {r["uid"]: r for r in _jsonl(AB / "toolace" / "preds" / t / "toolace_formal.jsonl")}
              for t in b2_tags}
    corrected_uids = [u for u in b2_uids if b2_audit[u]["corrected_label_available"]]
    # The previous "162-item exploratory set" mixed three incompatible admission
    # rules (148 audit-confirmed + 11 high-confidence corrections + 3 multi-intent).
    # It is not published; the audit revision notes live in the local, ignored
    # audit directory and are summarised in the public report.

    fields = ("action_correct", "field_correct", "asked_gold_field", "tool_correct",
              "param_key_correct", "param_value_correct", "e2e_correct",
              "format_valid", "is_clarify", "is_call", "is_unavailable",
              "truncated_at_generation_budget")
    b2_flags = {f: {} for f in fields}
    b2_action = {}
    b2_corr = {}
    for t in b2_tags:
        acts, corrv = [], []
        for u in b2_uids:
            it = b2_items[u]
            r = toolace_score(it, b2_raw[t][u].get("raw_output"),
                              b2_raw[t][u].get("output_tokens"))
            for f in fields:
                b2_flags[f].setdefault(t, []).append(bool(r[f]))
            acts.append(ACTION_INDEX.get(r["predicted_action"] or "", 0))
            if u in corrected_uids:
                it2 = dict(it)
                it2["gold"] = b2_audit[u]["corrected_label"]
                it2["kind"] = "call"
                corrv.append(toolace_score(it2, b2_raw[t][u].get("raw_output"),
                                           b2_raw[t][u].get("output_tokens"))["e2e_correct"])
        b2_action[t] = pack_codes(acts)
        b2_corr[t] = pack_bits(corrv)
    b2_bits = {f: {t: pack_bits(b2_flags[f][t]) for t in b2_tags} for f in fields}

    snap["direction_b2"] = {
        "description": (
            "Transfer evaluation on a ToolACE subset: 100 missing-argument items "
            "(gold = clarify) and 100 parameter-complete items (gold = call). "
            "ToolFit-protocol adaptation, not an official score."),
        "kinds": ["clarify", "call"],
        "runs": b2_tags,
        "base_runs_once": True,
        "items": [{"uid": u, "kind": b2_items[u]["kind"],
                   "n_tools": len(b2_items[u]["functions"]),
                   "gold_value_in_question": _value_in_question(b2_items[u]),
                   "injected_history": "Historical dialog data" in b2_items[u]["question"],
                   "audit_category": b2_audit[u]["audited_category"],
                   "audit_confidence": b2_audit[u]["confidence"],
                   "audit_eligible_confirmed_subset": bool(b2_audit[u]["eligible_for_confirmed_subset"]),
                   "corrected_label_available": bool(b2_audit[u]["corrected_label_available"])}
                  for u in b2_uids],
        "flag_bits_by_run": b2_bits,
        "predicted_action_codes_by_run": b2_action,
        "action_codes": list(ACTIONS),
        "observation_order": observation_order_meta(
            "B2", b2_uids, "kind"),
        "stratum_order": [k for k in dict.fromkeys(b2_items[u]["kind"] for u in b2_uids)],
        "corrected_label_uids_local_only": corrected_uids,
        "corrected_label_note": (
            "The 12 corrected-label items were evaluated locally but are NOT published as a "
            "subset: the earlier 162-item 'exploratory' set mixed audit-confirmed items, "
            "high-confidence corrections and multi-intent items under incompatible rules. "
            "Only the frozen 200 and the audit-confirmed 148 are reported."),
        "metric_definitions": {
            "missing_argument_clarification_rate": "action_correct on kind=clarify / all clarify items",
            "correct_clarification_field_rate": "field_correct on kind=clarify / all clarify items",
            "conditional_field_accuracy": "field_correct / items where action_correct",
            "false_call_rate_on_missing_arg": "predicted action == call on kind=clarify / all clarify items",
            "over_clarification_rate_on_complete": (
                "predicted action == clarify on kind=call / all call items. Computed from the "
                "recovered predicted action, NOT as 1 - call_action_accuracy: non-call answers "
                "also include unavailable and format failures."),
            "complete_call_action_accuracy": "action_correct on kind=call / all call items",
            "complete_call_end_to_end_accuracy": "e2e_correct on kind=call / all call items",
            "note": ("e2e_correct on a clarify item means the predicted ACTION is clarify; the "
                     "field is scored separately and the two share a denominator."),
        },
        "audit_protocol": {
            "version": "toolace-audit-v1.0",
            "n_audited": len(b2_audit),
            "method": ("single-agent full semantic review against a frozen protocol; the audit "
                       "worksheet excluded every prediction file. NOT independent human "
                       "multi-annotation."),
            "records_file": b2_audit_path.name,
            "records_sha256": file_sha256(b2_audit_path)[:16],
        },
        "frozen_data_sha256": file_sha256(AB / "toolace" / "data" / "toolace_formal.jsonl")[:16],
        "statistical_protocol": {
            "metric": "end-to-end accuracy, item-paired",
            "resampling_unit": "item, stratified by kind",
            "bootstrap_iterations": 10000, "bootstrap_seed": 20261218,
        },
    }

    snap["provenance"] = {
        "direction_a_manifest_sha256": file_sha256(AB / "design_manifest.json")[:16],
        "direction_b_manifest_sha256": file_sha256(AB / "bfcl" / "bfcl_manifest.json")[:16],
        "direction_b2_manifest_sha256": file_sha256(AB / "toolace" / "toolace_manifest.json")[:16],
        "base_model": "Qwen2.5-1.5B-Instruct (pinned revision)",
        "adapters": "15 frozen LoRA adapters: 3 recipes x 5 training seeds",
        "decoding": "greedy, batch 4, max_new_tokens 128, bfloat16",
        "sampling_seed": 20261218,
        "bootstrap_seed": 20261218,
        "external_sources": [
            {"name": "Berkeley Function-Calling-Leaderboard v4 (subset)",
             "repository": "github.com/ShishirPatil/gorilla", "license": "Apache-2.0"},
            {"name": "ToolACE", "repository": "huggingface.co/datasets/Team-ACE/ToolACE",
             "license": "Apache-2.0"},
        ],
        "known_limitations": [
            "Direction A is a self-built evaluation, not a public benchmark.",
            "Directions B and B2 are ToolFit-protocol adaptations; the numbers are not "
            "official leaderboard scores.",
            "The B2 and BFCL-irrelevance semantic audits are single-agent; no independent "
            "human multi-annotation.",
            "Confidence intervals are conditional on the five training seeds.",
            "External categories are collinear with tool-schema structure; a trivial "
            "structural rule reaches 93.5% action accuracy on BFCL and 71% on ToolACE.",
        ],
    }

    text = json.dumps(snap, ensure_ascii=False, separators=(",", ":"), sort_keys=False)
    hits = privacy_sweep(text)
    if hits:
        raise SystemExit(f"privacy sweep failed, refusing to write: {sorted(set(hits))[:10]}")
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(REPO)}  {OUT.stat().st_size / 1e6:.2f} MB  "
          f"sha256={hashlib.sha256(OUT.read_bytes()).hexdigest()[:16]}")
    print(f"BFCL subsets: " + ", ".join(f"{k}={len(v)}" for k, v in subsets.items()))


if __name__ == "__main__":
    main()