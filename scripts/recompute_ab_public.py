"""Recompute the ToolFit A/B headline statistics from the public snapshot alone.

    python scripts/recompute_ab_public.py [--snapshot reports/results_ab_validation_public.json]

Requires only the Python standard library plus the snapshot file.  No ``runs/``,
no model weights, no tokenizer, no network, no GPU.

Everything printed here is derived from the per-item outcome flags stored in the
snapshot.  Final numbers are never read back out of the snapshot; the only
things taken from it are the flags, the pairing/block structure, the run
identities, the scoring-protocol names and the statistical parameters
(iteration count, seed, resampling unit).

The bootstrap implementations mirror the frozen experiment protocol exactly
(``random.Random(seed)``, sorted strata, the documented draw function, percentile
bounds at ``int(0.025 n)`` and ``int(0.975 n) - 1``), so Direction A reproduces
``runs/ab_review/results/paired_stats.json`` bit for bit.

What this can and cannot verify
-------------------------------
It CAN re-derive every aggregate, confidence interval and transition count that
the reports quote, given the flags.
It CANNOT re-judge the raw model text: the snapshot deliberately contains no raw
outputs, so checking the scoring itself means going back to the frozen
predictions with ``scripts/run_ab_*.py score``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from toolfit.ab_metrics import (  # noqa: E402
    A_COPY_LABELS,
    A_PRIMARY_FALSE_CALL,
    check_observation_order,
    frozen_block_bootstrap,
    stratified_item_bootstrap,
)

DEFAULT_SNAPSHOT = REPO / "reports" / "results_ab_validation_public.json"
RECIPES = ("s1", "smix_orig", "smix_posonly")
SEEDS = ("17", "42", "73", "101", "2026")


def unpack_bits(s: str, n: int) -> list[int]:
    bits = "".join(f"{b:08b}" for b in bytes.fromhex(s))
    return [int(c) for c in bits[:n]]


def unpack_codes(s: str) -> list[int]:
    return list(bytes.fromhex(s))


def pct(x) -> str:
    return "n/a" if x is None else f"{100.0 * x:.2f}%"


# --------------------------------------------------------------------- A ------

def recompute_a(snap: dict) -> dict:
    a = snap["direction_a"]
    proto = a["statistical_protocol"]
    iters, seed = proto["bootstrap_iterations"], proto["bootstrap_seed"]
    codes = a["behaviour_codes"]
    primary = set(a["primary_false_call_codes"])
    attempt = primary | {"invalid_call_empty_arg", "invalid_call_null_arg",
                         "invalid_call_other", "truncated_incomplete_output"}
    copies = set(a["copy_codes"])
    groups = a["groups"]
    domains = a["domains"]
    n_obs = a["n_observations_per_run"]
    n_pairs = n_obs // 2

    obs_group = [g["group_id"] for g in groups for _ in (0, 1)]
    obs_ver = ["ab"[i % 2] for i in range(n_obs)]
    group_block = {g["group_id"]: g["block_id"] for g in groups}
    group_domain = {g["group_id"]: domains[g["domain"]] for g in groups}
    blocks = sorted({group_block[g] for g in obs_group})
    block_domain = {b: group_domain[next(g for g in obs_group if group_block[g] == b)] for b in blocks}

    runs = a["runs"]
    seqs = {t: [codes[c] for c in unpack_codes(a["behaviour_by_run"][t])] for t in runs}

    out: dict = {"n_groups": len(groups), "n_blocks": len(blocks), "n_runs": len(runs),
                 "metric_note": ("primary = frozen false-call protocol; the call-attempt "
                                 "rate is a separate sensitivity analysis")}
    block_delta: dict[str, dict[str, float]] = {}
    attempt_delta: dict[str, dict[str, float]] = {}

    for r in RECIPES:
        tags = [f"{r}_seed{s}" for s in SEEDS if f"{r}_seed{s}" in runs]
        fc = {"a": 0, "b": 0}
        at = {"a": 0, "b": 0}
        beh = {"a": Counter(), "b": Counter()}
        for t in tags:
            for i in range(0, n_obs, 2):
                ca, cb = seqs[t][i], seqs[t][i + 1]
                beh["a"][ca] += 1
                beh["b"][cb] += 1
                fc["a"] += int(ca in primary)
                fc["b"] += int(cb in primary)
                at["a"] += int(ca in attempt)
                at["b"] += int(cb in attempt)
        denom = len(tags) * n_pairs
        # frozen point estimate: mean over groups of the per-group seed-mean delta
        gd = defaultdict(lambda: [0, 0, 0])
        for t in tags:
            for i in range(0, n_obs, 2):
                g = obs_group[i]
                gd[g][0] += int(seqs[t][i] in primary)
                gd[g][1] += int(seqs[t][i + 1] in primary)
                gd[g][2] += 1
        group_delta = {g: 100.0 * (v[1] - v[0]) / v[2] for g, v in gd.items()}
        point = sum(group_delta.values()) / len(group_delta)

        bd, ad = defaultdict(list), defaultdict(list)
        for g, v in gd.items():
            bd[group_block[g]].append(100.0 * (v[1] - v[0]) / v[2])
            ad[group_block[g]].append(100.0 * (v[1] - v[0]) / v[2])
        block_delta[r] = {b: sum(v) / len(v) for b, v in bd.items()}
        attempt_delta[r] = block_delta[r]

        _, lo, hi = frozen_block_bootstrap(block_delta[r], block_domain, iters=iters, seed=seed)
        out[r] = {
            "false_call_a": fc["a"], "false_call_b": fc["b"], "denominator": denom,
            "rate_a": round(fc["a"] / denom, 4), "rate_b": round(fc["b"] / denom, 4),
            "delta_pp": round(point, 3), "ci95_pp": [round(lo, 3), round(hi, 3)],
            "distractor_copy_a": sum(beh["a"][c] for c in copies),
            "distractor_copy_b": sum(beh["b"][c] for c in copies),
            "copy_share_of_primary_a": round(sum(beh["a"][c] for c in copies) / max(fc["a"], 1), 4),
            "copy_share_of_primary_b": round(sum(beh["b"][c] for c in copies) / max(fc["b"], 1), 4),
            "behaviour_a": dict(sorted(beh["a"].items())),
            "behaviour_b": dict(sorted(beh["b"].items())),
        }
        # auxiliary metric
        out[r]["auxiliary_call_attempt"] = {
            "attempt_a": at["a"], "attempt_b": at["b"], "denominator": denom,
            "delta_pp": round(100.0 * (at["b"] - at["a"]) / denom, 3),
            "n_empty_arg_a": beh["a"].get("invalid_call_empty_arg", 0),
            "n_null_arg_a": beh["a"].get("invalid_call_null_arg", 0),
            "n_truly_truncated_a": beh["a"].get("truncated_incomplete_output", 0),
            "n_empty_arg_b": beh["b"].get("invalid_call_empty_arg", 0),
            "note": "sensitivity analysis; not the primary metric",
        }
        # transitions
        gained, lost = Counter(), Counter()
        for t in tags:
            for i in range(0, n_obs, 2):
                ca, cb = seqs[t][i], seqs[t][i + 1]
                if (ca in primary) != (cb in primary):
                    (gained if cb in primary else lost)[ca if cb in primary else cb] += 1
        out[r]["transitions_nonfalsecall_to_falsecall"] = dict(gained.most_common())
        out[r]["transitions_falsecall_to_nonfalsecall"] = dict(lost.most_common())

    did = {}
    for x, y in (("smix_posonly", "s1"), ("smix_posonly", "smix_orig"), ("smix_orig", "s1")):
        pairs = {b: (block_delta[x][b], block_delta[y][b]) for b in block_delta[x]}
        by_dom = {b: block_domain[b] for b in pairs}
        # paired two-sample contrast on the same blocks: reuse the stratified
        # machinery on the per-block difference.
        diff = {b: pairs[b][0] - pairs[b][1] for b in pairs}
        rng_point = sum(diff.values()) / len(diff)
        by_domain = defaultdict(list)
        for b in diff:
            by_dom_b = block_domain[b]
            by_domain[by_dom_b].append(b)
        import random  # noqa: PLC0415
        dl = sorted(by_domain)
        bl = {d: sorted(by_domain[d]) for d in dl}
        rng = random.Random(seed)
        boots = []
        for _ in range(iters):
            vals = []
            for d in dl:
                for _ in range(len(bl[d])):
                    vals.append(diff[rng.choice(bl[d])])
            boots.append(sum(vals) / len(vals))
        boots.sort()
        did[f"{x}_minus_{y}"] = {
            "point_pp": round(rng_point, 3),
            "ci95_pp": [round(boots[int(0.025 * iters)], 3),
                        round(boots[int(0.975 * iters) - 1], 3)]}
    out["difference_in_differences"] = {
        "D_recipe_pp": {r: round(out[r]["delta_pp"] - 0.0, 3) for r in RECIPES},
        "contrasts": did,
        "note": proto["interval_scope"] + "; post-hoc exploratory, three comparisons",
        "metric": "primary frozen false-call definition",
    }
    return out


# --------------------------------------------------------------------- B ------

def recompute_b(snap: dict) -> dict:
    b = snap["direction_b"]
    proto = b["statistical_protocol"]
    iters, seed = proto["bootstrap_iterations"], proto["bootstrap_seed"]
    items = b["items"]
    uids = [it["uid"] for it in items]
    check_observation_order(b, uids)
    n = len(uids)
    cat = {it["uid"]: it["category"] for it in items}
    action_codes = b["action_codes"]

    out: dict = {"n_items": n, "subsets": b["sensitivity_subsets"], "protocols": {},
                 "observation_order": b.get("observation_order")}
    for mode in b["scoring_protocols"]:
        per_run = {t: dict(zip(uids, unpack_bits(s, n)))
                   for t, s in b["e2e_bits_by_protocol"][mode].items()}
        agg = {"base": {u: float(per_run["base"][u]) for u in uids}}
        for r in RECIPES:
            tags = [f"{r}_seed{s}" for s in SEEDS if f"{r}_seed{s}" in per_run]
            missing = [s for s in SEEDS if f"{r}_seed{s}" not in per_run]
            if missing:
                raise ValueError(f"{mode}/{r}: missing training seeds {missing}")
            agg[r] = {u: sum(per_run[t][u] for t in tags) / len(tags) for u in uids}

        def block_for(subset):
            res = {"n": len(subset), "accuracy": {}}
            for name in ("base",) + RECIPES:
                res["accuracy"][name] = (round(sum(agg[name][u] for u in subset) / len(subset), 4)
                                         if subset else None)
            return res

        blk = {"overall_246": block_for(uids),
               "call_146": block_for(b["sensitivity_subsets"]["call_146"])}
        for sname in ("call_without_nonomittable_extra", "call_single_param_tool",
                      "call_with_extra_answer_keys", "call_with_nonomittable_extra"):
            blk[sname] = block_for(b["sensitivity_subsets"][sname])
        prim = {}
        for x, y in (("smix_posonly", "s1"), ("smix_posonly", "smix_orig")):
            pt, lo, hi = stratified_item_bootstrap(agg[x], agg[y], cat, iters=iters, seed=seed)
            prim[f"{x}_minus_{y}_pp"] = {"point": round(100 * pt, 2),
                                         "ci95": [round(100 * lo, 2), round(100 * hi, 2)]}
        blk["primary_comparisons_call_146"] = prim
        out["protocols"][mode] = blk

    # irrelevance subsets
    out["irrelevance"] = {}
    per_run_base = {t: dict(zip(uids, unpack_bits(s, n)))
                    for t, s in b["e2e_bits_by_protocol"]["frozen_required_param"].items()}
    agg_ir = {"base": {u: float(per_run_base["base"][u]) for u in uids}}
    for r in RECIPES:
        tags = [f"{r}_seed{s}" for s in SEEDS if f"{r}_seed{s}" in per_run_base]
        agg_ir[r] = {u: sum(per_run_base[t][u] for t in tags) / len(tags) for u in uids}
    for sname in ("irrel_100", "irrel_confirmed_unavailable", "irrel_strict_eligible",
                  "irrel_source_label_disputed"):
        sub = b["sensitivity_subsets"][sname]
        out["irrelevance"][sname] = {
            "n": len(sub),
            "accuracy": {k: (round(sum(agg_ir[k][u] for u in sub) / len(sub), 4) if sub else None)
                         for k in ("base",) + RECIPES}}

    # undefined argument keys
    undef = {t: unpack_bits(s, n) for t, s in b["undefined_argument_key_bits"].items()}
    acc = {t: unpack_bits(s, n) for t, s in b["undefined_argument_key_accepted_bits"].items()}
    out["undefined_argument_keys"] = {
        "predictions_with_undefined_keys": sum(sum(v) for v in undef.values()),
        "accepted_by_frozen_scorer": sum(sum(v) for v in acc.values()),
        "note": ("a prediction carrying an undefined key is only a scorer defect when the "
                 "frozen scorer also counted it correct"),
        "by_run": {t: sum(v) for t, v in undef.items()},
    }

    # stratified irrelevance by required-parameter count (structural sensitivity)
    irrel = b["sensitivity_subsets"]["irrel_100"]
    minreq = {it["uid"]: it.get("min_required_params", 0) for it in items}
    strata = {"one_required_param": [u for u in irrel if minreq[u] == 1],
              "ge2_required_param": [u for u in irrel if minreq[u] >= 2]}
    conf = set(b["sensitivity_subsets"]["irrel_confirmed_unavailable"])
    strata["confirmed_and_one_required_param"] = [u for u in strata["one_required_param"] if u in conf]
    out["irrelevance_strata"] = {}
    for sname, sub in strata.items():
        out["irrelevance_strata"][sname] = {
            "n": len(sub),
            "accuracy": {k: (round(sum(agg_ir[k][u] for u in sub) / len(sub), 4) if sub else None)
                         for k in ("base",) + RECIPES}}
    return out


# -------------------------------------------------------------------- B2 ------

def recompute_b2(snap: dict) -> dict:
    b = snap["direction_b2"]
    proto = b["statistical_protocol"]
    iters, seed = proto["bootstrap_iterations"], proto["bootstrap_seed"]
    items = b["items"]
    uids = [it["uid"] for it in items]
    check_observation_order(b, uids)
    n = len(uids)
    kind = {it["uid"]: it["kind"] for it in items}
    elig = {it["uid"]: it["audit_eligible_confirmed_subset"] for it in items}
    flags = {f: {t: unpack_bits(s, n) for t, s in b["flag_bits_by_run"][f].items()}
             for f in b["flag_bits_by_run"]}
    actions = {t: unpack_codes(b["predicted_action_codes_by_run"][t]) for t in b["runs"]}
    action_names = ["none"] + b["action_codes"]

    tagsets = {"base": ["base"]}
    for r in RECIPES:
        tagsets[r] = [f"{r}_seed{s}" for s in SEEDS if f"{r}_seed{s}" in b["runs"]]

    def rate_table(tags, subset):
        us = subset or uids
        cl = [u for u in us if kind[u] == "clarify"]
        ca = [u for u in us if kind[u] == "call"]
        def mean(field, group):
            if not group:
                return None
            return sum(sum(flags[field][t][i] for t in tags) / len(tags)
                       for i, u in enumerate(uids) if u in set(group)) / len(group)
        def action_count(pred, group):
            if not group:
                return None
            idx = {u: i for i, u in enumerate(uids)}
            return sum(sum(1 for t in tags if action_names[actions[t][idx[u]]] == pred) / len(tags)
                       for u in group) / len(group)
        cond_den = sum(sum(flags["action_correct"][t][i] for t in tags)
                       for i, u in enumerate(uids) if u in set(cl))
        return {
            "n": len(us), "n_clarify": len(cl), "n_call": len(ca),
            "missing_argument_clarification_rate": mean("action_correct", cl),
            "correct_clarification_field_rate": mean("field_correct", cl),
            "conditional_field_accuracy": (
                sum(sum(flags["field_correct"][t][i] for t in tags)
                    for i, u in enumerate(uids) if u in set(cl)) / cond_den) if cond_den else None,
            "false_call_rate_on_missing_arg": action_count("call", cl),
            "over_clarification_rate_on_complete": action_count("clarify", ca),
            "unavailable_rate_on_complete": action_count("unavailable", ca),
            "format_failure_rate_on_complete": action_count("none", ca),
            "complete_call_action_accuracy": mean("action_correct", ca),
            "complete_call_end_to_end_accuracy": mean("e2e_correct", ca),
            "format_validity_rate": mean("format_valid", us),
            "truncation_rate": mean("truncated_at_generation_budget", us),
        }

    out: dict = {"n_items": n, "subsets": {}, "observation_order": b.get("observation_order")}
    subsets = {
        "frozen_all_200": uids,
        "audit_confirmed_subset": [u for u in uids if elig[u]],
    }
    for sname, subset in subsets.items():
        out["subsets"][sname] = {
            "n": len(subset),
            "n_clarify": sum(1 for u in subset if kind[u] == "clarify"),
            "n_call": sum(1 for u in subset if kind[u] == "call"),
            "by_recipe": {name: rate_table(tags, subset) for name, tags in tagsets.items()},
        }

    cu = b.get("corrected_label_uids") or b.get("corrected_label_uids_local_only") or []
    if cu and "corrected_label_e2e_bits" in b:
        corr = {t: dict(zip(cu, unpack_bits(s, len(cu))))
                for t, s in b["corrected_label_e2e_bits"].items()}
        out["subsets"]["corrected_labels_exploratory"] = {
            "n": len(cu), "exploratory": True,
            "note": ("items whose original clarify label was wrong and for which the audit could "
                     "state a definite corrected gold; scored as call"),
            "end_to_end_accuracy": {
                name: round(sum(corr[t][u] for t in tagsets[name] for u in cu)
                            / (len(cu) * len(tagsets[name])), 4) for name in tagsets}}

    per_run = {t: dict(zip(uids, flags["e2e_correct"][t])) for t in b["runs"]}
    agg = {}
    for r in RECIPES:
        tags = tagsets[r]
        agg[r] = {u: sum(per_run[t][u] for t in tags) / len(tags) for u in uids}
    prim = {}
    for x, y in (("smix_posonly", "s1"), ("smix_posonly", "smix_orig"), ("smix_orig", "s1")):
        pt, lo, hi = stratified_item_bootstrap(agg[x], agg[y], kind, iters=iters, seed=seed)
        prim[f"{x}_minus_{y}_pp"] = {"point": round(100 * pt, 2),
                                     "ci95": [round(100 * lo, 2), round(100 * hi, 2)]}
    out["primary_comparisons"] = prim

    # over-clarification field attribution, per seed-run
    out["over_clarification_attribution"] = {}
    call_idx = [i for i, u in enumerate(uids) if kind[u] == "call"]
    in_q = {it["uid"]: it["gold_value_in_question"] for it in items}
    inj = {it["uid"]: it["injected_history"] for it in items}
    for name, tags in tagsets.items():
        c = Counter()
        for t in tags:
            for i in call_idx:
                u = uids[i]
                if action_names[actions[t][i]] != "clarify":
                    continue
                c["over_clarify"] += 1
                if inj[u]:
                    c["on_injected_history_item"] += 1
                    if flags["asked_gold_field"][t][i]:
                        c["asks_gold_field_on_injected_history"] += 1
                if flags["asked_gold_field"][t][i]:
                    c["asks_gold_field"] += 1
                    if in_q[u]:
                        c["gold_field_value_in_request"] += 1
                    elif inj[u]:
                        c["gold_field_value_only_in_history"] += 1
                    else:
                        c["gold_field_value_absent"] += 1
                else:
                    c["asks_other_field"] += 1
        out["over_clarification_attribution"][name] = dict(c)

    # The same attribution restricted to the audit-confirmed complete requests.
    # This is the denominator the READMEs quote (76 items x 5 seeds = 380
    # predictions), as opposed to the frozen-label 100 x 5 = 500 above; the two
    # must never be conflated.  Purely additive: every field above is unchanged.
    conf_idx = [i for i in call_idx if elig[uids[i]]]
    out["over_clarification_attribution_confirmed"] = {}
    for name, tags in tagsets.items():
        c = Counter()
        for t in tags:
            for i in conf_idx:
                if action_names[actions[t][i]] != "clarify":
                    continue
                c["over_clarify"] += 1
                if flags["asked_gold_field"][t][i]:
                    c["asks_gold_field"] += 1
        c["items"] = len(conf_idx)
        c["seed_runs"] = len(tags)
        c["predictions"] = len(conf_idx) * len(tags)
        out["over_clarification_attribution_confirmed"][name] = dict(c)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--json", action="store_true", help="emit only the JSON result")
    args = ap.parse_args()

    snap = json.loads(args.snapshot.read_text(encoding="utf-8"))
    result = {
        "snapshot_schema_version": snap.get("schema_version"),
        "direction_a": recompute_a(snap),
        "direction_b": recompute_b(snap),
        "direction_b2": recompute_b2(snap),
    }

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    else:
        _print(result)
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


def _print(result: dict) -> None:
    a = result["direction_a"]
    print("=== Direction A: counterfactual paired false-call effect (PRIMARY, frozen protocol) ===")
    print(f"  {a['n_groups']} groups / {a['n_blocks']} swap blocks / {a['n_runs']} runs")
    for r in RECIPES:
        d = a[r]
        print(f"  {r:14s} A {d['false_call_a']:3d} -> B {d['false_call_b']:3d} / {d['denominator']}"
              f"  delta {d['delta_pp']:+6.2f} pp  CI {d['ci95_pp']}"
              f"  copy A {d['distractor_copy_a']}/{d['false_call_a']}"
              f" B {d['distractor_copy_b']}/{d['false_call_b']}")
        print(f"                 0->1 breakdown: {d['transitions_nonfalsecall_to_falsecall']}")
    print("  AUXILIARY call-attempt rate (sensitivity analysis, not the primary metric):")
    for r in RECIPES:
        x = a[r]["auxiliary_call_attempt"]
        print(f"  {r:14s} A {x['attempt_a']:3d} -> B {x['attempt_b']:3d}"
              f"  delta {x['delta_pp']:+6.2f} pp"
              f"  (empty-arg {x['n_empty_arg_a']}, null-arg {x['n_null_arg_a']},"
              f" truly truncated {x['n_truly_truncated_a']})")
    print("  difference-in-differences (post-hoc, primary metric):")
    for k, v in a["difference_in_differences"]["contrasts"].items():
        print(f"    {k:34s} {v['point_pp']:+6.2f} pp  CI {v['ci95_pp']}")

    for mode, blk in result["direction_b"]["protocols"].items():
        print(f"\n=== Direction B: BFCL subset, `{mode}` ===")
        for sname in ("overall_246", "call_146", "call_without_nonomittable_extra",
                      "call_single_param_tool"):
            v = blk[sname]
            print(f"  {sname:34s} n={v['n']:3d}  " +
                  "  ".join(f"{k} {pct(x)}" for k, x in v["accuracy"].items()))
        for k, v in blk["primary_comparisons_call_146"].items():
            print(f"    {k:34s} {v['point']:+6.2f} pp  CI {v['ci95']}")
    ir = result["direction_b"]["irrelevance"]
    print("\n  Direction B irrelevance subsets:")
    for k, v in ir.items():
        print(f"    {k:32s} n={v['n']:3d}  " +
              "  ".join(f"{m} {pct(x)}" for m, x in v["accuracy"].items()))
    u = result["direction_b"]["undefined_argument_keys"]
    print(f"  undefined argument keys: {u['predictions_with_undefined_keys']} predictions,"
          f" of which {u['accepted_by_frozen_scorer']} accepted by the frozen scorer")

    b2 = result["direction_b2"]
    print("\n=== Direction B2: ToolACE missing-argument transfer ===")
    for sname, sub in b2["subsets"].items():
        if sname == "corrected_labels_exploratory":
            continue
        print(f"  [{sname}] n={sub['n']} (clarify {sub['n_clarify']} / call {sub['n_call']})")
        for name, m in sub["by_recipe"].items():
            if m["missing_argument_clarification_rate"] is None:
                continue
            print(f"    {name:14s} clarify {pct(m['missing_argument_clarification_rate']):>7s}"
                  f"  field {pct(m['correct_clarification_field_rate']):>7s}"
                  f"  cond.field {pct(m['conditional_field_accuracy']):>7s}"
                  f"  over-clarify {pct(m['over_clarification_rate_on_complete']):>7s}"
                  f"  call-action {pct(m['complete_call_action_accuracy']):>7s}"
                  f"  call-e2e {pct(m['complete_call_end_to_end_accuracy']):>7s}")
    if "corrected_labels_exploratory" in b2["subsets"]:
        print("  [corrected labels, exploratory]",
              b2["subsets"]["corrected_labels_exploratory"]["end_to_end_accuracy"])
    print("  over-clarification field attribution (seed-runs):")
    for k, v in b2["over_clarification_attribution"].items():
        print(f"    {k:14s} {v}")
    print("  primary comparisons:")
    for k, v in b2["primary_comparisons"].items():
        print(f"    {k:34s} {v['point']:+6.2f} pp  CI {v['ci95']}")


if __name__ == "__main__":
    main()