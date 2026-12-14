"""Generate M1 pilot dataset, run shortcut audits, and evaluate Base normal/strong prompts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from toolfit.baselines import (
    evaluate_rule_baseline,
    predict_lexical_matcher,
    predict_request_only_rule,
    predict_tools_only_rule,
    run_tfidf_shortcut_audit,
)
from toolfit.infer import run_inference
from toolfit.pilot_data import write_pilot_dataset
from toolfit.schema import load_samples_jsonl
from toolfit.scorer import score_prediction, summarize_scores

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = REPO_ROOT / "data" / "pilot"
RUN_DIR = REPO_ROOT / "runs" / "v1_m1_pilot"


def _score_inference_rows(samples: list[Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    row_map = {r["sample_id"]: r for r in rows}
    records = [
        score_prediction(s, row_map[s.sample_id]["raw_output"] if s.sample_id in row_map else None)
        for s in samples
    ]
    return summarize_scores(records)


def main() -> None:
    manifest = write_pilot_dataset(PILOT_DIR)
    samples = load_samples_jsonl(PILOT_DIR / "pilot_v1.jsonl")

    shortcut_audit = {
        "request_only_rule": evaluate_rule_baseline(samples, predict_request_only_rule),
        "tools_only_rule": evaluate_rule_baseline(samples, predict_tools_only_rule),
        "lexical_matcher": evaluate_rule_baseline(samples, predict_lexical_matcher),
        "tfidf_group_cv": run_tfidf_shortcut_audit(samples),
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    with (RUN_DIR / "shortcut_audit.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(shortcut_audit, f, ensure_ascii=False, indent=2)

    base_normal_rows = run_inference(
        samples,
        output_jsonl=RUN_DIR / "pred_base_normal.jsonl",
        prompt_mode="normal",
        batch_size=4,
    )
    base_strong_rows = run_inference(
        samples,
        output_jsonl=RUN_DIR / "pred_base_strong.jsonl",
        prompt_mode="strong",
        batch_size=4,
    )

    summary = {
        "pilot_manifest": manifest,
        "baselines": {
            "request_only_rule": shortcut_audit["request_only_rule"],
            "tools_only_rule": shortcut_audit["tools_only_rule"],
            "lexical_matcher": shortcut_audit["lexical_matcher"],
            "base_normal": _score_inference_rows(samples, base_normal_rows),
            "base_strong": _score_inference_rows(samples, base_strong_rows),
        },
        "tfidf_group_cv": shortcut_audit["tfidf_group_cv"],
    }

    with (RUN_DIR / "summary.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=== v1-M1 Pilot Summary ===")
    for name, m in summary["baselines"].items():
        g_strict = m["group_strict_pass"]
        g_fence = m["group_fence_stripped_pass"]
        flip = m["swap_pair_flip"]
        print(
            f"{name:20s} | group_strict={g_strict['count']:2d}/{g_strict['total']:2d} ({g_strict['rate']:.2%}) "
            f"| group_fence={g_fence['count']:2d}/{g_fence['total']:2d} ({g_fence['rate']:.2%}) "
            f"| swap_action_flip={flip['action_flipped']:2d}/{flip['total_pairs']:2d} ({flip['action_flip_rate']:.2%}) "
            f"| layers={m['first_error_layer_counts']}"
        )
    print("=== TF-IDF GroupKFold Shortcut Audit ===")
    for view, res in summary["tfidf_group_cv"].items():
        print(
            f"tfidf_{view:14s} | action_acc={res['action_accuracy']:.2%} "
            f"| swap_action_flip={res['swap_pair_action_flipped']}/{res['swap_pair_total']} ({res['swap_pair_action_flip_rate']:.2%})"
        )


if __name__ == "__main__":
    main()
