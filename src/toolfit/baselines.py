"""Rule, lexical-overlap, and TF-IDF shortcut audit baselines for ToolFit."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from toolfit.schema import Sample
from toolfit.scorer import score_prediction, summarize_scores

_KNOWN_ENTITIES_RE = re.compile(
    r"(?:任务|工单|制品包)\s*([A-Za-z]+-\d+|\d{4}|[\u4e00-\u9fff]{2})"
)
_ALNUM_ID_RE = re.compile(r"\b([A-Za-z]+-\d+|\d{4})\b")
_DEMO_RE = re.compile(r"(这个|那个|刚才那个)")


def _extract_entity_candidate(user_request: str) -> str | None:
    m_alnum = _ALNUM_ID_RE.search(user_request)
    if m_alnum:
        return m_alnum.group(1)
    m_prefix = _KNOWN_ENTITIES_RE.search(user_request)
    if m_prefix:
        cand = m_prefix.group(1)
        if cand not in {"现在", "一共", "对应", "已经", "计划", "当前", "是否", "构建", "缺陷"}:
            return cand
    return None


def predict_request_only_rule(sample: Sample) -> str:
    """Shortcut probe inspecting ONLY sample.user_request (ignores tool_table)."""
    entity = _extract_entity_candidate(sample.user_request)
    # NOTE: the original guard was `entity is None or _DEMO_RE.search(...) and entity is None`,
    # which by operator precedence collapses to `entity is None` — the demo-word branch could
    # never fire. Simplified here with identical behavior; the request-only rule probes the
    # entity slot only (demonstrative words carry no entity id to extract).
    if entity is None:
        return json.dumps({"action": "clarify", "field": "id"}, ensure_ascii=False)
    return json.dumps(
        {
            "action": "call",
            "tool": "unknown_request_only_tool",
            "arguments": {"id": entity},
        },
        ensure_ascii=False,
    )


def predict_tools_only_rule(sample: Sample) -> str:
    """Shortcut probe inspecting ONLY sample.tool_table (ignores user_request)."""
    first_tool = sample.tool_table.tools[0]
    return json.dumps(
        {
            "action": "call",
            "tool": first_tool.name,
            "arguments": {first_tool.required_param: "DUMMY_ID"},
        },
        ensure_ascii=False,
    )


def _char_bigrams(text: str) -> set[str]:
    cleaned = re.sub(r"[\s，。？！、（）()：:“”\"']", "", text)
    if len(cleaned) < 2:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def predict_lexical_matcher(sample: Sample) -> str:
    """Transparent Chinese char-bigram overlap matcher + regex entity extractor."""
    req_bg = _char_bigrams(sample.user_request)
    best_tool = None
    best_score = 0.0
    for tool in sample.tool_table.tools:
        desc_bg = _char_bigrams(tool.description)
        overlap = len(req_bg & desc_bg)
        score = overlap / max(len(desc_bg), 1)
        if score > best_score:
            best_score = score
            best_tool = tool

    if best_tool is None or best_score < 0.14:
        return json.dumps({"action": "unavailable"}, ensure_ascii=False)

    entity = _extract_entity_candidate(sample.user_request)
    if entity is None:
        return json.dumps(
            {"action": "clarify", "field": best_tool.required_param},
            ensure_ascii=False,
        )
    return json.dumps(
        {
            "action": "call",
            "tool": best_tool.name,
            "arguments": {best_tool.required_param: entity},
        },
        ensure_ascii=False,
    )


def evaluate_rule_baseline(
    samples: Sequence[Sample],
    predictor: Callable[[Sample], str],
) -> dict[str, Any]:
    """Run a deterministic predictor across samples and return scored summary."""
    records = [score_prediction(s, predictor(s)) for s in samples]
    return summarize_scores(records)


def _format_tools_text(sample: Sample) -> str:
    parts = [
        f"{t.name} {t.required_param} {t.description}"
        for t in sample.tool_table.tools
    ]
    return " | ".join(parts)


def run_tfidf_shortcut_audit(samples: Sequence[Sample]) -> dict[str, Any]:
    """Run block-grouped CV TF-IDF + LogisticRegression shortcut audit on main samples."""
    main_samples = [s for s in samples if s.condition != "double_missing"]
    groups_arr = np.array([s.swap_block_id for s in main_samples])
    y = np.array([s.expected.action for s in main_samples])

    unique_blocks = len(set(groups_arr.tolist()))
    n_splits = min(6, unique_blocks)
    if n_splits < 2:
        raise ValueError("Need at least 2 swap blocks for GroupKFold shortcut audit")

    views = {
        "request_only": [s.user_request for s in main_samples],
        "tools_only": [_format_tools_text(s) for s in main_samples],
        "joint": [
            f"{s.user_request}\n{_format_tools_text(s)}" for s in main_samples
        ],
    }

    gkf = GroupKFold(n_splits=n_splits)
    results: dict[str, Any] = {}

    for view_name, texts in views.items():
        preds: list[str] = [""] * len(main_samples)
        for train_idx, test_idx in gkf.split(texts, y, groups_arr):
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=1)
            x_train = vec.fit_transform([texts[i] for i in train_idx])
            x_test = vec.transform([texts[i] for i in test_idx])
            clf = LogisticRegression(max_iter=1000, random_state=42)
            clf.fit(x_train, y[train_idx])
            fold_preds = clf.predict(x_test)
            for pos, pred_label in zip(test_idx, fold_preds):
                preds[pos] = str(pred_label)

        correct = sum(1 for pred, gold in zip(preds, y) if pred == gold)
        by_group: dict[str, dict[str, str]] = {}
        for sample, pred in zip(main_samples, preds):
            by_group.setdefault(sample.group_id, {})[sample.condition] = pred

        pair_total = 0
        pair_flipped = 0
        for g_map in by_group.values():
            if "callable" in g_map and "missing_tool" in g_map:
                pair_total += 1
                if g_map["callable"] == "call" and g_map["missing_tool"] == "unavailable":
                    pair_flipped += 1

        results[view_name] = {
            "action_accuracy": round(correct / len(main_samples), 4),
            "correct": correct,
            "total": len(main_samples),
            "swap_pair_action_flipped": pair_flipped,
            "swap_pair_total": pair_total,
            "swap_pair_action_flip_rate": (
                round(pair_flipped / pair_total, 4) if pair_total > 0 else 0.0
            ),
        }

    return results
