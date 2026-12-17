"""Read-only 3-batch review kit renderer and fail-closed human sign-off recorder for test_natgen_v2."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from toolfit.schema import compute_file_sha256, load_samples_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]
P6_DIR = REPO_ROOT / "data" / "v2" / "p6"
DEFAULT_LOG_PATH = P6_DIR / "human_review_log.json"

FROZEN_P6_TEST_SHA256 = "1b0da2eeb519a125f7add50e5af60c816d20fd6ca0b3a86ca306add884799759"
FROZEN_P6_MANIFEST_SHA256 = "fc3030021ad8c8eb5a1ac39ccd63227b9522fbcd79907dfb3abf67470c9ecdfd"

VALID_VERDICTS: frozenset[str] = frozenset(
    {"approved", "flagged_minor", "flagged_ambiguous"}
)
_FORBIDDEN_REVIEWER_RE = re.compile(
    r"(?:^|[\s_\-./])(?:ai|llm|bot|gpt|auto|automated|assistant|claude|chatgpt|openai|gemini)(?:$|[\s_\-./])"
    r"|chatgpt|openai|claude|gemini|assistant",
    re.IGNORECASE,
)


def verify_frozen_p6_sources(root: Path) -> tuple[str, str]:
    """Fail-closed verification that data/v2/p6/test_natgen_v2.jsonl & manifest.json match pinned v2.0.0 hashes."""
    p6_dir = root / "data" / "v2" / "p6"
    manifest_path = p6_dir / "manifest.json"
    data_path = p6_dir / "test_natgen_v2.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing frozen P6 manifest: {manifest_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"Missing frozen test_natgen_v2.jsonl: {data_path}")

    actual_manifest_sha = compute_file_sha256(manifest_path)
    if actual_manifest_sha != FROZEN_P6_MANIFEST_SHA256:
        raise ValueError(
            f"Frozen data/v2/p6/manifest.json SHA256 mismatch: "
            f"{actual_manifest_sha} != {FROZEN_P6_MANIFEST_SHA256}"
        )
    manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_test_sha = manifest_doc.get("files", {}).get("test_natgen_v2.jsonl", {}).get("sha256")
    if manifest_test_sha != FROZEN_P6_TEST_SHA256:
        raise ValueError(
            f"Manifest test_natgen_v2.jsonl entry mismatch: "
            f"{manifest_test_sha!r} != {FROZEN_P6_TEST_SHA256!r}"
        )
    actual_data_sha = compute_file_sha256(data_path)
    if actual_data_sha != FROZEN_P6_TEST_SHA256:
        raise ValueError(
            f"Frozen data/v2/p6/test_natgen_v2.jsonl SHA256 mismatch: "
            f"{actual_data_sha} != {FROZEN_P6_TEST_SHA256}"
        )
    return actual_data_sha, actual_manifest_sha


def _automated_screen_flags(
    entity_id: str,
    tags: list[str],
    req_complete: str,
    req_missing: str,
) -> list[str]:
    """Objective automated pre-screening notes to assist human inspection (not a human verdict)."""
    flags: list[str] = []
    if entity_id in req_missing:
        flags.append("ENTITY_LEAK_IN_MISSING")
    if re.search(r"这批|那批|这些|那些", req_missing):
        flags.append("缺参含复数量词(这批/那批)")
    if "这台集群" in req_missing:
        flags.append("量词偏口语(这台集群)")
    if "那组机器" in req_missing:
        flags.append("缺参用“那组机器”指代集群")
    if "主集群" in req_missing:
        flags.append("缺参用“主集群”(确认是否易被误当固定名)")
    nums = re.findall(r"\d+", req_missing)
    if nums:
        flags.append(f"含干扰数字({','.join(nums)})")
    if "mixed_cn_en_id" in tags:
        flags.append("mixed_cn_en_id(地名前缀)")
    return flags


def render_three_batch_checklists(root: Path) -> str:
    """Render compact 3-batch (24 groups each) review checklists read-only from frozen test_natgen_v2."""
    p6_dir = root / "data" / "v2" / "p6"
    samples = load_samples_jsonl(p6_dir / "test_natgen_v2.jsonl")
    meta_doc = json.loads((p6_dir / "natgen_v2_metadata.json").read_text(encoding="utf-8"))
    meta = meta_doc["meta"]
    by_gid: dict[str, dict[str, Any]] = {}
    for s in samples:
        by_gid.setdefault(s.group_id, {})[s.condition] = s

    src_sha = compute_file_sha256(p6_dir / "test_natgen_v2.jsonl")
    lines = [
        "# ToolFit `test_natgen_v2` 三批人工签审清单（共 72 组 / 每批 24 组）",
        "",
        "- **Review Status**: `automated_audit_only_pending_human_review`（**绝对禁止由 AI 自审标记为 `human_reviewed`**）",
        f"- **Frozen Source**: `data/v2/p6/test_natgen_v2.jsonl` (`sha256={src_sha}`)",
        "- **只读声明**: 本清单严格只读生成，未修改 `test_natgen_v2.jsonl` 与 `data/v2/p6/manifest.json`。",
        "- **3 条件金标口径**: `callable` = 表中“金标 `call`”；`missing_arg` = `clarify(<必填参数>)`；`missing_tool` = `unavailable`（完整请求 + 将★目标工具对称替换为“替”后工具）。",
        "- **签审意见选项**: `approved`（通过） / `flagged_minor`（轻微措辞瑕疵，须附说明） / `flagged_ambiguous`（存在歧义，须附说明）。",
        "",
    ]

    groups = meta["groups"]
    batch_specs = (
        ("第 1 批（01–24 组：`ngv2_blk_000_a` ~ `ngv2_blk_011_b`）", 0, 24),
        ("第 2 批（25–48 组：`ngv2_blk_012_a` ~ `ngv2_blk_023_b`）", 24, 48),
        ("第 3 批（49–72 组：`ngv2_blk_024_a` ~ `ngv2_blk_035_b`）", 48, 72),
    )

    for title, start, end in batch_specs:
        lines.extend(
            [
                f"## {title}",
                "",
                "| # | `group_id` | 域 / 表长 / 槽位 / 改写 | 好工具表（★目标；缺工具替） | 完整请求（`callable` & `missing_tool`） | 缺参请求（`missing_arg`） | 金标 `call` / `clarify` | 自动筛查提示 |",
                "|---:|---|---|---|---|---|---|---|",
            ]
        )
        for idx in range(start, end):
            g = groups[idx]
            gid = g["group_id"]
            sc = by_gid[gid]["callable"]
            sm = by_gid[gid]["missing_arg"]
            st = by_gid[gid]["missing_tool"]
            good_attrs = [t.target_attribute for t in sc.tool_table.tools]
            bad_attrs = [t.target_attribute for t in st.tool_table.tools]
            swapped = next(b for a, b in zip(good_attrs, bad_attrs) if a != b)
            good_disp = ", ".join(
                f"★`{a}`" if a == g["attribute"] else f"`{a}`" for a in good_attrs
            )
            para_zh = "是" if g["paraphrased_tool_desc"] else "否"
            req_param = sm.expected.field
            gold_call = f"`{sc.expected.tool}({req_param}=\"{g['entity_id']}\")` / `clarify({req_param})`"
            flags = _automated_screen_flags(
                g["entity_id"], g["tags"], sc.user_request, sm.user_request
            )
            flag_str = "；".join(flags) if flags else "无明显异常"
            lines.append(
                f"| {idx + 1:02d} | `{gid}` | `{g['domain']}` / {g['table_size']} / `pos_{g['target_slot_1based']}` / {para_zh} "
                f"| {good_disp}（替 `{swapped}`） | {sc.user_request} | {sm.user_request} | {gold_call} | {flag_str} |"
            )
        lines.append("")

    return "\n".join(lines)


def validate_review_payload(
    root: Path,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Fail-closed validation of a human review log payload against pinned frozen test_natgen_v2."""
    expected_data_sha, expected_manifest_sha = verify_frozen_p6_sources(root)
    p6_dir = root / "data" / "v2" / "p6"
    samples = load_samples_jsonl(p6_dir / "test_natgen_v2.jsonl")
    expected_gids = sorted({s.group_id for s in samples})
    if len(expected_gids) != 72:
        raise ValueError(f"Expected 72 groups in test_natgen_v2.jsonl, got {len(expected_gids)}")

    if payload.get("benchmark_name") != "test_natgen_v2":
        raise ValueError(f"Invalid benchmark_name={payload.get('benchmark_name')!r}; expected 'test_natgen_v2'")
    if payload.get("review_status") != "human_reviewed":
        raise ValueError(f"Invalid review_status={payload.get('review_status')!r}; expected 'human_reviewed'")
    if payload.get("frozen_data_untouched") is not True:
        raise ValueError(f"frozen_data_untouched must be True, got {payload.get('frozen_data_untouched')!r}")

    reviewer_id = str(payload.get("reviewer_id", "")).strip()
    if not reviewer_id:
        raise ValueError("reviewer_id must be a non-empty human identifier")
    if _FORBIDDEN_REVIEWER_RE.search(reviewer_id):
        raise ValueError(
            f"Forbidden automated/AI reviewer_id={reviewer_id!r}; human review must be performed by a real researcher"
        )

    reviewed_at = str(payload.get("reviewed_at_utc", "")).strip()
    if not reviewed_at:
        raise ValueError("reviewed_at_utc must be a non-empty ISO-8601 UTC timestamp")
    try:
        parsed_dt = datetime.fromisoformat(reviewed_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 reviewed_at_utc={reviewed_at!r}") from exc
    if parsed_dt.tzinfo is None or parsed_dt.utcoffset() is None or parsed_dt.utcoffset().total_seconds() != 0:
        raise ValueError(f"reviewed_at_utc must specify UTC timezone (Z or +00:00), got {reviewed_at!r}")

    if payload.get("source_test_natgen_v2_sha256") != expected_data_sha:
        raise ValueError(
            f"source_test_natgen_v2_sha256 mismatch: {payload.get('source_test_natgen_v2_sha256')!r} != {expected_data_sha!r}"
        )
    if payload.get("source_p6_manifest_sha256") != expected_manifest_sha:
        raise ValueError(
            f"source_p6_manifest_sha256 mismatch: {payload.get('source_p6_manifest_sha256')!r} != {expected_manifest_sha!r}"
        )

    reviews = payload.get("reviews")
    if not isinstance(reviews, list):
        raise ValueError("reviews must be a list of 72 group entries")

    seen: set[str] = set()
    counts: Counter[str] = Counter()
    for entry in reviews:
        if not isinstance(entry, dict):
            raise ValueError("Each review entry must be a dict")
        gid = str(entry.get("group_id", "")).strip()
        if not gid:
            raise ValueError("Review entry missing group_id")
        if gid in seen:
            raise ValueError(f"Duplicate group_id in reviews: {gid}")
        seen.add(gid)
        verdict = str(entry.get("verdict", "")).strip()
        if verdict not in VALID_VERDICTS:
            raise ValueError(f"Invalid verdict {verdict!r} on {gid}; allowed={sorted(VALID_VERDICTS)}")
        note = str(entry.get("note", "")).strip()
        if verdict != "approved" and not note:
            raise ValueError(f"Flagged group {gid} ({verdict}) must include a non-empty note")
        counts[verdict] += 1

    missing = sorted(set(expected_gids) - seen)
    extra = sorted(seen - set(expected_gids))
    if missing or extra:
        raise ValueError(f"Group coverage mismatch: missing={missing[:5]} ({len(missing)}), extra={extra[:5]} ({len(extra)})")

    expected_summary = {
        "total_groups": 72,
        "approved": int(counts.get("approved", 0)),
        "flagged_minor": int(counts.get("flagged_minor", 0)),
        "flagged_ambiguous": int(counts.get("flagged_ambiguous", 0)),
    }
    if payload.get("summary_counts") != expected_summary:
        raise ValueError(
            f"summary_counts mismatch: got {payload.get('summary_counts')}, expected {expected_summary}"
        )
    return expected_summary


def record_human_review_log(
    root: Path,
    *,
    reviewer_id: str,
    verdicts_by_gid: dict[str, dict[str, str]],
    out_path: Path | None = None,
    reviewed_at_utc: str | None = None,
) -> dict[str, Any]:
    """Validate and write data/v2/p6/human_review_log.json without touching frozen files."""
    src_data_sha, src_manifest_sha = verify_frozen_p6_sources(root)
    p6_dir = root / "data" / "v2" / "p6"
    samples = load_samples_jsonl(p6_dir / "test_natgen_v2.jsonl")
    expected_gids = sorted({s.group_id for s in samples})

    reviews: list[dict[str, str]] = []
    counts: Counter[str] = Counter()
    for gid in expected_gids:
        item = verdicts_by_gid.get(gid)
        if not item:
            raise ValueError(f"Missing human verdict for group_id={gid}")
        verdict = str(item.get("verdict", "")).strip()
        note = str(item.get("note", "")).strip()
        reviews.append({"group_id": gid, "verdict": verdict, "note": note})
        counts[verdict] += 1

    extra = sorted(set(verdicts_by_gid.keys()) - set(expected_gids))
    if extra:
        raise ValueError(f"Unexpected extra group_ids in input: {extra[:5]}")

    payload = {
        "benchmark_name": "test_natgen_v2",
        "review_status": "human_reviewed",
        "reviewer_id": reviewer_id.strip(),
        "reviewed_at_utc": reviewed_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen_data_untouched": True,
        "source_test_natgen_v2_sha256": src_data_sha,
        "source_p6_manifest_sha256": src_manifest_sha,
        "summary_counts": {
            "total_groups": 72,
            "approved": int(counts.get("approved", 0)),
            "flagged_minor": int(counts.get("flagged_minor", 0)),
            "flagged_ambiguous": int(counts.get("flagged_ambiguous", 0)),
        },
        "reviews": reviews,
    }
    validate_review_payload(root, payload)

    target = out_path or (p6_dir / "human_review_log.json")
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return payload


def verify_human_review_log(root: Path, log_path: Path | None = None) -> dict[str, Any]:
    """Load and strictly verify an existing human_review_log.json."""
    target = log_path or (root / "data" / "v2" / "p6" / "human_review_log.json")
    if not target.exists():
        raise FileNotFoundError(f"Missing human review log: {target}")
    payload = json.loads(target.read_text(encoding="utf-8"))
    summary = validate_review_payload(root, payload)
    return {"reviewer_id": payload["reviewer_id"], "summary_counts": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 3-batch review kit or record/verify human_review_log.json")
    parser.add_argument("--render-batches", action="store_true", help="Render 3-batch compact Markdown checklists")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "natgen_v2_review_batches.md")
    parser.add_argument("--record", action="store_true", help="Record real human verdicts into human_review_log.json")
    parser.add_argument("--reviewer", type=str, default="", help="Human reviewer identifier")
    parser.add_argument("--verdicts-json", type=Path, default=None, help="JSON mapping group_id -> {verdict, note}")
    parser.add_argument("--verify", action="store_true", help="Verify existing data/v2/p6/human_review_log.json")
    args = parser.parse_args()

    if args.render_batches:
        text = render_three_batch_checklists(REPO_ROOT)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
        print(f"[OK] Rendered 3-batch review checklists to {args.out}")
        return

    if args.record:
        if not args.verdicts_json or not args.verdicts_json.exists():
            raise FileNotFoundError(f"Missing --verdicts-json file: {args.verdicts_json}")
        verdicts = json.loads(args.verdicts_json.read_text(encoding="utf-8"))
        payload = record_human_review_log(REPO_ROOT, reviewer_id=args.reviewer, verdicts_by_gid=verdicts)
        print(f"[OK] Recorded human review log: {payload['summary_counts']}")
        return

    if args.verify:
        res = verify_human_review_log(REPO_ROOT)
        print(f"[OK] Verified human_review_log.json: {res}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
