"""Negative tests for the run-integrity guards (P1-5).

Every test builds its own tiny temporary fixture; none of them touch `runs/`
or any frozen artifact.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from toolfit.runintegrity import (  # noqa: E402
    check_predictions,
    check_run_matrix,
    file_sha256,
    load_jsonl,
    refuse_overwrite,
    verify_manifest_binding,
)


def _write_jsonl(path: Path, uids, *, with_error_at=None, truncate_at=None):
    lines = []
    for i, u in enumerate(uids):
        row = {"uid": u, "raw_output": "{}", "error": None}
        if with_error_at == i:
            row["error"] = "CUDA error"
        lines.append(json.dumps(row))
    text = "\n".join(lines) + "\n"
    if truncate_at is not None:
        text = text[:truncate_at]
    path.write_text(text, encoding="utf-8")


UIDS = [f"u{i}" for i in range(6)]


# ------------------------------------------------------------- happy path ----

def test_complete_prediction_file_passes(tmp_path):
    p = tmp_path / "preds.jsonl"
    _write_jsonl(p, UIDS)
    rep = check_predictions(p, UIDS)
    assert rep.ok and rep.problems == []


# --------------------------------------------------------- missing / extra ---

def test_missing_prediction_file_is_reported(tmp_path):
    rep = check_predictions(tmp_path / "nope.jsonl", UIDS)
    assert not rep.ok and rep.problems == ["file_missing"]


def test_missing_uid_is_detected_even_when_row_count_is_wrong(tmp_path):
    p = tmp_path / "preds.jsonl"
    _write_jsonl(p, UIDS[:5])
    rep = check_predictions(p, UIDS)
    assert not rep.ok
    assert any(x.startswith("missing_uids") for x in rep.problems)


def test_duplicate_uid_is_detected(tmp_path):
    p = tmp_path / "preds.jsonl"
    _write_jsonl(p, UIDS[:-1] + [UIDS[0]])
    rep = check_predictions(p, UIDS)
    assert not rep.ok
    assert any(x.startswith("duplicate_uids") for x in rep.problems)


def test_same_row_count_but_swapped_uid_set_is_detected(tmp_path):
    """The silent failure mode a length-only check cannot see."""
    p = tmp_path / "preds.jsonl"
    _write_jsonl(p, UIDS[:-1] + ["completely_different_id"])
    rep = check_predictions(p, UIDS)
    assert not rep.ok
    joined = " ".join(rep.problems)
    assert "missing_uids:1" in joined and "unexpected_uids:1" in joined


def test_error_rows_invalidate_the_cache(tmp_path):
    p = tmp_path / "preds.jsonl"
    _write_jsonl(p, UIDS, with_error_at=2)
    rep = check_predictions(p, UIDS)
    assert not rep.ok and "error_rows_present" in rep.problems


# ----------------------------------------------------------- corrupt input ---

def test_truncated_file_is_reported_as_unreadable_not_as_complete(tmp_path):
    p = tmp_path / "preds.jsonl"
    _write_jsonl(p, UIDS, truncate_at=40)
    rep = check_predictions(p, UIDS)
    assert not rep.ok
    assert any(x.startswith("file_unreadable") for x in rep.problems)


def test_load_jsonl_names_the_offending_line(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n{"b": \n{"c": 3}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_jsonl(p)


# ------------------------------------------------------------- run matrix ----

def test_run_matrix_reports_missing_seeds():
    complete, missing, unexpected = check_run_matrix(
        {"s1_seed17", "s1_seed42"}, {"s1_seed17", "s1_seed42", "s1_seed73"})
    assert not complete and missing == ["s1_seed73"] and unexpected == []


def test_run_matrix_flags_unexpected_runs_without_blocking():
    """A leftover run is reported but must not block publishing over a complete matrix."""
    complete, missing, unexpected = check_run_matrix({"a", "b", "zz"}, {"a", "b"})
    assert complete and missing == [] and unexpected == ["zz"]


def test_run_matrix_complete_matrix():
    assert check_run_matrix({"a", "b"}, {"a", "b"}) == (True, [], [])


# ------------------------------------------------------- manifest binding ----

def test_data_hash_mismatch_is_detected(tmp_path):
    data = tmp_path / "formal.jsonl"
    data.write_text("{}\n", encoding="utf-8")
    manifest = {"data": {"formal_sha256": "0" * 64}}
    rep = verify_manifest_binding(manifest, data, "formal_sha256")
    assert not rep.ok and "formal_sha256_mismatch" in rep.problems


def test_matching_hash_passes_and_warns_about_missing_fields(tmp_path):
    data = tmp_path / "formal.jsonl"
    data.write_text("hello", encoding="utf-8")
    prompt = tmp_path / "prompts.yaml"
    prompt.write_text("normal: hi", encoding="utf-8")
    manifest = {"data": {"formal_sha256": file_sha256(data)}}
    rep = verify_manifest_binding(manifest, data, "formal_sha256", prompt_cfg_path=prompt)
    assert rep.ok
    assert "manifest_has_no_prompt_cfg_sha256" in rep.warnings


def test_prompt_config_change_is_detected(tmp_path):
    data = tmp_path / "formal.jsonl"
    data.write_text("x", encoding="utf-8")
    prompt = tmp_path / "prompts.yaml"
    prompt.write_text("normal: hi", encoding="utf-8")
    manifest = {"data": {"formal_sha256": file_sha256(data)},
                "protocol": {"prompt_cfg_sha256": file_sha256(prompt)}}
    assert verify_manifest_binding(manifest, data, "formal_sha256",
                                   prompt_cfg_path=prompt).ok
    prompt.write_text("normal: different", encoding="utf-8")
    rep = verify_manifest_binding(manifest, data, "formal_sha256",
                                  prompt_cfg_path=prompt)
    assert not rep.ok and "prompt_cfg_sha256_mismatch" in rep.problems


# ------------------------------------------------------------ freeze guard ---

def test_freeze_refuses_to_overwrite_an_existing_manifest(tmp_path):
    m = tmp_path / "manifest.json"
    m.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        refuse_overwrite(m)
    refuse_overwrite(m, allow=True)   # explicit opt-in must still work


def test_freeze_writes_when_no_manifest_exists(tmp_path):
    m = tmp_path / "manifest.json"
    refuse_overwrite(m)
    m.write_text("{}", encoding="utf-8")
    assert m.exists()