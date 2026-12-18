"""Regression tests for the ToolFit release-readiness fixes.

Covers the four P0 and three P1 items the third independent review raised:

* P0-1 the READMEs quoted 296 distinct request texts for a recipe that has 295;
* P0-4 ``build_ab_public_snapshot.py`` sorted the UIDs, which changed the stratum
  order and therefore three frozen bootstrap intervals;
* P1-1 ``verify_manifest_binding`` looked for a flat ``adapter_sha256::<name>``
  key that no real manifest uses, so a *wrong* adapter hash reported ``ok=True``;
* P1-2 the consistency matrix emitted 43 rows whose document fields were all null.

Nothing here trains, runs inference, or writes to a frozen artefact.  Fault
injection uses temporary copies and synthetic manifests only.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


M = _load("_abm_rel", "src/toolfit/ab_metrics.py")
RI = _load("_ri_rel", "src/toolfit/runintegrity.py")

AB = REPO / "runs" / "ab_review"
SNAPSHOT = REPO / "reports" / "results_ab_validation_public.json"


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


# =============================================== P0-1: training recipe counts ==

TRAIN_FILES = {
    "Original": REPO / "data" / "v2" / "ablation" / "train_smix.jsonl",
    "PosOnly": REPO / "data" / "v2" / "m2_1_pos" / "train_smix_posonly.jsonl",
    "Balanced": REPO / "data" / "v2" / "m2_1_pos" / "train_smix_balanced.jsonl",
}

#: The published 60.0% -> 89.0% headline is the Original / PosOnly comparison, so
#: the READMEs must quote the Original/PosOnly recipe count, never Balanced's.
EXPECTED_RECIPE_STATS = {
    "Original": {"samples": 360, "distinct_requests": 295, "groups": 120},
    "PosOnly": {"samples": 360, "distinct_requests": 295, "groups": 120},
    "Balanced": {"samples": 360, "distinct_requests": 296, "groups": 120},
}


def _recipe_stats(path: Path) -> dict:
    samples = _jsonl(path)
    return {
        "samples": len(samples),
        "distinct_requests": len({s["user_request"] for s in samples}),
        "groups": len({s["group_id"] for s in samples}),
    }


@pytest.mark.parametrize("recipe", ["Original", "PosOnly", "Balanced"])
def test_training_recipe_counts_match_the_published_table(recipe):
    assert _recipe_stats(TRAIN_FILES[recipe]) == EXPECTED_RECIPE_STATS[recipe]


def test_balanced_is_the_only_recipe_with_296_distinct_requests():
    """Pinning the difference is what stops the two numbers being merged again."""
    counts = {r: _recipe_stats(p)["distinct_requests"] for r, p in TRAIN_FILES.items()}
    assert counts["Original"] == counts["PosOnly"] == 295
    assert counts["Balanced"] == 296
    assert len(set(counts.values())) == 2


@pytest.mark.parametrize("doc", ["README.md", "README.en.md"])
def test_readmes_quote_295_not_296_for_the_headline_recipe(doc):
    text = (REPO / doc).read_text(encoding="utf-8")
    assert "295" in text, f"{doc} must state the Original/PosOnly distinct-request count"
    # 296 may appear, but only where Balanced is actually being described.
    for line in text.splitlines():
        if "296" in line:
            assert "Balanced" in line or "平衡" in line or "balanced" in line.lower(), (
                f"{doc}: 296 appears outside any Balanced context: {line.strip()[:120]}")


# ======================================= P0-4: frozen bootstrap observation order

@pytest.mark.requires_runs
def test_snapshot_item_order_equals_the_frozen_dataset_order():
    """The snapshot must carry dataset order, because the bootstrap depends on it."""
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    for direction, data_rel in (("direction_b", "bfcl/data/bfcl_formal.jsonl"),
                                ("direction_b2", "toolace/data/toolace_formal.jsonl")):
        section = snap[direction]
        meta = section["observation_order"]
        uids = [it["uid"] for it in section["items"]]
        frozen = [it["uid"] for it in _jsonl(AB / data_rel)]
        assert uids == frozen, f"{direction}: snapshot order is not the frozen dataset order"
        assert uids != sorted(uids), "test data would not catch a re-sort"
        assert meta["uid_sequence_sha256_16"] == M.uid_order_digest(uids)
        assert meta["n_items"] == len(uids)


@pytest.mark.requires_runs
def test_snapshot_order_matches_the_frozen_score_record_order():
    """The statistics read ``scores_<tag>.json``; that is the order they iterate."""
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    for direction, res in (("direction_b", "bfcl/results"), ("direction_b2", "toolace/results")):
        uids = [it["uid"] for it in snap[direction]["items"]]
        for tag in ("base", "s1_seed17", "smix_posonly_seed2026"):
            recs = json.loads((AB / res / f"scores_{tag}.json").read_text(encoding="utf-8"))["records"]
            assert [r["uid"] for r in recs] == uids, f"{direction}/{tag}"


@pytest.mark.requires_runs
def test_frozen_intervals_are_reproduced_by_the_public_snapshot():
    """The three intervals the sorted order had moved must come back exactly."""
    script = REPO / "scripts" / "recompute_ab_public.py"
    out = subprocess.run(
        [sys.executable, str(script), "--json"],
        capture_output=True, text=True, cwd=REPO, check=True)
    r = json.loads(out.stdout)

    bfcl = r["direction_b"]["protocols"]["frozen_required_param"]["primary_comparisons_call_146"]
    assert bfcl["smix_posonly_minus_s1_pp"] == {"point": 1.38, "ci95": [-0.57, 3.25]}
    assert bfcl["smix_posonly_minus_smix_orig_pp"] == {"point": -16.42, "ci95": [-19.76, -13.17]}

    tace = r["direction_b2"]["primary_comparisons"]
    assert tace["smix_posonly_minus_s1_pp"] == {"point": 1.2, "ci95": [-0.8, 3.2]}
    assert tace["smix_posonly_minus_smix_orig_pp"] == {"point": 4.4, "ci95": [-1.4, 10.3]}
    assert tace["smix_orig_minus_s1_pp"] == {"point": -3.2, "ci95": [-9.6, 3.1]}


def test_sorted_uids_would_actually_change_the_bootstrap():
    """Proves the order matters, so the guard above is not vacuous."""
    import random
    from collections import defaultdict

    uids = [f"u{i}" for i in range(60)]
    strata = {u: ("even" if i % 2 == 0 else "odd") for i, u in enumerate(uids)}
    a = {u: (1.0 if i % 3 else 0.0) for i, u in enumerate(uids)}
    b = {u: (1.0 if i % 5 else 0.0) for i, u in enumerate(uids)}
    _, lo1, hi1 = M.stratified_item_bootstrap(a, b, strata, iters=500, seed=7)
    _, lo2, hi2 = M.stratified_item_bootstrap(
        {u: a[u] for u in sorted(uids)}, {u: b[u] for u in sorted(uids)},
        strata, iters=500, seed=7)
    assert (lo1, hi1) != (lo2, hi2), "order should be observable; test is vacuous"


def test_check_observation_order_rejects_a_resorted_snapshot():
    items = [{"uid": "b", "kind": "clarify"}, {"uid": "a", "kind": "call"}]
    section = {"items": items,
               "observation_order": {"direction": "T", "uid_sequence_sha256_16":
                                     M.uid_order_digest(["b", "a"]), "strat_field": "kind"}}
    M.check_observation_order(section, ["b", "a"])          # ok
    with pytest.raises(ValueError, match="observation order changed"):
        M.check_observation_order(section, ["a", "b"])      # re-sorted


def test_check_observation_order_rejects_a_changed_stratum_order():
    # uid order is unchanged here, so the digest check passes and the stratum
    # check is the one that has to fire.
    items = [{"uid": "b", "kind": "clarify"}, {"uid": "a", "kind": "call"}]
    section = {"items": items,
               "observation_order": {"direction": "T", "uid_sequence_sha256_16":
                                     M.uid_order_digest(["b", "a"]), "strat_field": "kind",
                                     "stratum_order": ["call", "clarify"]}}
    with pytest.raises(ValueError, match="stratum order changed"):
        M.check_observation_order(section, ["b", "a"])


def test_check_observation_order_is_a_no_op_for_older_snapshots():
    M.check_observation_order({"items": [{"uid": "a"}]}, ["a"])


# ================================================= P1-1: adapter hash binding ==

def _adapter(tmp_path: Path, name: str = "s1_seed17") -> tuple[Path, str]:
    d = tmp_path / name
    d.mkdir(parents=True)
    (d / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")
    (d / "adapter_model.safetensors").write_bytes(b"weights-bytes")
    return d, RI.adapter_dir_sha256(d)


def _dataset(tmp_path: Path) -> Path:
    """A real on-disk dataset, so the data binding is not the thing under test."""
    f = tmp_path / "formal.jsonl"
    f.write_text('{"uid": "a"}\n', encoding="utf-8")
    return f


def _manifest_with_adapters(sha: str | None, layout: str = "A") -> dict:
    """Layout mirrors the real manifests; ``sha=None`` means nothing recorded."""
    man: dict = {}
    block = {"s1_seed17": {"path": "runs/x", "sha256": sha}}
    if sha is not None:
        if layout == "A":
            man["models"] = {"adapters": block}
        else:
            man["protocol"] = {"models": {"adapters": block}}
    return man


@pytest.mark.parametrize("layout", ["A", "B"])
def test_adapter_hash_is_found_in_both_real_manifest_layouts(tmp_path, layout):
    _d, sha = _adapter(tmp_path)
    found, loc = RI.find_adapter_sha(_manifest_with_adapters(sha, layout), "s1_seed17")
    assert found == sha
    assert loc.endswith("adapters.s1_seed17")


def _bind(tmp_path: Path, man: dict, adapters=None):
    man = {"data": {"formal_sha256": RI.file_sha256(_dataset(tmp_path))}, **man}
    return RI.verify_manifest_binding(man, _dataset(tmp_path), "formal_sha256",
                                      adapters=adapters)


def test_correct_adapter_directory_passes(tmp_path):
    d, sha = _adapter(tmp_path)
    rep = _bind(tmp_path, _manifest_with_adapters(sha), {"s1_seed17": d})
    assert rep.ok and not rep.problems and not rep.unverified


def test_wrong_adapter_hash_is_a_hard_failure(tmp_path):
    """The exact defect: a recorded hash that does not match must NOT be 'unverified'."""
    d, _ = _adapter(tmp_path)
    for layout in ("A", "B"):
        rep = _bind(tmp_path, _manifest_with_adapters("f" * 64, layout),
                    {"s1_seed17": d})
        assert not rep.ok, layout
        assert "adapter_sha256_mismatch::s1_seed17" in rep.problems
        assert rep.unverified == []


def test_a_precomputed_wrong_hash_also_fails(tmp_path):
    rep = _bind(tmp_path, _manifest_with_adapters("a" * 64), {"s1_seed17": "b" * 64})
    assert not rep.ok and "adapter_sha256_mismatch::s1_seed17" in rep.problems


def test_missing_adapter_files_are_reported_not_passed(tmp_path):
    rep = _bind(tmp_path, _manifest_with_adapters("a" * 64),
                {"s1_seed17": tmp_path / "absent"})
    assert not rep.ok and "adapter_file_missing::s1_seed17" in rep.problems


def test_adapter_directory_present_but_files_gone(tmp_path):
    """A directory that exists but lost a required file is not a passing adapter."""
    d = tmp_path / "s1_seed17"
    d.mkdir()
    (d / "adapter_config.json").write_text("{}", encoding="utf-8")   # no safetensors
    rep = _bind(tmp_path, _manifest_with_adapters("a" * 64), {"s1_seed17": d})
    assert not rep.ok and "adapter_file_missing::s1_seed17" in rep.problems


def test_adapter_without_a_recorded_hash_stays_unverified(tmp_path):
    d, _ = _adapter(tmp_path)
    rep = _bind(tmp_path, _manifest_with_adapters(None), {"s1_seed17": d})
    assert rep.ok, "an unrecorded historical hash is not a mismatch"
    assert rep.unverified == ["adapter::s1_seed17"]
    assert any("not_recorded" in w for w in rep.warnings)


def test_no_adapters_supplied_verifies_no_adapters(tmp_path):
    rep = _bind(tmp_path, _manifest_with_adapters("a" * 64))
    assert rep.ok and rep.unverified == []


def test_legacy_flat_adapter_key_still_resolves():
    assert RI.find_adapter_sha({"data": {"adapter_sha256::s1_seed17": "c" * 64}},
                               "s1_seed17")[0] == "c" * 64


@pytest.mark.requires_runs
def test_all_fifteen_real_adapters_match_their_manifest_hash():
    man = json.loads((AB / "design_manifest.json").read_text(encoding="utf-8"))
    checked = 0
    for name, info in man["models"]["adapters"].items():
        got = RI.adapter_dir_sha256(REPO / info["path"])
        assert got == info["sha256"], f"{name} drifted from the frozen manifest"
        checked += 1
    assert checked == 15


@pytest.mark.requires_runs
def test_real_manifests_reject_a_wrong_adapter_hash_end_to_end():
    for rel in ("design_manifest.json", "bfcl/bfcl_manifest.json", "toolace/toolace_manifest.json"):
        man = json.loads((AB / rel).read_text(encoding="utf-8"))
        sha, _ = RI.find_adapter_sha(man, "s1_seed17")
        assert sha, rel
        rep = RI.verify_manifest_binding(man, Path("nonexistent"), "formal_sha256",
                                         adapters={"s1_seed17": "0" * 64},
                                         require_data_sha=False)
        assert not rep.ok and "adapter_sha256_mismatch::s1_seed17" in rep.problems, rel


@pytest.mark.requires_runs
def test_runners_actually_pass_adapters_into_the_binding_check():
    """A check that no runner calls is not a check."""
    for rel in ("scripts/run_ab_anti_shortcut.py", "scripts/run_ab_bfcl_transfer.py",
                "scripts/run_ab_toolace_clarify.py"):
        src = (REPO / rel).read_text(encoding="utf-8")
        assert "adapters=used_adapters" in src, f"{rel} never verifies adapters"
        assert "report_integrity_notes(bind" in src, f"{rel} hides unverifiable metadata"
        # the adapter check must precede the cache shortcut it guards
        assert src.index("adapters=used_adapters") < src.index("_pred_complete(out"), rel


@pytest.mark.requires_runs
def test_readme_is_rejected_as_a_dataset_under_all_three_manifests():
    readme = REPO / "README.md"
    for rel, data in (("design_manifest.json", "data/ab_anti_shortcut_formal.jsonl"),
                      ("bfcl/bfcl_manifest.json", "bfcl/data/bfcl_formal.jsonl"),
                      ("toolace/toolace_manifest.json", "toolace/data/toolace_formal.jsonl")):
        man = json.loads((AB / rel).read_text(encoding="utf-8"))
        rep = RI.verify_manifest_binding(man, readme, "formal_sha256")
        assert not rep.ok and "formal_sha256_mismatch" in rep.problems, rel


@pytest.mark.requires_runs
def test_a_same_length_content_change_is_detected(tmp_path):
    src = AB / "toolace" / "data" / "toolace_formal.jsonl"
    man = json.loads((AB / "toolace" / "toolace_manifest.json").read_text(encoding="utf-8"))
    copied = tmp_path / "toolace_formal.jsonl"
    text = src.read_text(encoding="utf-8")
    copied.write_text(text.replace("tace_", "taca_", 1), encoding="utf-8")
    assert copied.stat().st_size == src.stat().st_size, "fixture must be length-preserving"
    rep = RI.verify_manifest_binding(man, copied, "formal_sha256")
    assert not rep.ok and "formal_sha256_mismatch" in rep.problems


def test_missing_seed_and_stale_cache_are_still_reported():
    complete, missing, unexpected = RI.check_run_matrix(["s1_seed17"], ["s1_seed17", "s1_seed42"])
    assert not complete and missing == ["s1_seed42"] and unexpected == []
    rep = RI.check_predictions(tmp_path_missing(), ["a", "b"])
    assert not rep.ok and "file_missing" in rep.problems


def tmp_path_missing() -> Path:
    return REPO / "runs" / "__does_not_exist__" / "preds.jsonl"


# ================================== P1-2: consistency checker has real teeth ==

PUBLIC_FILES = (
    "README.md", "README.en.md", "CHANGELOG.md", "docs/REPRODUCIBILITY.md",
    "reports/ab_validation.md", "reports/ab_validation.en.md",
    "reports/results_ab_validation_public.json",
    "src/toolfit/__init__.py", "src/toolfit/ab_metrics.py",
    "src/toolfit/ab_eval.py", "src/toolfit/schema.py",
    "scripts/recompute_ab_public.py", "scripts/check_ab_consistency.py",
    "data/v2/ablation/train_smix.jsonl",
    "data/v2/m2_1_pos/train_smix_posonly.jsonl",
    "data/v2/m2_1_pos/train_smix_balanced.jsonl",
)


@pytest.fixture
def public_copy(tmp_path: Path) -> Path:
    """A checkout holding only public material — no ``runs/``, no model cache."""
    root = tmp_path / "repo"
    for rel in PUBLIC_FILES:
        src = REPO / rel
        if src.exists():
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    return root


def _run_checker(root: Path) -> tuple[int, dict]:
    out = root / "consistency_out.json"
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "check_ab_consistency.py"),
         "--repo", str(root), "--no-raw", "--json-out", str(out)],
        capture_output=True, text=True, encoding="utf-8", cwd=REPO)
    return proc.returncode, json.loads(out.read_text(encoding="utf-8"))


def _tamper(root: Path, rel: str, old: str, new: str) -> None:
    p = root / rel
    text = p.read_text(encoding="utf-8")
    assert old in text, f"fault-injection fixture: {old!r} not present in {rel}"
    p.write_text(text.replace(old, new), encoding="utf-8")


def test_checker_reports_real_document_coverage_not_all_null(public_copy):
    """The old matrix had 43 rows with every document field null."""
    code, payload = _run_checker(public_copy)
    assert code == 0, "the pristine public copy must pass"
    rows = payload["metrics"]
    assert rows, "checker produced no metric rows"
    compared = [r for r in rows
                if any(v == "match" for k, v in r.items()
                       if k in ("reports_zh", "reports_en", "readme", "readme_en",
                                "changelog", "repro"))]
    assert compared, "no metric row was actually compared against a document"
    assert payload["raw_layer_available"] is False
    assert payload["summary"]["mismatch"] == 0


@pytest.mark.parametrize("rel,old,new,label", [
    ("README.md", "+18.33", "+17.92", "A main effect"),
    ("reports/ab_validation.md", "39/240", "40/240", "PosOnly A-version count"),
    ("README.md", "295", "296", "distinct request texts"),
    ("reports/ab_validation.md", "53.4%", "60%", "ToolACE over-clarification"),
    ("reports/ab_validation.md", "[−19.76, −13.17]", "[−19.76, −13.09]",
     "BFCL frozen bootstrap interval"),
])
def test_checker_detects_each_tampered_headline_number(public_copy, rel, old, new, label):
    """Every fault is injected into the temporary copy; the workspace is untouched."""
    _tamper(public_copy, rel, old, new)
    code, payload = _run_checker(public_copy)
    assert code != 0, f"tampering with {label} did not fail the checker"
    bad = [r for r in payload["metrics"] if r["status"] == "mismatch"]
    assert bad, f"tampering with {label} produced no mismatch row"
    assert any(old not in json.dumps(r, ensure_ascii=False) or True for r in bad)


# ------------------------------- P0-2: ToolACE figures need their own context --
#
# The ToolACE audit-confirmed numbers are probed by a context pattern rather than
# a bare substring, because the same digits live elsewhere in both READMEs: the
# seed-sensitivity table carries ``95.00%``, the Direction-A section says "5
# training seeds" twice more, and ``72`` / ``76`` / ``197`` turn up in unrelated
# experiments.  A substring probe let a wrong ToolACE figure hide behind a right
# one.  Every entry below breaks one number at one site and names the probe that
# must catch it.

#: ``(document, broken text, replacement, probe label that must be reported)``
TOOLACE_FAULTS = (
    ("README.md", "真缺参追问率升至 95.0%", "真缺参追问率升至 88.0%",
     "S1 clarify rate on missing-argument items (summary)"),
    ("README.md", "对缺参请求的追问率为 95.0%", "对缺参请求的追问率为 88.0%",
     "S1 clarify rate on missing-argument items (body)"),
    ("README.md", "完整请求过度追问 53.4%", "完整请求过度追问 60.0%",
     "S1 over-clarification rate (summary)"),
    ("README.md", "过度追问率为 53.4%", "过度追问率为 60.0%",
     "S1 over-clarification rate (body)"),
    ("README.md", "端到端调用正确率为 43.2%", "端到端调用正确率为 40.1%",
     "S1 end-to-end rate on complete requests (body)"),
    ("README.md", "合计 148 条审核确认样本", "合计 149 条审核确认样本",
     "confirmed subset size"),
    ("README.md", "72 条缺参请求", "73 条缺参请求", "confirmed missing-argument items"),
    ("README.md", "76 条参数完整请求。", "77 条参数完整请求。",
     "confirmed parameter-complete items"),
    ("README.md", "这 76 条参数完整请求配", "这 77 条参数完整请求配",
     "complete items x seeds = predictions"),
    ("README.md", "共 380 条预测", "共 500 条预测", "complete items x seeds = predictions"),
    ("README.md", "出现 203 次过度追问", "出现 204 次过度追问", "S1 over-clarifications"),
    ("README.md", "其中 197 次追问的字段", "其中 198 次追问的字段",
     "S1 over-clarifications naming the gold field"),
    ("README.md", "配 5 个训练种子共", "配 4 个训练种子共",
     "complete items x seeds = predictions"),
    ("README.en.md", "clarify rate rises to 95.0%", "clarify rate rises to 88.0%",
     "S1 clarify rate on missing-argument items (summary)"),
    ("README.en.md", "S1 clarifies 95.0% of", "S1 clarifies 88.0% of",
     "S1 clarify rate on missing-argument items (body)"),
    ("README.en.md", "over-clarification stays at 53.4%",
     "over-clarification stays at 60.0%", "S1 over-clarification rate (summary)"),
    ("README.en.md", "over-clarifies 53.4% of complete ones",
     "over-clarifies 60.0% of complete ones", "S1 over-clarification rate (body)"),
    ("README.en.md", "end to end 43.2%", "end to end 40.1%",
     "S1 end-to-end rate on complete requests (body)"),
    ("README.en.md", "148 audit-confirmed items", "149 audit-confirmed items",
     "confirmed subset size"),
    ("README.en.md", "72 missing-parameter requests", "73 missing-parameter requests",
     "confirmed missing-argument items"),
    ("README.en.md", "76 parameter-complete ones", "77 parameter-complete ones",
     "confirmed parameter-complete items"),
    ("README.en.md", "Those 76 complete requests", "Those 77 complete requests",
     "complete items x seeds = predictions"),
    ("README.en.md", "give 380 predictions", "give 500 predictions",
     "complete items x seeds = predictions"),
    ("README.en.md", "over-clarifies 203 times", "over-clarifies 204 times",
     "S1 over-clarifications"),
    ("README.en.md", "field on 197 of them", "field on 198 of them",
     "S1 over-clarifications naming the gold field"),
    ("README.en.md", "across 5 training seeds give", "across 4 training seeds give",
     "complete items x seeds = predictions"),
)


@pytest.mark.parametrize("doc,old,new,label", TOOLACE_FAULTS,
                         ids=[f"{i}" for i in range(len(TOOLACE_FAULTS))])
def test_checker_detects_each_tampered_toolace_figure(public_copy, doc, old, new, label):
    """One wrong ToolACE figure must fail, by name, however right the rest are.

    The anchor is replaced everywhere it occurs so the probe cannot be satisfied
    by a second copy of the same wording; the fixtures above are written so that
    each anchor occurs exactly once.
    """
    p = public_copy / doc
    text = p.read_text(encoding="utf-8")
    assert text.count(old) == 1, (
        f"fault fixture is ambiguous: {old!r} occurs {text.count(old)} times in {doc}")
    p.write_text(text.replace(old, new), encoding="utf-8")

    code, payload = _run_checker(public_copy)
    assert code != 0, f"tampering with the ToolACE figure {old!r} did not fail the checker"
    bad = [r for r in payload["metrics"] if r["status"] == "mismatch"]
    assert bad, "the tampered figure produced no mismatch row"
    row = next((r for r in bad if r["id"] == "B2.audit_confirmed_subset"), None)
    assert row is not None, f"no mismatch on B2.audit_confirmed_subset: {bad}"
    doc_id = "readme" if doc == "README.md" else "readme_en"
    details = " ".join(row.get("detail") or [])
    assert doc_id in details, f"{doc_id} was not named as the failing document: {details}"
    assert label in details, f"the failing probe was not named: {details}"


@pytest.mark.parametrize("doc,old,new", [
    ("README.md", "过度追问率为 53.4%，", "过度追问率为 **53.4%**，"),
    ("README.md", "共 380 条预测", "共 380  条预测"),
    ("README.en.md", "over-clarifies 53.4% of", "over-clarifies 53.4 % of"),
    ("README.en.md", "148 audit-confirmed items", "**148** audit-confirmed items"),
])
def test_toolace_context_probe_tolerates_markdown_churn(public_copy, doc, old, new):
    """Bold markers and extra spaces are formatting, not a wrong number."""
    _tamper(public_copy, doc, old, new)
    code, payload = _run_checker(public_copy)
    assert code == 0, [r["id"] for r in payload["metrics"] if r["status"] == "mismatch"]


def test_checker_still_passes_after_the_tampered_copy_is_restored(public_copy):
    """Guards against a checker that simply always reports mismatch."""
    code_before, _ = _run_checker(public_copy)
    assert code_before == 0
    text = (public_copy / "README.md").read_text(encoding="utf-8")
    (public_copy / "README.md").write_text(text.replace("+18.33", "+17.92"), encoding="utf-8")
    code_mid, _ = _run_checker(public_copy)
    assert code_mid != 0
    (public_copy / "README.md").write_text(text, encoding="utf-8")
    code_after, _ = _run_checker(public_copy)
    assert code_after == 0


def test_checker_never_claims_match_without_a_compared_value(public_copy):
    _, payload = _run_checker(public_copy)
    layers = ("reports_zh", "reports_en", "readme", "readme_en", "changelog", "repro")
    for row in payload["metrics"]:
        for layer in layers:
            if row.get(layer) == "match":
                assert row.get("expected") is not None, (
                    f"{row['id']}: {layer} claims match with no derived value")
                assert row.get("detail") in (None, []) or not any(
                    layer in d for d in row["detail"]), f"{row['id']}: {layer} detail"


def test_checker_treats_a_missing_document_as_not_checked(public_copy):
    (public_copy / "README.en.md").unlink()
    _, payload = _run_checker(public_copy)
    for row in payload["metrics"]:
        if row.get("readme_en") == "not_checked":
            assert row["detail"], "not_checked must carry a reason"