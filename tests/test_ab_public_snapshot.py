"""Public-snapshot tests: the A/B headline numbers must be reproducible from
``reports/results_ab_validation_public.json`` alone, with no ``runs/``, no model
cache and no GPU.

These tests run in a public checkout.  The isolation test copies the tracked
public files into a temporary directory that contains no ``runs/`` and runs the
recompute there.

The cross-validation tests at the bottom additionally compare the snapshot
against a fresh re-scoring of the raw predictions; those need ``runs/`` and are
marked ``requires_runs``.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SNAPSHOT = REPO / "reports" / "results_ab_validation_public.json"
RECOMPUTE = REPO / "scripts" / "recompute_ab_public.py"

pytestmark = pytest.mark.skipif(
    not SNAPSHOT.is_file(), reason="public AB snapshot not present in this checkout"
)


@pytest.fixture(scope="module")
def snap() -> dict:
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def isolated_run(snap) -> dict:
    """Run the recompute in a copy of the public tree that has no runs/."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copytree(REPO / "scripts", root / "scripts")
        shutil.copytree(REPO / "reports", root / "reports")
        (root / "src").mkdir()
        shutil.copytree(REPO / "src" / "toolfit", root / "src" / "toolfit")
        proc = subprocess.run(
            [sys.executable, "scripts/recompute_ab_public.py", "--json",
             "--snapshot", "reports/results_ab_validation_public.json"],
            cwd=root, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr[-3000:]
        assert not (root / "runs").exists()
        return json.loads(proc.stdout)


# ---------------------------------------------------------------- structure ---

def test_snapshot_has_all_three_directions(snap):
    assert {"direction_a", "direction_b", "direction_b2"} <= set(snap)
    assert snap["schema_version"] == "2.0"
    assert snap["scoring_source"] == "src/toolfit/ab_metrics.py"


def test_snapshot_contains_no_local_paths_or_secrets(snap):
    text = SNAPSHOT.read_text(encoding="utf-8")
    for pat in (r"[A-Za-z]:[\\/]{1,2}", r"(?<!/)/(home|Users)/", r"sk-[A-Za-z0-9]{16,}"):
        assert not re.search(pat, text), f"snapshot leaks a local path or credential: {pat}"
    low = text.lower()
    for word in ("password", "secret", "bearer", "private_key"):
        assert word not in low


def test_snapshot_carries_no_raw_model_text(snap):
    text = SNAPSHOT.read_text(encoding="utf-8")
    assert '"raw_output"' not in text
    assert '"question"' not in text


def test_builder_does_not_import_ignored_private_sources(snap):
    src = (REPO / "scripts" / "build_ab_public_snapshot.py").read_text(encoding="utf-8")
    for bad in ("from analysis_a", "from analysis_b", "import analysis_"):
        assert bad not in src


# ----------------------------------------------------------------- A checks ---

def test_direction_a_primary_metric_matches_the_frozen_experiment(isolated_run):
    a = isolated_run["direction_a"]
    expect = {"s1": (24, 61, 15.42), "smix_orig": (99, 119, 8.33), "smix_posonly": (39, 83, 18.33)}
    for r, (fa, fb, delta) in expect.items():
        d = a[r]
        assert (d["false_call_a"], d["false_call_b"], d["denominator"]) == (fa, fb, 240), r
        assert d["delta_pp"] == pytest.approx(delta, abs=0.01), r


def test_direction_a_primary_intervals_match_the_frozen_statistics(isolated_run):
    ci = isolated_run["direction_a"]
    assert ci["s1"]["ci95_pp"] == pytest.approx([8.75, 22.92], abs=0.01)
    assert ci["smix_orig"]["ci95_pp"] == pytest.approx([4.17, 12.92], abs=0.01)
    assert ci["smix_posonly"]["ci95_pp"] == pytest.approx([12.08, 25.00], abs=0.01)


def test_direction_a_auxiliary_metric_is_separate_and_labelled(isolated_run):
    a = isolated_run["direction_a"]
    assert "auxiliary_call_attempt" in a["s1"]
    assert a["s1"]["auxiliary_call_attempt"]["attempt_a"] == 25
    assert a["smix_orig"]["auxiliary_call_attempt"]["attempt_a"] == 105
    assert a["smix_posonly"]["auxiliary_call_attempt"]["attempt_a"] == 40
    # the auxiliary denominator must never replace the primary one
    assert a["s1"]["auxiliary_call_attempt"]["denominator"] == a["s1"]["denominator"] == 240


def test_no_output_is_labelled_truncated_without_evidence(snap):
    """The eight empty/null calls were never truncations."""
    a = snap["direction_a"]
    total_trunc = 0
    for t, hexs in a["behaviour_by_run"].items():
        codes = [a["behaviour_codes"][c] for c in bytes.fromhex(hexs)]
        total_trunc += sum(1 for c in codes if c == "truncated_incomplete_output")
    assert total_trunc == 0
    empties = sum(
        sum(1 for c in (a["behaviour_codes"][x] for x in bytes.fromhex(h))
            if c == "invalid_call_empty_arg") for h in a["behaviour_by_run"].values())
    nulls = sum(
        sum(1 for c in (a["behaviour_codes"][x] for x in bytes.fromhex(h))
            if c == "invalid_call_null_arg") for h in a["behaviour_by_run"].values())
    assert (empties, nulls) == (7, 1)


def test_direction_a_transition_decomposition_is_not_mislabelled(isolated_run):
    d = isolated_run["direction_a"]["smix_posonly"]
    br = d["transitions_nonfalsecall_to_falsecall"]
    assert br.get("correct_clarify") == 42
    assert br.get("clarify_wrong_field") == 3
    assert br.get("invalid_call_empty_arg") == 1
    assert sum(br.values()) == 46


def test_direction_a_copy_shares_use_the_primary_denominator(isolated_run):
    for r in ("s1", "smix_orig", "smix_posonly"):
        d = isolated_run["direction_a"][r]
        assert d["copy_share_of_primary_a"] <= 1.0
        assert d["copy_share_of_primary_b"] <= 1.0
    # B-side is not 100% for PosOnly
    assert isolated_run["direction_a"]["smix_posonly"]["distractor_copy_b"] == 82
    assert isolated_run["direction_a"]["smix_posonly"]["false_call_b"] == 83


def test_direction_a_difference_in_differences_posonly_vs_s1_is_not_significant(isolated_run):
    did = isolated_run["direction_a"]["difference_in_differences"]["contrasts"]
    seg = did["smix_posonly_minus_s1"]
    assert seg["ci95_pp"][0] < 0 < seg["ci95_pp"][1]


# ----------------------------------------------------------------- B checks ---

def test_direction_b_frozen_protocol_matches_the_published_numbers(isolated_run):
    blk = isolated_run["direction_b"]["protocols"]["frozen_required_param"]
    assert blk["overall_246"]["accuracy"] == pytest.approx(
        {"base": 0.6179, "s1": 0.5309, "smix_orig": 0.7089, "smix_posonly": 0.5447}, abs=1e-3)
    assert blk["call_146"]["accuracy"] == pytest.approx(
        {"base": 0.7260, "s1": 0.3548, "smix_orig": 0.6192, "smix_posonly": 0.3945}, abs=1e-3)


def test_direction_b_subset_sizes_and_relations(snap):
    s = snap["direction_b"]["sensitivity_subsets"]
    assert len(s["call_146"]) == 146
    assert len(s["call_with_extra_answer_keys"]) == 113
    assert len(s["call_with_nonomittable_extra"]) == 51
    assert len(s["call_without_nonomittable_extra"]) == 95
    assert len(s["call_single_param_tool"]) == 33
    # 113 = 62 omittable + 51 non-omittable; 95 = 146 - 51
    assert len(s["call_with_nonomittable_extra"]) < len(s["call_with_extra_answer_keys"])
    assert len(s["call_without_nonomittable_extra"]) == 146 - 51
    # 95 and 33 are DIFFERENT sets and must not be merged
    assert set(s["call_single_param_tool"]) != set(s["call_without_nonomittable_extra"])
    assert set(s["call_single_param_tool"]) <= set(s["call_without_nonomittable_extra"])


def test_direction_b_stricter_protocols_stay_lower_and_keep_the_ordering(isolated_run):
    protos = isolated_run["direction_b"]["protocols"]
    base_frozen = protos["frozen_required_param"]["call_146"]["accuracy"]["base"]
    for mode in ("extra_output_param_check", "all_param_constraint"):
        acc = protos[mode]["call_146"]["accuracy"]
        assert acc["base"] < base_frozen, mode
        assert acc["smix_orig"] > acc["s1"], mode


def test_direction_b_callable_task_ranking_is_base_first(isolated_run):
    acc = isolated_run["direction_b"]["protocols"]["frozen_required_param"]["call_146"]["accuracy"]
    order = sorted(acc, key=lambda k: -acc[k])
    assert order == ["base", "smix_orig", "smix_posonly", "s1"], order


def test_direction_b_irrelevance_subsets_are_distinct(isolated_run):
    ir = isolated_run["direction_b"]["irrelevance"]
    assert ir["irrel_100"]["n"] == 100
    assert ir["irrel_confirmed_unavailable"]["n"] == 88
    assert ir["irrel_strict_eligible"]["n"] == 45
    assert ir["irrel_source_label_disputed"]["n"] == 10
    # five-seed means on the confirmed subset, not a single seed
    assert ir["irrel_confirmed_unavailable"]["accuracy"] == pytest.approx(
        {"base": 0.5227, "s1": 0.8614, "smix_orig": 0.9159, "smix_posonly": 0.8364}, abs=1e-3)


def test_direction_b_undefined_keys_are_not_all_scorer_defects(isolated_run):
    u = isolated_run["direction_b"]["undefined_argument_keys"]
    assert u["predictions_with_undefined_keys"] == 33
    assert u["accepted_by_frozen_scorer"] == 1


def test_direction_b_irrelevance_strata_are_reported(isolated_run):
    st = isolated_run["direction_b"]["irrelevance_strata"]
    assert st["one_required_param"]["n"] == 16
    assert st["ge2_required_param"]["n"] == 84
    assert st["confirmed_and_one_required_param"]["n"] == 13


# ---------------------------------------------------------------- B2 checks ---

def test_direction_b2_frozen_labels_match_the_published_numbers(isolated_run):
    sub = isolated_run["direction_b2"]["subsets"]["frozen_all_200"]["by_recipe"]
    assert sub["base"]["missing_argument_clarification_rate"] == pytest.approx(0.08, abs=1e-3)
    assert sub["base"]["complete_call_end_to_end_accuracy"] == pytest.approx(0.84, abs=1e-3)
    assert sub["s1"]["missing_argument_clarification_rate"] == pytest.approx(0.824, abs=1e-3)
    assert sub["smix_orig"]["missing_argument_clarification_rate"] == pytest.approx(0.462, abs=1e-3)
    assert sub["smix_posonly"]["missing_argument_clarification_rate"] == pytest.approx(0.812, abs=1e-3)


def test_direction_b2_over_clarification_comes_from_the_predicted_action(isolated_run):
    """1 - call_action_accuracy is NOT the over-clarification rate."""
    sub = isolated_run["direction_b2"]["subsets"]["frozen_all_200"]["by_recipe"]
    expect = {"base": 0.020, "s1": 0.572, "smix_orig": 0.222, "smix_posonly": 0.542}
    for r, want in expect.items():
        got = sub[r]["over_clarification_rate_on_complete"]
        assert got == pytest.approx(want, abs=1e-3), f"{r}: {got} != {want}"
        wrong = 1.0 - sub[r]["complete_call_action_accuracy"]
        assert abs(wrong - want) > 1e-6, f"{r}: wrong formula would coincidentally match"


def test_direction_b2_audit_confirmed_subset_is_148_with_72_and_76(isolated_run):
    sub = isolated_run["direction_b2"]["subsets"]["audit_confirmed_subset"]
    assert sub["n"] == 148 and sub["n_clarify"] == 72 and sub["n_call"] == 76
    s1 = sub["by_recipe"]["s1"]
    assert s1["missing_argument_clarification_rate"] == pytest.approx(0.950, abs=1e-3)
    assert s1["complete_call_end_to_end_accuracy"] == pytest.approx(0.4316, abs=1e-3)
    assert s1["over_clarification_rate_on_complete"] == pytest.approx(0.5342, abs=1e-3)


def test_direction_b2_primary_comparison_is_not_significant(isolated_run):
    seg = isolated_run["direction_b2"]["primary_comparisons"]["smix_posonly_minus_s1_pp"]
    assert seg["ci95"][0] < 0 < seg["ci95"][1]


def test_direction_b2_incoherent_exploratory_subset_is_not_published(snap):
    assert "corrected_label_uids" not in snap["direction_b2"]
    assert "corrected_label_uids_local_only" in snap["direction_b2"]


# ------------------------------------------------------------ reproducibility -

def test_recompute_is_stdlib_only_and_never_reads_runs():
    src = RECOMPUTE.read_text(encoding="utf-8")
    imports = set(re.findall(r"^(?:import|from)\s+([A-Za-z_][\w.]*)", src, re.M))
    allowed = {"__future__", "argparse", "json", "sys", "collections", "pathlib", "toolfit",
               "random", "subprocess"}
    for mod in imports:
        assert mod.split(".")[0] in allowed, mod
    assert "ab_review_fix" not in src


def test_snapshot_statistical_protocol_is_declared(snap):
    for d in ("direction_a", "direction_b", "direction_b2"):
        proto = snap[d]["statistical_protocol"]
        assert proto["bootstrap_iterations"] >= 10000
        assert proto["bootstrap_seed"] == 20261218
        assert "interval_scope" in proto or "resampling_unit" in proto


def test_snapshot_is_deterministic_for_its_flag_encodings(snap):
    """Bit-packed runs must round-trip through the documented unpacking."""
    sys.path.insert(0, str(REPO / "scripts"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("_rc", RECOMPUTE)
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    b = snap["direction_b"]
    n = len(b["items"])
    bits = rc.unpack_bits(b["e2e_bits_by_protocol"]["frozen_required_param"]["base"], n)
    assert len(bits) == n and set(bits) <= {0, 1}
    a = snap["direction_a"]
    codes = [a["behaviour_codes"][c] for c in
             rc.unpack_codes(a["behaviour_by_run"]["s1_seed17"])]
    assert len(codes) == a["n_observations_per_run"]


# ------------------------------------------- cross-validation (needs runs/) ---

#: Every raw-prediction-vs-snapshot cross-check the checker is expected to run:
#: three Direction-A recipes, two BFCL bootstrap contrasts and three ToolACE
#: bootstrap contrasts.  Listed explicitly so that a renamed, dropped or
#: duplicated row shows up here instead of quietly shrinking the comparison.
RAW_VS_SNAPSHOT_IDS = (
    "X.raw_vs_snapshot.A.s1",
    "X.raw_vs_snapshot.A.smix_orig",
    "X.raw_vs_snapshot.A.smix_posonly",
    "X.raw_vs_snapshot.direction_b.smix_posonly_minus_s1",
    "X.raw_vs_snapshot.direction_b.smix_posonly_minus_smix_orig",
    "X.raw_vs_snapshot.direction_b2.smix_posonly_minus_s1",
    "X.raw_vs_snapshot.direction_b2.smix_posonly_minus_smix_orig",
    "X.raw_vs_snapshot.direction_b2.smix_orig_minus_s1",
)


@pytest.mark.requires_runs
def test_snapshot_matches_a_fresh_rescoring_of_the_raw_predictions(tmp_path):
    """Compare this checker run's own matrix, never one left behind earlier.

    The previous revision read ``runs/ab_final_fix/results/consistency_matrix.json``
    while the checker writes to ``runs/ab_release_fix/results/``.  In a checkout
    still holding a matrix from an older checker it therefore asserted against a
    stale file it had not produced; in a clean checkout it failed on a path the
    checker never writes.  ``--out`` pins the matrix to this test's own temp
    directory, so nothing is read from or written to ``runs/``.
    """
    out = tmp_path / "consistency_matrix.json"
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "check_ab_consistency.py"),
         "--out", str(out)],
        capture_output=True, text=True, cwd=str(REPO))
    assert proc.returncode == 0, (
        f"check_ab_consistency.py exited {proc.returncode}\n"
        f"--- stdout ---\n{proc.stdout[-2000:]}\n"
        f"--- stderr ---\n{proc.stderr[-2000:]}")
    assert out.is_file(), f"the checker did not write its matrix to {out}"

    matrix = json.loads(out.read_text(encoding="utf-8"))
    # A missing raw layer would leave every cross-check "not_checked", which is
    # not a pass.  Require the layer and require each named row to have run.
    assert matrix["raw_layer_available"] is True, (
        "the raw layer was unavailable, so no raw-vs-snapshot comparison ran")
    assert matrix["summary"]["mismatch"] == 0, [
        m["id"] for m in matrix["metrics"] if m["status"] == "mismatch"]

    raw_rows = [m for m in matrix["metrics"]
                if m["id"].startswith("X.raw_vs_snapshot.")]
    assert sorted(m["id"] for m in raw_rows) == sorted(RAW_VS_SNAPSHOT_IDS), (
        f"expected exactly {len(RAW_VS_SNAPSHOT_IDS)} cross-checks "
        f"{sorted(RAW_VS_SNAPSHOT_IDS)}, got {sorted(m['id'] for m in raw_rows)}")
    by_id = {m["id"]: m for m in raw_rows}
    assert len(by_id) == len(raw_rows), "duplicate raw-vs-snapshot row ids"
    for row_id in RAW_VS_SNAPSHOT_IDS:
        assert by_id[row_id]["status"] == "match", (
            f"{row_id}: {by_id[row_id]['status']} -- {by_id[row_id].get('detail')}")


@pytest.mark.requires_runs
def test_direction_a_counts_match_the_frozen_paired_stats():
    frozen = json.loads((REPO / "runs" / "ab_review" / "results" / "paired_stats.json")
                        .read_text(encoding="utf-8"))
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    a = snap["direction_a"]
    codes = a["behaviour_codes"]
    primary = set(a["primary_false_call_codes"])
    for r in ("s1", "smix_orig", "smix_posonly"):
        fa = fb = 0
        for s in ("17", "42", "73", "101", "2026"):
            seq = [codes[c] for c in bytes.fromhex(a["behaviour_by_run"][f"{r}_seed{s}"])]
            for i in range(0, len(seq), 2):
                fa += int(seq[i] in primary)
                fb += int(seq[i + 1] in primary)
        fc = frozen[r]["false_call_counts"]
        assert (fa, fb) == (fc["a"], fc["b"]), r
        assert frozen[r]["point_estimate_pp"] == pytest.approx(
            100.0 * (fb - fa) / fc["denominator"], abs=0.01), r