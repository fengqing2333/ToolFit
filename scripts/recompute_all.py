"""One-click master verification and compute audit across all ToolFit v1 & v2 stages."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from toolfit.schema import compute_file_sha256

REPO_ROOT = Path(__file__).resolve().parents[1]

FROZEN_MANIFEST_DIRS: tuple[tuple[str, str], ...] = (
    ("v1", "data/v1"),
    ("v2_stress", "data/v2/stress"),
    ("v2_ablation", "data/v2/ablation"),
    ("v2_m2_1_pos", "data/v2/m2_1_pos"),
    ("v2_p1", "data/v2/p1"),
    ("v2_p6", "data/v2/p6"),
)

STAGE_VERIFY_SCRIPTS: tuple[tuple[str, str], ...] = (
    ("v1_m4_m5", "scripts/analyze_v1_results.py"),
    ("v2_m1_stress", "scripts/run_v2_m1_stress.py"),
    ("v2_m2_ablation", "scripts/run_v2_m2_ablation.py"),
    ("v2_m2_1_position_study", "scripts/run_v2_m2_1_position_study.py"),
    ("v2_p0_baselines_rotation_stress", "scripts/run_v2_p0_baselines_rotation_stress.py"),
    ("v2_p1_bias_strength_curve", "scripts/run_v2_p1_bias_strength_curve.py"),
    ("v2_p2_action_weighted_loss", "scripts/run_v2_p2_action_weighted_loss.py"),
    ("v2_p3_fixed_step_scaling", "scripts/run_v2_p3_fixed_step_scaling.py"),
    ("v2_p4_scale_3b", "scripts/run_v2_p4_scale_3b.py"),
    ("v2_p5_mechanistic_interp", "scripts/run_v2_p5_mechanistic_interp.py"),
    ("v2_p6_multiseed_and_natgen", "scripts/run_v2_p6_multiseed_and_natgen.py"),
)


def verify_all_frozen_manifests(root: Path) -> dict[str, Any]:
    """Verify SHA256 hashes of every frozen dataset manifest across v1 and v2."""
    out: dict[str, Any] = {}
    total_files = 0
    for label, rel_dir in FROZEN_MANIFEST_DIRS:
        subdir = root / rel_dir
        mpath = subdir / "manifest.json"
        if not mpath.exists():
            raise FileNotFoundError(f"Missing frozen manifest: {mpath}")
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        checked = 0
        for fname, meta in manifest["files"].items():
            actual = compute_file_sha256(subdir / fname)
            if actual != meta["sha256"]:
                raise AssertionError(
                    f"Frozen hash mismatch ({label}/{fname}): {actual} != {meta['sha256']}"
                )
            checked += 1
            total_files += 1
        out[label] = {
            "manifest_sha256": compute_file_sha256(mpath),
            "files_verified": checked,
        }
    p0_path = root / "data" / "v2" / "p0" / "fewshot_exemplars.json"
    if not p0_path.exists():
        raise FileNotFoundError(f"Missing frozen P0 exemplars: {p0_path}")
    out["v2_p0"] = {
        "manifest_sha256": compute_file_sha256(p0_path),
        "files_verified": 1,
    }
    total_files += 1
    return {"manifests": out, "total_frozen_files_verified": total_files}


def collect_compute_telemetry(root: Path) -> dict[str, Any]:
    """Aggregate real GPU training telemetry from all runs/**/train_summary.json.

    CALIBER NOTE: the totals count every train_summary.json under runs/, which includes
    the 4 non-research verification runs under v1_m3_verify (30-step overfit check,
    2x 11-step benchmarks, 90-step pilot). The README "111 runs / 14.88 h" figure uses
    this inclusive caliber; the per-stage `by_stage` breakdown exposes v1_m3_verify
    separately if a research-only count is needed. Model scale classification treats
    only model ids containing "3B" as 3B and everything else as 1.5B.
    """
    runs_dir = root / "runs"
    by_stage: dict[str, dict[str, Any]] = {}
    stage_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for ts_path in sorted(runs_dir.rglob("train_summary.json")):
        rel = ts_path.relative_to(runs_dir).as_posix()
        stage = rel.split("/")[0]
        ts = json.loads(ts_path.read_text(encoding="utf-8"))
        stage_buckets[stage].append(
            {
                "rel": rel,
                "model_id": ts.get("model_id", "unknown"),
                "steps": int(ts.get("steps_completed", 0)),
                "time_sec": float(ts.get("total_time_sec", 0.0)),
                "peak_vram_mib": float(ts.get("peak_vram_mib", 0.0)),
                "supervised_tokens": int(ts.get("total_supervised_tokens", 0)),
            }
        )

    total_runs = 0
    total_sec = 0.0
    total_steps = 0
    max_vram_1_5b = 0.0
    max_vram_3b = 0.0
    runs_1_5b = 0
    runs_3b = 0

    for stage in sorted(stage_buckets.keys()):
        items = stage_buckets[stage]
        st_sec = sum(x["time_sec"] for x in items)
        st_steps = sum(x["steps"] for x in items)
        st_vram = max(x["peak_vram_mib"] for x in items)
        by_stage[stage] = {
            "num_train_runs": len(items),
            "total_optimizer_steps": st_steps,
            "total_train_time_sec": round(st_sec, 2),
            "total_train_time_hours": round(st_sec / 3600.0, 3),
            "peak_vram_mib": round(st_vram, 1),
        }
        total_runs += len(items)
        total_sec += st_sec
        total_steps += st_steps
        for x in items:
            if "3B" in str(x["model_id"]):
                runs_3b += 1
                max_vram_3b = max(max_vram_3b, x["peak_vram_mib"])
            else:
                runs_1_5b += 1
                max_vram_1_5b = max(max_vram_1_5b, x["peak_vram_mib"])

    return {
        "total_lora_train_runs": total_runs,
        "runs_1_5b": runs_1_5b,
        "runs_3b": runs_3b,
        "total_optimizer_steps": total_steps,
        "total_train_time_sec": round(total_sec, 2),
        "total_train_time_hours": round(total_sec / 3600.0, 3),
        "peak_vram_1_5b_mib": round(max_vram_1_5b, 1),
        "peak_vram_3b_mib": round(max_vram_3b, 1),
        "by_stage": by_stage,
    }


def run_all_stage_verifications(root: Path) -> dict[str, str]:
    """Invoke --verify on every v1 and v2 experiment script."""
    results: dict[str, str] = {}
    for stage_name, rel_script in STAGE_VERIFY_SCRIPTS:
        script_path = root / rel_script
        if not script_path.exists():
            raise FileNotFoundError(f"Missing stage script: {script_path}")
        proc = subprocess.run(
            [sys.executable, str(script_path), "--verify"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"Stage verification FAILED for {stage_name} ({rel_script}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        results[stage_name] = "PASS"
        print(f"[OK] {stage_name:34s} ({rel_script} --verify)")
    return results


def build_master_audit(root: Path) -> dict[str, Any]:
    """Run all manifest checks, stage verifications, and compute telemetry aggregation."""
    manifest_report = verify_all_frozen_manifests(root)
    stage_results = run_all_stage_verifications(root)
    compute = collect_compute_telemetry(root)
    return {
        "project": "ToolFit",
        "release": "v2.0.0",
        "all_stages_verified": all(v == "PASS" for v in stage_results.values()),
        "num_stages_verified": len(stage_results),
        "stage_verification": stage_results,
        "frozen_manifests": manifest_report,
        "compute_telemetry": compute,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="One-click verification of all ToolFit v1 & v2 results")
    parser.add_argument("--verify", action="store_true", help="Verify all stages and saved master audit")
    parser.add_argument("--write-audit", action="store_true", help="Write runs/v2_p7_master_audit.json")
    args = parser.parse_args()

    audit_path = REPO_ROOT / "runs" / "v2_p7_master_audit.json"
    audit = build_master_audit(REPO_ROOT)

    # Load the previously saved audit BEFORE writing, so --verify compares against a
    # genuinely independent artifact. (The old order wrote the fresh audit first when
    # none existed, then "compared" it against itself — a guaranteed pass on first run.)
    saved_audit: dict[str, Any] | None = None
    if audit_path.exists():
        saved_audit = json.loads(audit_path.read_text(encoding="utf-8"))

    if args.write_audit or not audit_path.exists():
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"[OK] Wrote {audit_path}")

    if args.verify:
        if saved_audit is None:
            print("[WARN] --verify: no previously saved master audit existed before this run; "
                  "nothing to compare against (first-run comparison would be vacuous).")
        elif saved_audit != audit:
            raise AssertionError("Master audit mismatch between saved runs/v2_p7_master_audit.json and fresh recompute")
        else:
            print("[OK] Master audit matches saved runs/v2_p7_master_audit.json")

    ct = audit["compute_telemetry"]
    print(
        f"[ALL PASS] Verified {audit['num_stages_verified']} stages and "
        f"{audit['frozen_manifests']['total_frozen_files_verified']} frozen files | "
        f"Total LoRA runs={ct['total_lora_train_runs']} (1.5B={ct['runs_1_5b']}, 3B={ct['runs_3b']}), "
        f"Train GPU time={ct['total_train_time_hours']}h"
    )


if __name__ == "__main__":
    main()
