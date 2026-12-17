"""Build, audit, and freeze (or verify) the orthogonal natgen_ortho_v3 benchmark in data/v3/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from recompute_all import verify_all_frozen_manifests  # noqa: E402
from toolfit.infer import load_model_config  # noqa: E402
from toolfit.natgen_ortho_v3 import (  # noqa: E402
    audit_natgen_ortho_v3_dataset,
    build_and_freeze_v3_ortho_dataset,
    load_all_historical_samples,
)
from toolfit.schema import compute_file_sha256, load_samples_jsonl  # noqa: E402

MODEL_1_5B_CFG = REPO_ROOT / "configs" / "model_v1.yaml"
MODEL_3B_CFG = REPO_ROOT / "configs" / "model_3b_v2.yaml"


def verify_v3_ortho_manifest(root: Path, *, check_tokenizers: bool = False) -> dict[str, Any]:
    """Verify frozen data/v3/manifest.json SHA256 hashes, zero leakage, and orthogonality."""
    v3_dir = root / "data" / "v3"
    mpath = v3_dir / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing frozen v3 manifest: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    for fname, meta in manifest["files"].items():
        actual = compute_file_sha256(v3_dir / fname)
        if actual != meta["sha256"]:
            raise AssertionError(
                f"v3 frozen hash mismatch ({fname}): {actual} != {meta['sha256']}"
            )

    samples = load_samples_jsonl(v3_dir / "natgen_ortho_v3.jsonl")
    meta_doc = json.loads((v3_dir / "natgen_ortho_v3_metadata.json").read_text(encoding="utf-8"))
    historical = load_all_historical_samples(root)

    tok_1_5b = None
    tok_3b = None
    if check_tokenizers:
        cfg_1 = load_model_config(MODEL_1_5B_CFG)
        cfg_3 = load_model_config(MODEL_3B_CFG)
        tok_1_5b = AutoTokenizer.from_pretrained(
            cfg_1["model_id"], revision=cfg_1["revision"], local_files_only=True
        )
        tok_3b = AutoTokenizer.from_pretrained(
            cfg_3["model_id"], revision=cfg_3["revision"], local_files_only=True
        )

    audit = audit_natgen_ortho_v3_dataset(
        samples,
        meta_doc["meta"],
        historical,
        tokenizer_1_5b=tok_1_5b,
        tokenizer_3b=tok_3b,
        max_seq_len=768,
    )
    return {"manifest": manifest, "recomputed_audit": audit}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or verify data/v3/natgen_ortho_v3.jsonl")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify existing frozen data/v3/manifest.json without overwriting files",
    )
    parser.add_argument(
        "--check-tokenizers",
        action="store_true",
        help="With --verify, also re-run dual-tokenizer max_seq_len <= 768 checks",
    )
    args = parser.parse_args()

    # Always verify all 56 historical v1/v2 frozen files are untouched.
    prior = verify_all_frozen_manifests(REPO_ROOT)
    print(f"[OK] Historical frozen manifests verified: {prior['total_frozen_files_verified']} files")

    if args.verify:
        res = verify_v3_ortho_manifest(REPO_ROOT, check_tokenizers=args.check_tokenizers)
        print("[OK] Verified frozen data/v3/manifest.json")
        print(json.dumps(res["recomputed_audit"], ensure_ascii=False, indent=2))
        return

    cfg_1 = load_model_config(MODEL_1_5B_CFG)
    cfg_3 = load_model_config(MODEL_3B_CFG)
    tok_1_5b = AutoTokenizer.from_pretrained(
        cfg_1["model_id"], revision=cfg_1["revision"], local_files_only=True
    )
    tok_3b = AutoTokenizer.from_pretrained(
        cfg_3["model_id"], revision=cfg_3["revision"], local_files_only=True
    )

    manifest = build_and_freeze_v3_ortho_dataset(
        REPO_ROOT,
        tokenizer_1_5b=tok_1_5b,
        tokenizer_3b=tok_3b,
        max_seq_len=768,
    )
    print("[OK] Built and froze data/v3/natgen_ortho_v3.jsonl and data/v3/manifest.json")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
