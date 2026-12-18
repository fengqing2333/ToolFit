"""Run-integrity checks for the frozen A/B experiment runners.

The original `_pred_complete` in each runner asked three questions of a cached
prediction file: does it exist, does it have the right number of lines, and does
any row carry an `error`.  That is not enough.  A file can have the right length
and no errors while covering the wrong samples (a regenerated dataset with the
same cardinality), while another model was loaded, or under a different prompt.

This module adds checks that are cheap, side-effect free and testable without a
GPU:

* UID-set equality against the frozen dataset (missing / duplicate / extra).
* Dataset SHA256 pinned in the freeze manifest.
* Prompt and model-config SHA256 pinned in the manifest.
* An explicit run-matrix check so `stats` refuses to publish a headline result
  computed from a subset of the (recipe, seed) runs it claims to cover.

Nothing here rewrites an existing artifact.  Historical predictions predate some
of these fields (they record no adapter hash and no prompt hash of their own);
for those the manifest plus the current file state is the only available
evidence, and that limitation is reported rather than papered over.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class IntegrityReport:
    ok: bool
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    #: Metadata the frozen manifest never recorded, so it cannot be verified at
    #: all.  Reported, never silently treated as a pass.
    unverified: list[str] = field(default_factory=list)
    n_rows: int = 0
    n_expected: int = 0

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "n_rows": self.n_rows,
            "n_expected": self.n_expected,
            "problems": self.problems,
            "warnings": self.warnings,
            "unverified": self.unverified,
        }


def load_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file, reporting corruption instead of raising a bare error."""
    rows: list[dict] = []
    text = Path(path).read_text(encoding="utf-8")
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: line {i} is not valid JSON ({exc})") from exc
    return rows


def check_predictions(
    pred_path: Path,
    expected_uids: Sequence[str],
    uid_field: str = "uid",
) -> IntegrityReport:
    """Compare a prediction file against the frozen UID set.

    Detects: missing file, unreadable/truncated file, duplicate UIDs, UIDs that
    are absent from the dataset, and UIDs present in the file but not expected.
    """
    rep = IntegrityReport(ok=False, n_expected=len(expected_uids))
    p = Path(pred_path)
    if not p.exists():
        rep.problems.append("file_missing")
        return rep
    try:
        rows = load_jsonl(p)
    except (ValueError, UnicodeDecodeError, OSError) as exc:
        rep.problems.append(f"file_unreadable: {exc}")
        return rep

    rep.n_rows = len(rows)
    if any(r.get("error") for r in rows):
        rep.problems.append("error_rows_present")

    key = uid_field if uid_field in (rows[0] if rows else {}) else "sample_id"
    uids = [r.get(key) for r in rows]
    dupes = sorted({u for u in uids if uids.count(u) > 1})
    if dupes:
        rep.problems.append(f"duplicate_uids:{len(dupes)}")
    expected = set(expected_uids)
    got = set(uids)
    missing = sorted(expected - got)
    extra = sorted(got - expected)
    if missing:
        rep.problems.append(f"missing_uids:{len(missing)}")
    if extra:
        rep.problems.append(f"unexpected_uids:{len(extra)}")
    # Same row count but a different sample set is the silent failure mode the
    # old length-only check could not see.
    if not rep.problems and len(rows) == len(expected_uids):
        rep.ok = True
    return rep


def check_run_matrix(
    present: Iterable[str],
    expected: Iterable[str],
) -> tuple[bool, list[str], list[str]]:
    """Return (complete, missing, unexpected) for a (recipe, seed) run matrix."""
    have = set(present)
    want = set(expected)
    missing = sorted(want - have)
    unexpected = sorted(have - want)
    return (not missing), missing, unexpected


#: Manifest sub-documents that have been used to park a SHA256 in this project.
#: Direction A froze its data hashes under ``manifest["data"]``; Directions B and
#: B2 froze theirs under ``manifest["selection"]``.  A lookup that only checked
#: ``manifest["data"]`` silently "passed" for B/B2 — it found no hash, emitted a
#: warning and returned ``ok=True`` for *any* file.  Both layouts must resolve.
_SHA_HOLDER_KEYS: tuple[str, ...] = ("data", "selection", "protocol", "models", "")

#: The two files whose contents make up an adapter's frozen hash, in the order the
#: freeze step hashed them.
ADAPTER_FILES: tuple[str, ...] = ("adapter_config.json", "adapter_model.safetensors")

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _is_hex64(s: str) -> bool:
    return bool(_HEX64_RE.match(s))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def adapter_dir_sha256(path: Path) -> str | None:
    """The frozen adapter-content hash, or ``None`` if a required file is absent.

    Reproduces the algorithm the three ``freeze`` steps used: for each of
    ``ADAPTER_FILES`` present in the directory, feed the file *name* and then the
    hex digest of its bytes into one SHA256.  Direction A skipped a missing file;
    Directions B and B2 fed the literal ``b"MISSING"``.  Every one of the 15
    frozen adapters has both files, so the three variants agree on all recorded
    values — verified against ``design_manifest.json``, ``bfcl_manifest.json`` and
    ``toolace_manifest.json``.

    Returning ``None`` instead of a hash keeps "the adapter is not on disk" a
    distinct outcome from "the adapter is on disk and differs", which is what the
    caller has to report.
    """
    d = Path(path)
    if not d.is_dir():
        return None
    h = hashlib.sha256()
    for name in ADAPTER_FILES:
        f = d / name
        if not f.exists():
            return None
        h.update(name.encode())
        h.update(file_sha256(f).encode())
    return h.hexdigest()


def find_manifest_sha(manifest: dict, key: str) -> str | None:
    """Locate ``key`` wherever this project has parked a frozen SHA256."""
    for holder in _SHA_HOLDER_KEYS:
        node = manifest.get(holder) if holder else manifest
        if isinstance(node, dict) and isinstance(node.get(key), str):
            return node[key]
    return None


#: Manifest paths that have held the ``<recipe>_seed<seed> -> {path, sha256}``
#: mapping in this project.  Direction A froze it at ``models.adapters``; B and B2
#: froze the identical block at ``protocol.models.adapters``.
_ADAPTER_BLOCK_PATHS: tuple[tuple[str, ...], ...] = (
    ("models", "adapters"),
    ("protocol", "models", "adapters"),
)


def find_adapter_sha(manifest: dict, name: str) -> tuple[str | None, str | None]:
    """Return ``(sha256, manifest_location)`` for one adapter, or ``(None, None)``.

    The three frozen manifests do **not** use a flat key.  They store
    ``adapters -> <recipe>_seed<seed> -> {path, sha256}`` under either
    ``manifest["models"]`` (Direction A) or ``manifest["protocol"]["models"]``
    (Directions B and B2).  The previous lookup searched for a literal
    ``"adapter_sha256::<name>"`` key, found nothing in any of the three, and so
    reported every adapter as ``unverified`` — a wrong adapter hash passed
    silently even though the manifest did record the right one.  All three real
    layouts are resolved here; the flat form is kept for compatibility.
    """
    for path in _ADAPTER_BLOCK_PATHS:
        node = manifest
        for key in path:
            node = node.get(key) if isinstance(node, dict) else None
            if node is None:
                break
        if not isinstance(node, dict):
            continue
        entry = node.get(name)
        location = ".".join((*path, name))
        if isinstance(entry, dict) and isinstance(entry.get("sha256"), str):
            return entry["sha256"], location
        if isinstance(entry, str):
            return entry, location
    flat = find_manifest_sha(manifest, f"adapter_sha256::{name}")
    if flat is not None:
        return flat, f"adapter_sha256::{name}"
    return None, None


def verify_manifest_binding(
    manifest: dict,
    data_path: Path,
    data_sha_key: str,
    prompt_cfg_path: Path | None = None,
    model_cfg_path: Path | None = None,
    *,
    pilot_path: Path | None = None,
    pilot_sha_key: str | None = None,
    adapters: dict[str, str] | None = None,
    require_data_sha: bool = True,
) -> IntegrityReport:
    """Check that the frozen data/config/adapter hashes still match what is on disk.

    Three outcomes are distinguished, and only the first two are silent:

    * **present and matching** — pass;
    * **present and mismatching** — hard failure (``*_mismatch``);
    * **absent from the manifest** — reported in ``unverified`` so the caller can
      state plainly which historical metadata cannot be checked.  When the
      *data* hash is absent and ``require_data_sha`` is set (the default) this
      is a hard failure: a manifest that does not pin the dataset cannot
      authenticate it, and returning ``ok=True`` there is exactly the bug this
      function had.

    ``adapters`` maps ``<recipe>_seed<seed>`` to either an adapter **directory**
    (hashed with :func:`adapter_dir_sha256`, and a hard failure when the
    directory or one of its files is gone) or a precomputed 64-hex digest.  The
    recorded value is read from whichever of the three real manifest layouts
    holds it — see :func:`find_adapter_sha`.  Passing no adapters verifies none,
    which is reported as such rather than as a pass.
    """
    rep = IntegrityReport(ok=True)
    rep.unverified = []

    want = find_manifest_sha(manifest, data_sha_key)
    if want is None:
        if require_data_sha:
            rep.problems.append(f"{data_sha_key}_absent_from_manifest")
            rep.ok = False
        else:
            rep.warnings.append(f"{data_sha_key}_absent_from_manifest")
            rep.unverified.append(data_sha_key)
    elif not Path(data_path).exists():
        rep.problems.append("data_file_missing")
        rep.ok = False
    elif file_sha256(data_path) != want:
        rep.problems.append(f"{data_sha_key}_mismatch")
        rep.ok = False

    if pilot_path is not None:
        pkey = pilot_sha_key or "pilot_sha256"
        pwant = find_manifest_sha(manifest, pkey)
        if pwant is None:
            rep.warnings.append(f"{pkey}_absent_from_manifest")
            rep.unverified.append(pkey)
        elif not Path(pilot_path).exists():
            rep.problems.append("pilot_file_missing")
            rep.ok = False
        elif file_sha256(pilot_path) != pwant:
            rep.problems.append(f"{pkey}_mismatch")
            rep.ok = False

    for key, path in (
        ("prompt_cfg_sha256", prompt_cfg_path),
        ("model_cfg_sha256", model_cfg_path),
    ):
        if path is None:
            continue
        want_cfg = find_manifest_sha(manifest, key)
        if want_cfg is None:
            rep.warnings.append(f"manifest_has_no_{key}")
            rep.unverified.append(key)
        elif not Path(path).exists():
            rep.problems.append(f"{key}_file_missing")
            rep.ok = False
        elif file_sha256(path) != want_cfg:
            rep.problems.append(f"{key}_mismatch")
            rep.ok = False

    for name, expected in (adapters or {}).items():
        recorded, location = find_adapter_sha(manifest, name)
        # What the caller actually has: a directory on disk, or a precomputed hash.
        if isinstance(expected, Path) or (isinstance(expected, str) and not _is_hex64(expected)):
            d = Path(expected)
            actual = adapter_dir_sha256(d)
            if actual is None:
                rep.problems.append(f"adapter_file_missing::{name}")
                rep.warnings.append(f"adapter_file_missing::{name} (expected under {d})")
                rep.ok = False
                continue
        else:
            actual = expected

        if recorded is None:
            # The historical protocol genuinely did not record this adapter, so
            # there is nothing to authenticate it against.  Say so; do not invent
            # a value and do not let it read as a pass.
            rep.warnings.append(f"adapter_sha256_not_recorded::{name}")
            rep.unverified.append(f"adapter::{name}")
        elif actual != recorded:
            rep.problems.append(f"adapter_sha256_mismatch::{name}")
            rep.warnings.append(
                f"adapter_sha256_mismatch::{name} recorded at {location}")
            rep.ok = False
    return rep


def report_integrity_notes(rep: IntegrityReport, *, stream=None) -> list[str]:
    """Print what could NOT be verified, and return the same list.

    ``unverified`` is not a pass.  A runner that stays quiet about it lets the
    reader assume every pinned hash was checked, so the notes go to stderr where
    they are visible without polluting stdout result files.
    """
    import sys  # noqa: PLC0415

    out = stream if stream is not None else sys.stderr
    notes = list(rep.warnings) + [f"cannot verify: {u}" for u in rep.unverified]
    for n in notes:
        print(f"    NOTE: {n}", file=out)
    return notes


def refuse_overwrite(path: Path, *, allow: bool = False) -> None:
    """A freeze must not silently replace an earlier frozen protocol."""
    if Path(path).exists() and not allow:
        raise FileExistsError(
            f"{path} already exists. A frozen manifest is immutable; pass "
            f"--allow-overwrite only when deliberately re-freezing, and record "
            f"the reason in the new manifest."
        )