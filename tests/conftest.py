"""Explicit pytest environment classification for public-repo vs. local-tokenizer vs. local-runs tests."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from huggingface_hub import try_to_load_from_cache
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_model_id_and_rev(cfg_name: str) -> tuple[str, str]:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / cfg_name).read_text(encoding="utf-8"))
    return str(cfg["model_id"]), str(cfg["revision"]).strip()


@lru_cache(maxsize=4)
def has_local_qwen_tokenizer(scale: str = "1.5b") -> bool:
    """Return True iff the pinned Qwen2.5 tokenizer snapshot is present in the local HF cache."""
    cfg_name = "model_3b_v2.yaml" if scale == "3b" else "model_v1.yaml"
    model_id, revision = _load_model_id_and_rev(cfg_name)
    cached = try_to_load_from_cache(
        repo_id=model_id,
        filename="tokenizer_config.json",
        revision=revision,
    )
    return isinstance(cached, str) and Path(cached).is_file()


@lru_cache(maxsize=1)
def has_local_runs_dir() -> bool:
    """Return True iff local runs/ training & prediction artifacts are present."""
    return (
        (REPO_ROOT / "runs" / "v1_m4_formal").is_dir()
        and (REPO_ROOT / "runs" / "v2_p6" / "v2_p6_summary.json").is_file()
    )


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip marker-tagged tests ONLY when their declared external dependency is absent."""
    tok_marker = item.get_closest_marker("requires_tokenizer")
    if tok_marker is not None:
        scale = str(tok_marker.kwargs.get("scale", "1.5b"))
        need_3b = scale in ("3b", "both")
        need_15 = scale in ("1.5b", "both")
        if (need_15 and not has_local_qwen_tokenizer("1.5b")) or (
            need_3b and not has_local_qwen_tokenizer("3b")
        ):
            pytest.skip(
                f"Requires locally cached Qwen2.5 ({scale}) tokenizer "
                "(deselect via -m 'not requires_tokenizer' in public-repo-only checkouts)"
            )

    if item.get_closest_marker("requires_runs") is not None:
        if not has_local_runs_dir():
            pytest.skip(
                "Requires local runs/ artifacts "
                "(deselect via -m 'not requires_runs' in public-repo-only checkouts)"
            )
