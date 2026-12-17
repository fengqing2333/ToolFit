# Contributing to ToolFit

Thank you for your interest in contributing to **ToolFit**! This repository enforces strict scientific reproducibility, data immutability, and privacy hygiene standards.

## Development Setup

ToolFit pins **Python 3.11** (`>=3.11,<3.12`) and uses `uv` with `uv.lock`:

```bash
uv python install 3.11
uv sync --locked --dev
```

## Core Rules

1. **Never mutate frozen historical datasets or results**: Files under `data/v1/` and `data/v2/` (and their `manifest.json` SHA256 hashes) are immutable. Any new benchmark or training variant must be placed in a versioned directory (e.g., `data/v3/`).
2. **Never hand-edit auto-rendered report tables**: Quantitative tables in `reports/positional_shortcuts.md` between `<!-- AUTO_TABLE:...:START -->` and `END` markers are generated deterministically from `reports/results_v2_public.json` via:
   ```bash
   python scripts/build_v2_public_artifacts.py --render-tables --verify-report --verify-bootstraps
   ```
3. **Never inflate test `N` across seeds**: Multi-seed comparisons must average group outcomes across seeds per `group_id` first and resample only the original swap blocks (`50` on `test_main`, `36` on `test_natgen_v2`).
4. **Privacy & repository hygiene**: Do not commit model weights (`*.safetensors`, `*.bin`, `*.pt`), raw run logs (`runs/`), local caches (`.cache/`), virtual environments (`.venv/`), local private notes (`*.local.md`), or absolute local filesystem paths.

## Running Tests Before Opening a PR

- **Pure public environment (no `runs/`, no model cache)**:
  ```bash
  pytest -v -m "not requires_tokenizer and not requires_runs"
  python scripts/build_v2_public_artifacts.py --verify-report --verify-bootstraps
  python scripts/generate_v2_figures.py
  ```
- **Full local environment (with cached Qwen2.5 tokenizers and `runs/`)**:
  ```bash
  pytest -v
  python scripts/recompute_all.py --verify
  python scripts/build_v2_public_artifacts.py --verify-from-runs --verify-report --verify-bootstraps
  ```

## Branch & Commit Workflow

- Create a focused feature branch from `main` (e.g., `feat/...`, `fix/...`, `docs/...`).
- Keep commits atomic with clear Conventional Commit prefixes (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).
- Ensure all automated tests and consistency checks pass before merging.
