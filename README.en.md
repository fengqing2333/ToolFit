<div align="center">

# ToolFit

**Data Efficiency, Positional Shortcuts, and Decision Robustness in Supervised Fine-Tuning for Chinese Tool Calling**

[简体中文](README.md) | **English**

[![Release](https://img.shields.io/badge/release-v2.1.0-2563eb.svg)](https://github.com/fengqing2333/ToolFit/releases/tag/v2.1.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab.svg)](pyproject.toml)
[![Public CI](https://github.com/fengqing2333/ToolFit/actions/workflows/ci.yml/badge.svg)](https://github.com/fengqing2333/ToolFit/actions/workflows/ci.yml)

</div>

**Contents** · [Overview](#overview) · [Key Research Artifacts](#key-research-artifacts) · [Headline Findings](#headline-findings) · [Quick Start](#quick-start) · [Reproducibility & Verification](#3-tier-reproducibility--verification-matrix) · [Repository Layout](#repository-layout) · [Contributing & Citation](#contributing-citation-and-license)

---

## Overview

ToolFit is a strictly controlled post-training and data-quality research project studying how small open-weight Chinese instruction models (`Qwen2.5-1.5B-Instruct` and `Qwen2.5-3B-Instruct`) learn reliable structured tool-use decisions under an **identical supervision budget** (`360` training examples / `6,175` supervised target tokens per epoch, verified 100% token-for-token across paired recipes):

- **`call`**: Invoke the matching tool with exact arguments and pass deterministic mock execution;
- **`clarify`**: Refrain from fabricating missing parameters and ask for the exact required field;
- **`unavailable`**: Refuse cleanly when the required capability is absent from the tool table.

Across **11 experimental stages and 111 BF16 LoRA training runs** (14.88 hours of pure training GPU time on a single consumer RTX 4070 12GB GPU; including 4 `v1_m3_verify` infrastructure verification runs — 107 formal research runs / 14.68 hours), every main quantitative table in the report is auto-rendered from a privacy-audited machine-readable snapshot and guarded by automated consistency tests.

---

## Key Research Artifacts

- **Final Research Report (`v2.0.0`)**: [reports/v2_report.md](reports/v2_report.md) (explicitly separating **Class A Directly Observed Facts**, **Class B Controlled Mechanism Explanations**, and **Class C Open Hypotheses**, with 9 auto-rendered tables)
- **Privacy-Audited Public Results Snapshot**: [reports/results_v2_public.json](reports/results_v2_public.json) (includes desensitized per-group `0/1` strict-pass matrices so external users can verify all 9 report tables, independently recompute 13 paired cluster bootstrap 95% CIs, and regenerate all 6 SVGs without `runs/`)
- **Deterministic Vector Figures**: `reports/figures/fig1_bias_strength_curve.svg` – `fig6_multiseed_and_natgen_v2.svg`
- **Complete 72-Group `test_natgen_v2` Review Packet**: [docs/natgen_v2_full_review_packet.md](docs/natgen_v2_full_review_packet.md) (full 3/4/5-tool definitions, requests, gold JSON answers, retained `automated_audit_only_pending_human_review` status, and explicit `table_size × (domain, attribute)` confounding disclosure)
- **`v2.1.0` (M0 + M0.1) Deliverables**:
  - **Orthogonal Benchmark & 34-Model Zero-Retrain Baseline**: [reports/v2_1_m0_execution_report.md](reports/v2_1_m0_execution_report.md) & [reports/results_v3_m0_ortho_public.json](reports/results_v3_m0_ortho_public.json) (`data/v3/natgen_ortho_v3.jsonl`, 72 groups / 36 swap blocks / 14 Cramér's V = `0.0000`)
  - **Real Human Sign-Off on `test_natgen_v2`**: [data/v2/p6/human_review_log.json](data/v2/p6/human_review_log.json) (`review_status = "human_reviewed"`, `62 approved / 10 flagged_minor / 0 flagged_ambiguous`; sign-off record in [docs/natgen_v2_human_signoff_record.md](docs/natgen_v2_human_signoff_record.md); frozen `v2.0.0` data & snapshot untouched)
  - **M0.1 Exploratory Seed Anomaly Diagnosis (Class C, zero retraining)**: [reports/v3_m0_1_anomaly_diagnosis.md](reports/v3_m0_1_anomaly_diagnosis.md) & [reports/results_v3_m0_1_diag_public.json](reports/results_v3_m0_1_diag_public.json) (all 5 seeds retained; `seed2026` equal-weight `pos_1 vs non_pos_1 = -18.75 pp`, slot-pooled `-19.91 pp`; explicit disclosure that inspected `natgen_ortho_v3` / `test_main` / `test_natgen_v2` are no longer claimed as unobserved blind tests)
- **Next-Phase Roadmap (`v2.1 → v3.0`)**: [docs/ROADMAP_V3.md](docs/ROADMAP_V3.md) (M1 causal subspace & path patching; M2 acceptance plan in [docs/M2_ALGORITHM_ACCEPTANCE_PLAN.md](docs/M2_ALGORITHM_ACCEPTANCE_PLAN.md) — M2 currently deferred)
- **Historical V1 Report**: [reports/v1_report.md](reports/v1_report.md)

---

## Headline Findings

> All numbers in this section are strictly synced with [reports/results_v2_public.json](reports/results_v2_public.json) and guarded by automated consistency tests.

1. **Prompting fails via two opposite decision modes — argument fabrication vs. severe over-refusal — NOT JSON syntax**: Base `1.5B` and `3B` models achieve `94.00%–100.00%` valid JSON format yet only `0.00%–9.00%` strict 3-condition group pass on `test_main` (`0.00%–11.11%` on blind `test_natgen_v2`). `1.5B Normal` (`fab = 78.0%`), `1.5B Strong` (`fab = 68.0%`), and `3B Normal` (`55.0%`) fail largely by fabricating missing arguments, whereas **`3B Strong` suppresses fabrication to `3.0%` by swinging to severe over-refusal** (`65/100` `missing_arg` and `44/100` `callable` items predicted as `unavailable`, yielding `callable = 38.0%`, `missing_arg = 22.0%`, `missing_tool = 98.0%`, `natgen_v2 = 8/72 = 11.11%`). 360-sample BF16 LoRA SFT raises `1.5B S-Mix-Balanced` to `92.50%` (matched 2-seed `[17,42]`; 5-seed `91.40 ± 3.65%`) and `3B S-Mix-Balanced` to `96.50 ± 2.12%` (2-seed `[17,42]`).
2. **Role rotation retracts V1's single-rotation OOD claim; `S2` wins decisively in extreme low-data regimes**: Across 3 X/Y/Z role rotations × 2 seeds (`12` runs) at `N=360`, `S2 - S1 = -0.17 pp [-3.00, +2.67]` on `test_main` (`-0.83 pp [-5.83, +3.75]` on `test_ood`). However, under fixed 150 optimizer steps at `N=120` (2-seed `[17,42]`), contrastive `S2` beats `S1` by **`+25.0 pp [+18.5, +32.0]`** (`83.5%` vs `58.5%`).
3. **Deterministic parity coupling caused a catastrophic positional shortcut, probed via Logit Lens & Activation Patching**: `S-Mix-Original`'s `[0,60,0,60]` `missing_arg` slot skew collapsed `pos_1` accuracy to `4.5%`. Fixed-weight permutation, the `Bias-0..100` + `Reverse-Bias` ladder (`moved_sample_count = 0..150` of 360), and minimal-edit `PosOnly` retraining (5-seed `+29.00 pp`) establish causality. Exploratory 28-layer Logit Lens diverges across `L19–L24` (peak `-9.54` logits), while full-residual Activation Patching shows high mid-to-late sensitivity (`paired_pos2_patch` mid block `L9–L18`: `seed17 = 91.83%`, `seed42 = 91.10%`, single-layer peak `L22/L24 = 100.14%`; `cross_sample_pos2_control` mid block `94.36% / 94.92%`, late block `101.95% / 102.17%` normalized margin restoration). Whether this reflects an independent low-rank positional direction or a general `clarify` action preference is explicitly retained as a **Class C** hypothesis.
4. **Data repair outperforms action-weighted loss; shortcut collapse is scale-dependent**: On matched 2-seed `[17,42]`, unweighted data repair (`PosOnly 90.0%` / `Balanced 92.5%`) beats `Orig + full_action_w8` (`73.0%`) by **`17.0–19.5 pp`** (and on matched 3-seed `[17,42,73]`, `Balanced 92.67%` leads `68.33%` by `+24.33 pp`). `Qwen2.5-3B` resists discrete collapse on `S-Mix-Original` (`95.00 ± 0.00%`), yet Teacher-Forced Decision Margin still exposes `-2.12` logits of latent `pos_1` erosion.
5. **Blind natural-language generalization (`test_natgen_v2`, 72 groups)**: On 5-seed `1.5B`, `PosOnly` (`72.22 ± 2.20%`, `+35.00 pp`) and `Balanced` (`70.00 ± 3.49%`, counts `49/72, 49/72, 52/72, 54/72, 48/72`, `+32.78 pp`) strongly rescue `Original` (`37.22 ± 6.16%`). `3B Balanced` reaches `79.86 ± 6.87%` (`+11.81 pp [+4.17, +19.44]` over matched 2-seed `1.5B Balanced 68.06%`), with hyphenated mixed CN-EN IDs (`mixed_cn_en_id`: `40/68 = 58.82%`) remaining the primary failure mode.

6. **`v2.1.0` Orthogonal `natgen_ortho_v3` Baseline & M0.1 Diagnosis**: On the unconfounded 72-group orthogonal benchmark (34 frozen `v2.0.0` models, zero retraining), `1.5B S-Mix-Balanced` (5-seed `83.33 ± 14.33%`) and `3B S-Mix-Balanced` (2-seed `95.83 ± 3.93%`) strongly outperform `1.5B Original` (`45.83 ± 8.51%`); for `3B Balanced size 4−3`, only 4/12 matched units are non-zero and all come from `seed42` (exact two-sided sign-flip `p = 0.125`), so it is not claimed as a deterministic tool-count gain. M0.1 exploratory diagnosis characterizes `1.5B Balanced seed2026` (`42/72`) via low `clarify` margin and `pos_1` vulnerability (`-18.75 pp` equal-weight / `-19.91 pp` pooled).

<p align="center">
  <img src="reports/figures/fig1_bias_strength_curve.svg" alt="Positional Bias Strength Curve" width="92%">
</p>
<p align="center">
  <img src="reports/figures/fig6_multiseed_and_natgen_v2.svg" alt="Multi-Seed Sensitivity and Blind NatGen-v2" width="92%">
</p>

---

## Quick Start

ToolFit pins **Python 3.11** (`requires-python = ">=3.11,<3.12"`) with `uv.lock`:

```bash
# Clone the repository
git clone https://github.com/fengqing2333/ToolFit.git
cd ToolFit

# Install uv if needed: https://docs.astral.sh/uv/
# Create the Python 3.11 environment and sync dependencies exactly per uv.lock (incl. pytest)
uv python install 3.11
uv sync --locked --dev

# Activate venv (Linux/macOS: source .venv/bin/activate | Windows PowerShell: .\.venv\Scripts\Activate.ps1)
```

---

## 3-Tier Reproducibility & Verification Matrix

Model weights, local caches, and raw run logs (`runs/`, `.cache/`, `.venv/`) are gitignored. Verification commands are cleanly stratified by external dependencies:

| Verification Tier | Command | External Dependencies | What Is Verified |
|---|---|---|---|
| **1a. Pure Public Repo** | `pytest -v -m "not requires_tokenizer and not requires_runs"` | **None** (CPU only) | Protocol parsing, 6-layer scoring, mock runtime, leakage/collision audits, weighted-loss gradient equivalence, snapshot privacy, 9 auto-rendered tables, 13 independent paired cluster bootstraps, 6 deterministic SVGs, 72-group NatGen packet, zero absolute paths |
| **1b. Full `pytest` (Auto-Detect)** | `pytest -v` | **None** (CPU only) | Pure-public tests `PASSED`; `requires_tokenizer` & `requires_runs` cleanly `SKIPPED` via `tests/conftest.py` (`0 failed, 0 errors`) |
| **1c. Public Tables + Bootstraps** | `python scripts/build_v2_public_artifacts.py --verify-report --verify-bootstraps` | **None** (CPU only) | Byte-exact verification of all 9 report tables + independent recomputation of 13 paired cluster bootstrap 95% CIs from desensitized per-group `0/1` pass matrices |
| **1d. Vector Figures** | `python scripts/generate_v2_figures.py` | **None** (CPU only) | Deterministic regeneration of all 6 SVG figures directly from `reports/results_v2_public.json` |
| **2. With Local Qwen Tokenizers** | `pytest -v -m "not requires_runs"` | Cached `Qwen2.5-1.5B/3B` tokenizers | Adds chat-template masking, BPE action-token boundary (`call/clarify/unavailable`), and paired token-equality tests |
| **3. Full Local Environment (`runs/`)** | `python scripts/recompute_all.py --verify`<br>`python scripts/build_v2_public_artifacts.py --verify-from-runs --verify-report --verify-bootstraps`<br>`pytest -v` | Local `runs/` + cached tokenizers | End-to-end raw LLM text scoring across all **11 stages** & **56 frozen files** (`0 skipped` across all local tests) |

---

## Repository Layout

```text
ToolFit/
├── .github/workflows/ci.yml     # Pure-CPU GitHub Actions CI
├── configs/                     # Frozen model, training, and prompt configs (1.5B / 3B)
├── data/                        # Immutable frozen datasets & SHA256 manifests (v1 / v2)
├── docs/                        # Roadmaps (ROADMAP.md / ROADMAP_V3.md), 72-group review packet & code-review fix log
├── reports/                     # v1/v2 reports, results_v2_public.json, and 6 SVG figures
├── scripts/                     # Training, eval, recompute, snapshot, and figure scripts
├── src/toolfit/                 # Core package (schema/scorer/train/stats/position_study/mech_interp)
├── tests/                       # 3-tier regression & consistency suite (conftest.py + 20 test modules)
├── CHANGELOG.md                 # Release history
├── CITATION.cff                 # Standard citation metadata
├── CONTRIBUTING.md              # Contribution & reproducibility rules
└── LICENSE                      # MIT License
```

---

## Contributing, Citation, and License

- **Contributing**: See [CONTRIBUTING.md](CONTRIBUTING.md); release history in [CHANGELOG.md](CHANGELOG.md).
- **License**: Released under the [MIT License](LICENSE).
- **Citation**: See [CITATION.cff](CITATION.cff) or cite:

```bibtex
@software{toolfit2026,
  title   = {ToolFit: Data Efficiency, Positional Shortcuts, and Decision Robustness in SFT for Chinese Tool Calling},
  author  = {fengqing2333},
  year    = {2026},
  version = {2.1.0},
  url     = {https://github.com/fengqing2333/ToolFit},
  license = {MIT}
}
```
