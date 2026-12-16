# Changelog

All notable changes to ToolFit are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed (2026-12-16 full-project code review — see `docs/CODE_REVIEW_FIXES_2026-12-16.md` for the complete list)
- **P6 silent inference-failure swallowing**: `run_v2_p6_multiseed_and_natgen.py` now rejects/validates prediction files containing `error` rows, self-heals truncated files on re-run, retries failed batches at `batch_size=4`, and fails loudly instead of scoring pipeline errors as model failures. Same `error`-row rejection added to `build_v2_public_artifacts.py::_score_raw_pred` and `analyze_v1_results.py::_load_predictions`; `infer.run_inference` prints a loud stderr warning when batches fail.
- **Scorer calibers**: behavioral diagnostics (`over_clarify` / `fabricated_arg_call` / `wrong_tool_call`) now use the fence-stripped parse so fenced-but-semantically-valid outputs are counted; duplicate and incomplete group records fail closed in both `scorer.summarize_scores` and `stats.group_pass_map` (output schema unchanged — frozen run summaries stay byte-comparable); argument key comparison is order-insensitive.
- **Figure 5(B)**: panel (B) y-axis lower bound is now data-driven with matching negative 25%-step ticks (was hard-coded `-10%` while control values reach `-32%`, drawing curves outside the panel). Only `fig5_*.svg` changed on regeneration.
- **P6 train reuse provenance**: reused adapters are now verified against `data_sha256` / `seed` in `train_summary.json` instead of file-existence only.
- **Training resilience**: `train.py` streams `train_steps.jsonl` per step and saves a per-epoch adapter + optimizer/scheduler checkpoint (`last_checkpoint.pt`); `set_all_seeds` gains an opt-in `strict_determinism` flag.
- **Fail-closed leakage audit**: `data_gen.audit_v1_dataset` now raises on any cross-split overlap, pilot-entity reuse, or OOD leakage instead of only recording it.
- **Robustness/correctness fixes**: `<|im_end|>` negative/unk-id guard (`prompts.py`), dead demo-word condition simplified (`baselines.py`), `_cramers_v` length-mismatch & paired-column guard (`position_study.py`), S1/S2 positional pairing asserts (`position_study.py`, `natgen_v2.py`), `boot_se` NaN guard and test-split filter in case studies (`stats.py`), `python -O`-safe gold-exec validation (`mock_runtime.py`), per-sample `mock_world` copies (`pilot_data.py`), snapshot-builder explicit-key lookups + duplicate-level guard + global peak-VRAM (`build_v2_public_artifacts.py`), `recompute_all --verify` no longer self-compares on first run, LF line endings for `v1_analysis.json`/`v1_report.md` (`.gitattributes`), and `test_v2_m2_1_runs_and_reproducibility` now skips (not fails) when the model cache is absent offline.
- **Verified zero impact on published numbers**: no fenced outputs or non-null error rows exist in any historical prediction file; `reports/results_v2_public.json` unchanged; offline test suite 76 passed / 15 skipped / 0 failed (15 `requires_tokenizer` tests skipped without HF cache).

- Added MIT `LICENSE`, `CHANGELOG.md`, `CONTRIBUTING.md`, `CITATION.cff`, and GitHub Actions CPU CI workflow (`.github/workflows/ci.yml`).
- Added bilingual `README.md` (Chinese default) and `README.en.md` (English) with top-level language switcher and standard open-source badges.
- Added milestone-driven `v2.1 → v3.0` research and engineering roadmap in `docs/ROADMAP_V3.md`.

## [2.0.0] - 2026-12-16

### Added
- **V2 Stress & Role-Rotation Suite (`M1`, `M2`, `P0`)**: Tool anonymization, order permutation, high-confusion decoy distractors, leakage-free 3-shot/6-shot baselines, and full 3 X/Y/Z role rotations × 2 seeds (`12` runs) correcting V1's single-rotation OOD claim (`S2 - S1 = -0.17 pp [-3.00, +2.67]` on `test_main`; `-0.83 pp [-5.83, +3.75]` on `test_ood`).
- **Positional Shortcut Investigation (`M2.1`, `P1`, `P5`)**: Fixed-weight 4-position intervention, Teacher-Forced Decision Margin, nested `Bias-0..100` + `Reverse-Bias` strength ladder (`moved_sample_count = 0..150` of 360), minimal-edit `S-Mix-PosOnly` & stratified-random `S-Mix-Balanced` repairs, plus exploratory 28-layer Logit Lens and full-residual Activation Patching.
- **Post-Training Algorithm & Scale Studies (`P2`, `P3`, `P4`)**: Exact token-sum 4-mode action-weighted cross-entropy × data-bias interaction, fixed-150-step vs. fixed-5-epoch scaling (`N=120/240/360`), and pure BF16 `Qwen2.5-3B-Instruct` LoRA replication.
- **5-Seed Stability & Blind Natural-Language Generalization (`P6`)**: 5-seed core runs (`[17, 42, 73, 101, 2026]`), 3 stratified data-sampling seeds (`ds2026220/221/222`), and blind `test_natgen_v2` (72 groups / 36 swap blocks / 216 samples across 2 unseen domains + 3 seen paraphrased domains, `automated_audit_only_pending_human_review`) with complete 72-group review dossier (`docs/natgen_v2_full_review_packet.md`).
- **Public Reproducibility & Verification (`P7`, `P7.1`, `P7.2`)**: Privacy-audited machine-readable snapshot (`reports/results_v2_public.json`) with desensitized per-group strict-pass matrices, 9 auto-rendered tables in `reports/v2_report.md`, 6 deterministic vector SVG figures (`reports/figures/*.svg`), 3-tier pytest markers (`requires_tokenizer`, `requires_runs`), and one-click 11-stage verification (`scripts/recompute_all.py --verify`).

## [1.0.0] - 2026-12-14

### Added
- Frozen `v1` Chinese single-turn tool-use benchmark (`data/v1/*`: 1,240 samples across 3 training domains + 2 OOD domains + double-missing challenge set) with zero cross-split leakage and exact paired target-token equality (`6,175` supervised tokens/epoch).
- 6-layer strict protocol parser & scorer (`src/toolfit/schema.py`, `scorer.py`, `mock_runtime.py`), explicit BF16 LoRA trainer with exact token-sum gradient accumulation (`src/toolfit/train.py`), domain-stratified paired cluster bootstrap (`src/toolfit/stats.py`), and initial V1 report (`reports/v1_report.md`).
