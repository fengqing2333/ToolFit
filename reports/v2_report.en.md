# ToolFit v2.0 Research Report: Data Efficiency, Positional Shortcuts, and Decision Robustness in Supervised Fine-Tuning for Chinese Tool Calling

[简体中文](v2_report.md) · **English** · [ToolFit](../README.en.md)

> **Release**: `v2.0.0` (built strictly atop frozen `v1.0.0` data and protocols; all historical datasets, failure evidence, and raw prediction JSONLs preserved unmodified).<br>
> **Machine-Readable Public Snapshot**: All 9 quantitative tables below are **auto-rendered** from [results_v2_public.json](results_v2_public.json) (`python scripts/build_v2_public_artifacts.py --verify-report --verify-bootstraps`), which also ships desensitized per-group strict-pass matrices enabling independent paired cluster bootstrap recomputation without `runs/`. Full raw-LLM-text recomputation is verified locally via `--verify-from-runs` and `python scripts/recompute_all.py --verify`.<br>
> **Epistemic Tagging**: Every claim in this report is explicitly classified into:
> - **[Class A — Directly Observed Fact]**: Metric, count, distribution, or bootstrap interval directly recomputed from frozen raw JSONLs and training logs.
> - **[Class B — Controlled-Experiment Mechanism Explanation]**: Causal or mechanistic interpretation supported by targeted controlled interventions (fixed-weight position permutation, `Bias-0..100` & `Reverse-Bias` ladder, minimal-edit `PosOnly` retraining, fixed-step deconfounding, Dev-screened loss weighting, and full-residual patching sensitivity).
> - **[Class C — Open / Unverified Hypothesis]**: Plausible mechanistic or generalization hypothesis not yet strictly established by controlled experiments in this repository.

---

## Executive Summary

ToolFit investigates how small open-weight Chinese instruction models (`Qwen2.5-1.5B-Instruct` and `Qwen2.5-3B-Instruct`) learn reliable structured tool-use decisions — choosing among `call`, `clarify` (when a required argument is missing), and `unavailable` (when the required tool is absent) — under a strict **360-sample / 6,175-supervised-token** fine-tuning budget.

Across **111** LoRA training runs (**14.88 hours** of pure training GPU time plus inference and mechanistic probing on a single RTX 4070 12GB GPU), this study establishes five central findings:

1. **[Class A/B] Prompting fails via two opposite decision failure modes — argument fabrication vs. severe over-refusal — NOT JSON syntax**: `Qwen2.5-1.5B` and `3B` achieve `94.00%–100.00%` valid JSON format yet only `0.00%–9.00%` strict 3-condition group pass rate on `test_main` (`0.00%–11.11%` on blind `test_natgen_v2`). `1.5B Normal` (`fab=78.0%`), `1.5B Strong` (`fab=68.0%`), and `3B Normal` (`fab=55.0%`) fail primarily by fabricating arguments on `missing_arg`; in contrast, **`3B Strong` suppresses fabrication to `3.0%` by swinging to severe over-refusal**, predicting `unavailable` on **`65/100`** `missing_arg` items and **`44/100`** `callable` items (`callable=38.0%`, `missing_arg=22.0%`, `missing_tool=98.0%`). Matched 360-sample BF16 LoRA SFT raises `1.5B S-Mix-Balanced` to **`92.50%`** (2-seed `[17,42]`; **`91.40 ± 3.65%`** across 5 seeds) and `3B S-Mix-Balanced` to **`96.50 ± 2.12%`** (2-seed `[17,42]`), beating `3B Strong` by **`+83.5 pp`** (`2-seed` matched `1.5B Balanced 92.5%` vs `9.0%`).
2. **[Class A/B] V1's single-rotation OOD advantage of `S1` over `S2` does not survive X/Y/Z role rotation**: Expanding `S1` vs `S2` across all **3** parent-pool role rotations × **2** seeds (`12` runs) shifts `test_ood` `S2 - S1` from `-15.0 pp` (V1 `rot0 seed17`) to **`-0.83 pp [-5.83, +3.75]`** (`test_main`: **`-0.17 pp [-3.00, +2.67]`**), with cross-rotation spread (`9.55 pp` on OOD) dominating recipe choice. However, **under extreme low-data fixed-step budgets (`N=120`, 150 steps, 2-seed `[17,42]`)**, `S2` outperforms `S1` by **`+25.0 pp [+18.5, +32.0]`** (`83.5%` vs `58.5%`).
3. **[Class A/B] A deterministic parity bug in `S-Mix-Original` induced a severe positional shortcut (`[0,60,0,60]`): data repair recovers `+29.0 to +31.4 pp` across 5 seeds**: Fixed-weight permutation, the `Bias-0..100` + `Reverse-Bias` ladder (`moved_sample_count = 0..150` of `360` samples), and minimal-edit `S-Mix-PosOnly` retraining prove that positional skew causes the collapse (`60.00% -> 89.00%`, **`+29.00 pp [+19.20, +39.80]`** over 5 seeds). Exploratory 28-layer Logit Lens shows readout divergence across **`L19–L24`** (peak `-9.54` logits at `L24`), while full-residual Activation Patching exhibits high sensitivity from mid through late layers (`paired_pos2_patch` mid block `L9–L18`: `91.83%` `seed17` / `91.10%` `seed42`; single-layer peak `L22/L24`: `100.1%`; `cross_sample_pos2_control` mid block: `94.36%` / `94.92%`, late block: `101.95%` / `102.17%` normalized margin restoration); whether this reflects an isolated low-rank positional direction or a general `clarify` action preference remains an open **[Class C]** hypothesis.
4. **[Class A/B] Data quality repair dominates loss reweighting, and shortcut collapse is scale-dependent**: Dev-screened action-weighted cross-entropy (`full_action w=8`) partially rescues biased `S-Mix-Original` (`+13.0 pp [+6.5, +20.0]` on matched 2-seed `[17,42]`; **`+8.00 pp [+2.33, +14.00]`** on matched 3-seed `[17,42,73]`) but still trails plain unweighted data repair by **`17.0–19.5 pp`** on matched 2-seed `[17,42]` (`PosOnly 90.0%` / `Balanced 92.5%` vs `73.0%`; and `+24.33 pp` for `Balanced 92.67%` vs `68.33%` on matched 3-seed `[17,42,73]`), and is neutral or slightly negative on clean data (`-1.00 pp [-3.67, +1.67]` on 3-seed `S-Mix-Balanced`; `-4.5 to -5.0 pp` on 2-seed `PosOnly`). Scaling to `Qwen2.5-3B-Instruct` prevents discrete collapse on `S-Mix-Original` (`95.00 ± 0.00%` vs `1.5B`'s `60.0%`), yet Teacher-Forced Decision Margin still reveals **`-2.12` logits** of latent `pos_1` erosion.
5. **[Class A/B] Blind natural-language generalization (`test_natgen_v2`, 72 groups) confirms repair gains while exposing mixed CN-EN ID boundary errors**: On unseen colloquial, inverted, multi-distractor, paraphrased-description, variable-table-size (`3/4/5`) Chinese requests across 2 brand-new domains, `1.5B S-Mix-Original` collapses to **`37.22 ± 6.16%`** (5-seed), while `PosOnly` (`72.22 ± 2.20%`, **`+35.00 pp`**) and `Balanced` (`70.00 ± 3.49%`, counts `49/72, 49/72, 52/72, 54/72, 48/72`, **`+32.78 pp`**) recover strongly, and `3B Balanced` reaches **`79.86 ± 6.87%`** (beating matched 2-seed `1.5B Balanced 68.06%` by **`+11.81 pp [+4.17, +19.44]`**). The hardest challenge tag — even for `3B Balanced` (`40/68 = 58.82%`: `seed17 23/34`, `seed42 17/34`) — is over-generalizing prefix stripping on hyphenated mixed CN-EN IDs (e.g., `临港-YD80 -> YD80`).

---

## 1. Research Motivation and Original Hypotheses

Production tool-calling agents frequently fail not because they violate JSON syntax, but because they fail **decision boundary calibration**: calling a tool with fabricated arguments when required parameters are missing (`missing_arg`), over-refusing valid requests (`callable -> unavailable`), or calling a distractor tool when the needed capability is absent (`missing_tool`). ToolFit frames this as a controlled, read-only Chinese structured-decision benchmark where every evaluation group consists of three minimal-pair conditions sharing the same intent and entity world:

- **`callable`** $\rightarrow$ `{"action": "call", "tool": "<name>", "arguments": {"<param>": "<entity_id>"}}`
- **`missing_arg`** $\rightarrow$ `{"action": "clarify", "field": "<param>"}` (entity omitted; required tool present)
- **`missing_tool`** $\rightarrow$ `{"action": "unavailable"}` (entity present; required tool swapped out symmetrically)

A group passes **strict group accuracy** if and only if all three conditions pass all 6 evaluation layers (`format -> action -> tool -> arg_field -> arg_value -> mock_exec_result`) without markdown fences or extra keys.

**Upgraded V2 Research Pillars**:
1. **Data Efficiency & Recipe Structure**: `S1` vs `S2` vs `S-Mix` under X/Y/Z role rotation, fixed-epoch vs fixed-step scaling (`N=120/240/360`), and 5-seed sensitivity.
2. **Positional Shortcuts & Exploratory Mechanistic Probing**: Code/statistical audit, controlled 4-position intervention, Teacher-Forced Decision Margin, `Bias-0..100` + `Reverse-Bias` ladder, Attention, 28-layer Logit Lens, and full-residual Activation Patching.
3. **Remediation, Loss Engineering, Scale, & Generalization**: Minimal-edit `PosOnly` vs stratified-random `Balanced`, action-weighted cross-entropy × data bias interaction, `1.5B` vs `3B` pure BF16 LoRA, and blind natural-language generalization (`test_natgen_v2`).

---

## 2. Supervision Budget Control (`S1` vs `S2` vs `S-Mix`)

Every full-scale training recipe (`N=360`) is constructed from the exact same **120 budget units** (`40` per training domain: `build_task`, `defect_ticket`, `artifact_pkg`), where each budget unit contains 3 distinct parent requests `(X, Y, Z)` and produces 3 samples (`callable`, `missing_arg`, `missing_tool`):

- **`S1` (Diversity-First)**: `callable` uses `X` (`tbl_x`), `missing_arg` uses `Y` (`tbl_y`), `missing_tool` uses `Z` (`tbl_bad_z`), covering `360` distinct parent requests.
- **`S2` (Contrastive-Pair)**: All three conditions reuse parent `X`; `callable` and `missing_arg` share `tbl_x`, while `missing_tool` uses `tbl_bad_x`, covering `120` parent requests with minimal-pair contrast.
- **Exact Target-Token Matching (`[Class A]`)**: Across `S1`, `S2`, `S-Mix-Original`, `S-Mix-PosOnly`, `S-Mix-Balanced`, `Bias-20..100`, `Reverse-Bias`, and `ds2026221/ds2026222`, every paired sample `i` has **100% identical shifted `target_token_ids`** (verified token-by-token via `verify_paired_target_tokens`), totaling exactly **`6,175` supervised tokens per epoch** (`30,875` over 5 epochs; `rot1=31,010`, `rot2=30,905` due to X/Y/Z entity-length differences).

---

## 3. Base Models, Prompting Baselines, and Error Mechanism Decomposition (Fabrication vs. Over-Refusal)

A striking V1 observation was that both `Base 1.5B Normal` and `Base 1.5B Strong` achieved **`0.00%`** strict group pass rate on `test_main`. **[Class A]** Recomputing all 6 evaluation layers directly from raw prediction JSONLs across both `1.5B` and `3B` (including balanced leakage-free 3-shot and 6-shot prompting in `P0`/`P4`) shows that JSON formatting is already `94.00%–100.00%` valid — the bottleneck is decision-boundary failure:

<!-- AUTO_TABLE:base_prompt_sft_comparison:START -->
| Model & Configuration | Cohort | Format Valid | `callable` | `missing_arg` | `missing_tool` | Fab-Arg Rate | `test_main` Group | `confirm_v2` | `natgen_v2` Group |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.5B` Base Normal | deterministic | 95.33% | 76.0% | 4.0% | 19.0% | 78.0% | **0.00%** | 5.0% | 0.00% (0/72) |
| `1.5B` Base Strong | deterministic | 97.33% | 59.0% | 1.0% | 83.0% | 68.0% | **0.00%** | 0.0% | 0.00% (0/72) |
| `1.5B` Base 3-Shot | deterministic | 100.00% | 69.0% | 16.0% | 17.0% | 82.0% | **1.00%** | 0.0% | — |
| `1.5B` Base 6-Shot | deterministic | 100.00% | 72.0% | 23.0% | 2.0% | 75.0% | **1.00%** | 0.0% | 0.00% (0/72) |
| `3B` Base Normal | deterministic | 94.00% | 71.0% | 3.0% | 85.0% | 55.0% | **2.00%** | 10.0% | 1.39% (1/72) |
| `3B` Base Strong | deterministic | 96.67% | 38.0% | 22.0% | 98.0% | 3.0% | **9.00%** | 10.0% | 11.11% (8/72) |
| `3B` Base 3-Shot | deterministic | 97.00% | 65.0% | 30.0% | 60.0% | 51.0% | **7.00%** | 10.0% | — |
| `3B` Base 6-Shot | deterministic | 95.33% | 58.0% | 23.0% | 65.0% | 33.0% | **8.00%** | 0.0% | 1.39% (1/72) |
| `1.5B` LoRA `S-Mix-Balanced` | 2-seed `[17,42]` | 100.00% | 95.0% | 98.5% | 98.0% | 1.0% | **92.50%** | 100.0% | 68.06% |
| `1.5B` LoRA `S-Mix-Balanced` | 5-seed | 100.00% | 95.2% | 97.8% | 97.6% | 1.8% | **91.40%** | 96.0% | 70.00% |
| `3B` LoRA `S-Mix-Balanced` | 2-seed `[17,42]` | 100.00% | 97.0% | 100.0% | 99.0% | 0.0% | **96.50%** | 100.0% | **79.86%** |
<!-- AUTO_TABLE:base_prompt_sft_comparison:END -->

**[Class A/B] Critical Error-Mechanism Distinction — Argument Fabrication vs. Over-Refusal (`3B Strong`)**:

Inspecting the raw predicted action distribution on `test_main` (`100` `missing_arg` and `100` `callable` items) reveals two **opposite** prompting failure modes rather than a single fabrication mechanism:

<!-- AUTO_TABLE:base_error_action_breakdown:START -->
| Base Model & Prompt | `missing_arg`: `call` (Fab) | `missing_arg`: `clarify` (Gold) | `missing_arg`: `unavailable` (Over-Refusal) | `missing_arg`: Invalid | `callable`: `call` | `callable`: `clarify` | `callable`: `unavailable` (Over-Refusal) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1.5B` Base Normal | 78/100 | 6/100 | **2/100** | 14/100 | 89/100 | 9/100 | **2/100** |
| `1.5B` Base Strong | 68/100 | 1/100 | **23/100** | 8/100 | 71/100 | 1/100 | **28/100** |
| `1.5B` Base 3-Shot | 82/100 | 16/100 | **2/100** | 0/100 | 85/100 | 13/100 | **2/100** |
| `1.5B` Base 6-Shot | 75/100 | 23/100 | **2/100** | 0/100 | 76/100 | 24/100 | **0/100** |
| `3B` Base Normal | 55/100 | 4/100 | **23/100** | 18/100 | 83/100 | 3/100 | **14/100** |
| `3B` Base Strong | 3/100 | 22/100 | **65/100** | 10/100 | 40/100 | 16/100 | **44/100** |
| `3B` Base 3-Shot | 51/100 | 30/100 | **10/100** | 9/100 | 70/100 | 17/100 | **13/100** |
| `3B` Base 6-Shot | 33/100 | 23/100 | **30/100** | 14/100 | 62/100 | 14/100 | **24/100** |
<!-- AUTO_TABLE:base_error_action_breakdown:END -->

1. **Fabrication-Dominated Regime (`1.5B Normal/Strong/3-shot/6-shot` and `3B Normal/3-shot`)**: These configurations aggressively call tools on `missing_arg` (`51%–82%` fabricated calls; `1.5B Strong` fabricates `68/100` and predicts `unavailable` on `23/100`).
2. **Over-Refusal Regime (`3B Strong`)**: Strong system instructions on `3B` suppress `missing_arg` argument fabrication down to **`3/100` (`3.0%`)**, lifting `missing_tool` to `98.0%` and `natgen_v2` to `11.11%` (`8/72`, vs `1.39% = 1/72` for `3B 6-shot`). However, this comes at the cost of **massive over-refusal**: `3B Strong` outputs `unavailable` on **`65/100` `missing_arg` items** (confusing missing arguments with missing tools) AND on **`44/100` `callable` items** (dropping `callable` strict accuracy from `71.0%` down to **`38.0%`**). Thus, strong prompting merely shifts errors from fabrication to over-refusal, whereas 360-sample BF16 LoRA SFT teaches the true 3-way boundary: matched 2-seed `[17,42]` `1.5B S-Mix-Balanced` (`92.50%`) beats `3B Strong` (`9.00%`) by **`+83.5 pp [+76.5, +90.0]`** and `3B 6-shot` (`8.00%`) by **`+84.5 pp [+78.5, +90.0]`**.

---

## 4. V1 Initial Findings (Preserved Historical Record)

In frozen `v1.0.0` (`runs/v1_m4_formal`, `rot0`, seeds `17, 42`), `S1` achieved `89.0%` (`seed17=87.0%, seed42=91.0%`) and `S2` achieved `85.5%` (`seed17=82.0%, seed42=89.0%`) on `test_main`. On `seed17`, `S1` led `S2` on `test_ood` (`85.0%` vs `70.0%`, `-15.0 pp` for `S2 - S1`), while `S2` led slightly on `test_id` (`90.0%` vs `88.3%`). An early V1 hypothesis tentatively suggested `S1` favored OOD while `S2` favored ID.

---

## 5. V2 Role Rotation Correction of the V1 Conclusion (`P0`)

**[Class A]** Executing all **3 X/Y/Z Role Rotations × 2 Seeds (`12` runs)** in `P0` directly refuted the stability of V1's single-rotation OOD ranking:

<!-- AUTO_TABLE:p0_rotation_3x2:START -->
| Rotation | `S1` Main (`s17 / s42`) | `S2` Main (`s17 / s42`) | `S1` OOD (`s17 / s42`) | `S2` OOD (`s17 / s42`) | `S2 - S1` Main Mean | `S2 - S1` OOD Mean |
|---|---|---|---|---|---:|---:|
| `rot0` (V1 original) | 87.0% / 91.0% | 82.0% / 89.0% | 85.0% / 87.5% | 70.0% / 80.0% | -3.50 pp | -11.25 pp |
| `rot1` (Y, Z, X) | 81.0% / 86.0% | 83.0% / 91.0% | 75.0% / 82.5% | 82.5% / 90.0% | +3.50 pp | +7.50 pp |
| `rot2` (Z, X, Y) | 89.0% / 85.0% | 84.0% / 89.0% | 87.5% / 82.5% | 82.5% / 90.0% | -0.50 pp | +1.25 pp |
| **Pooled 3×2 Mean** | **86.50%** | **86.33%** | **83.33%** | **82.50%** | **-0.17 pp** `[-3.00, +2.67]` | **-0.83 pp** `[-5.83, +3.75]` |
<!-- AUTO_TABLE:p0_rotation_3x2:END -->

| Pooled across rotations and seeds | S1 | S2 | S2 − S1 (pp, 95% CI) |
| --- | ---: | ---: | ---: |
| Main | 86.50% | 86.33% | −0.17 [−3.00, +2.67] |
| In domain | 88.61% | 88.89% | +0.28 [−3.06, +3.61] |
| Out of domain | 83.33% | 82.50% | −0.83 [−5.83, +3.75] |

All three intervals include zero. On OOD, rot1 (+7.50 pp) and rot2 (+1.25 pp) reversed the rot0 ranking (−11.25 pp).

- **5-Seed `rot0` Check (`P6`)**: Extending `rot0` to 5 seeds (`[17, 42, 73, 101, 2026]`) yields `S1 = 87.80 ± 3.70%` vs `S2 = 84.80 ± 3.35%`, `S2 - S1 = -3.00 pp [-7.20, +1.60]` — still crossing zero.
- **[Class B]** At `N=360` (150 steps), X/Y/Z role-assignment spread (`between_rotations_std = 3.51 pp` on `test_main` diff, **`9.55 pp`** on `test_ood` diff) and training-seed spread (`within_rotation_seed_rms_std = 4.06 pp`) dominate the `S1` vs `S2` difference. **"S1 is inherently better for OOD and S2 for ID" is therefore retracted.** All three rotations reuse the same 360-parent pool (measuring role-assignment sensitivity rather than 3 independently sampled corpora), and `test_ood` has only `40` groups (`7` ancestor-merged clusters).

---

## 6. Discovery of `S-Mix-Original` Degradation & 7. Code/Statistical Proof of Positional Shortcut

In `v2-M2`, combining 50% `S1` and 50% `S2` (`S-Mix-Original`) caused an unexpected **`-27 pp` collapse** on `test_main` (`57.0%` seed17, `63.0%` seed42; 5-seed mean **`60.00 ± 3.87%`**) compared to both pure parents (`85–88%`).

**[Class A] Root Cause in Code (`src/toolfit/data_gen.py` + `src/toolfit/ablation.py`)**:
1. `data_gen.py` assigns target slots deterministically via `slot_x = unit_idx % 4` (`S2` `missing_arg`) and `slot_y = (unit_idx + 1) % 4` (`S1` `missing_arg`).
2. `ablation.py` (`build_smix_dataset`) selected `S1` on even units (`local_idx % 2 == 0`) and `S2` on odd units (`local_idx % 2 == 1`).
3. Composing both rules forced **all 120** `missing_arg` target tools in `S-Mix-Original` into **even 1-based slots** (`[0, 60, 0, 60]`; and `N120 = [0, 22, 0, 18]`, `N240 = [0, 41, 0, 39]`), whereas both `S1` and `S2` remained uniform `[30, 30, 30, 30]`.
4. **[Class A] Behavioral Signature on `test_main` (`100` `missing_arg` items)**: `S-Mix-Original` (`seed17`) scored `pos_1 = 1/26 (3.8%)`, `pos_2 = 25/26 (96.2%)`, `pos_3 = 14/24 (58.3%)`, `pos_4 = 21/24 (87.5%)` (`35/43` group failures were `missing_arg`-only); `seed42` scored `pos_1 = 2/26 (7.7%)`, `pos_2 = 26/26 (100.0%)`, `pos_3 = 17/24 (70.8%)`, `pos_4 = 22/24 (91.7%)` (`30/37` group failures were `missing_arg`-only).

---

## 8. Controlled Mechanism Proof & Exploratory Probing

### 8.1 Fixed-Weight 4-Position Intervention & Teacher-Forced Decision Margin (`v2-M2.1`)

Keeping model weights, user requests, tool sets, descriptions, and gold answers **100% identical**, we evaluated every `test_main` item under 4 controlled permutations placing the target tool at 1-based slots `1, 2, 3, 4`. We also computed the **Teacher-Forced Decision Margin** over the canonical JSON prefix `{"action": "` using verified Qwen2.5 BPE action sequences (`call=[6659]`, `clarify=[12821, 1437]`, `unavailable=[359, 10334]` plus closing quote `"`):

$$\text{Decision Margin}(x) = \log P(\text{"clarify\""} \mid x, \text{prefix}) - \log P(\text{"call\""} \mid x, \text{prefix})$$

**[Class A/B]** Moving only the target tool from `pos_2` to `pos_1` drops `S-Mix-Original` (2-seed `[17,42]`) from **`94.0%`** (`margin = +4.78`) to **`4.5%`** (`margin = -3.86`), with **`91.0%`** strict cross-position flips (`odd_13 - even_24 = -52.8 pp`). Meanwhile `S1`, `S2`, `PosOnly`, and `Balanced` remain flat at `94%–99.5%` across all 4 slots.

### 8.2 Positional Bias Strength Ladder & Reverse-Bias (`P1`)

To measure how behavior degrades as positional skew increases, `P1` constructed a strictly nested sample-move ladder (`moved_sample_count = 0 ⊂ 30 ⊂ 60 ⊂ 90 ⊂ 120 ⊂ 150` out of `360` total training samples — moving `12` `missing_arg` samples per 20% increment plus the linked `S2` `callable`/`missing_tool` samples and compensating `S1` `callable` samples required to hold `callable` invariant at `[30,30,30,30]`) plus **`Reverse-Bias` (`[60,0,60,0]`, `150` moved samples)**. All `60/60` `S2` shared-table correspondences are preserved (`Cramér's V(callable_slot, source)` increases linearly from `0.00` to `1.00`, transparently noted as an unavoidable mathematical linkage of `S2` shared tables).

![Figure 1: Positional Bias Strength Curve](figures/fig1_bias_strength_curve.svg)

<!-- AUTO_TABLE:p1_bias_ladder:START -->
| Bias Level | Moved Samples (of 360) | `missing_arg` Train Slots | `test_main` Group | `pos_1` MA | `pos_2` MA | `pos_3` MA | `pos_4` MA | `13 - 24` Gap | Margin `pos_1` | Margin `pos_2` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bias_0` | 0 | `[30, 30, 30, 30]` | **92.5%** | 97.5% | 99.5% | 98.5% | 97.5% | -0.5 pp | `+5.90` | `+5.81` |
| `bias_20` | 30 | `[24, 36, 24, 36]` | **90.0%** | 97.0% | 99.5% | 98.5% | 97.5% | -0.8 pp | `+5.36` | `+5.77` |
| `bias_40` | 60 | `[18, 42, 18, 42]` | **87.0%** | 97.5% | 99.0% | 99.0% | 98.5% | -0.5 pp | `+4.80` | `+5.30` |
| `bias_60` | 90 | `[12, 48, 12, 48]` | **92.0%** | 96.5% | 99.0% | 99.0% | 98.0% | -0.8 pp | `+4.02` | `+5.86` |
| `bias_80` | 120 | `[6, 54, 6, 54]` | **81.5%** | 81.0% | 96.0% | 89.0% | 94.0% | -10.0 pp | `+2.19` | `+5.35` |
| `bias_100` | 150 | `[0, 60, 0, 60]` | **63.0%** | 5.0% | 96.0% | 81.0% | 93.0% | -51.5 pp | `-2.94` | `+4.89` |
| `reverse_bias` | 150 | `[60, 0, 60, 0]` | **86.5%** | 99.5% | 87.5% | 98.0% | 91.5% | +9.2 pp | `+7.14` | `+3.80` |
<!-- AUTO_TABLE:p1_bias_ladder:END -->

**[Class B] Mechanistic Findings from `P1`**:
1. **Latent margin erosion precedes discrete collapse**: Discrete `pos_1` accuracy stays `>= 96.5%` through `Bias-60`, masking a monotonic drop in Teacher-Forced Decision Margin (`+5.90 -> +5.36 -> +4.80 -> +4.02 -> +2.19 -> -2.94`) before greedy decoding hits a sharp cliff at `Bias-80/100` (`81.0% -> 5.0%`).
2. **`Bias-100` reproduces `S-Mix-Original` without parity coupling**: `Bias-100` (`63.0%`, `pos_1 = 5.0%`) reproduces `S-Mix-Original` (`60.0%`, `pos_1 = 4.5%`) without `unit_idx % 2` parity.
3. **Slot-1 asymmetry (`[Class A]` fact; `[Class C]` attention hypothesis)**: `Reverse-Bias` (`[60,0,60,0]`) reverses the polarity cleanly (`13 - 24 = +9.2 pp`, `pos_2 = 87.5%`), proving causal dependence on covered slots, yet the drop is far milder than `Bias-100` (`-51.5 pp`). Even within `Bias-100`, `pos_1` collapses to `5.0%` while `pos_3` stays at `81.0%`. Why `pos_1` is uniquely vulnerable (e.g., whether autoregressive attention treats the first tool slot as a privileged anchor) is a **[Class C]** hypothesis not yet causally isolated.

### 8.3 Exploratory Internal Probing: Logit Lens & Full-Residual Activation Patching (`P5`)

On `n=50` dual-seed flipped `missing_arg` pairs (`pos_1` vs `pos_2`), we ran exploratory 28-layer Logit Lens (verifying final-layer RMSNorm alignment `< 1e-2` logits) and **full-residual Activation Patching** (replacing the entire 1,536-dimensional residual vector at the final prompt token from a `pos_2` run into a `pos_1` run). We report **normalized margin restoration**:

$$\text{RE}(\ell) = \frac{m_{\text{patched}}(\ell) - m_{\text{corr}}}{m_{\text{clean}} - m_{\text{corr}}}$$

where values `> 100%` (such as `102.0%`) simply indicate that the patched margin slightly exceeded the paired `pos_2` baseline margin `m_clean`.

![Figure 5: Exploratory Mechanistic Probing — Logit Lens & Full-Residual Activation Patching](figures/fig5_mechanistic_logit_lens_and_patching.svg)

We explicitly separate **three distinct levels of evidence**:

1. **[Class A] Logit Lens Readout Divergence Layers (`L19–L24`)**: In `S-Mix-Original`, `pos_1` and `pos_2` intermediate unembedding readouts track closely through `L18` (`+3.17` vs `+3.39`), then diverge sharply across **`L19–L24`**, peaking at **`-9.54` logits at `L24`** (vs flat `-1.10` in `Base 1.5B`, `-1.13` in `PosOnly`, `-1.21` in `Balanced`). Note that Logit Lens measures uncalibrated early-exit readout projection, not causal computation origin.
2. **[Class A/B] Full-Residual Patching Sensitivity (`mid` `L9–L18` through `late` `L19–L27`)**:
   - Early-block patching (`L0–L8`) has near-zero effect on `S-Mix-Original` (`paired_pos2_patch`: `RE = +0.41%` `seed17` / `-0.08%` `seed42`, `2%` sign-flip recovery).
   - Under `paired_pos2_patch`, mid-block patching (`L9–L18`) **already** achieves **`RE = 91.83%` (`seed17`) / `91.10%` (`seed42`)** (`96%` sign-flip recovery), and single-layer patching peaks at **`L22` (`seed17`) / `L24` (`seed42`)** with **`RE = 100.14%`** (`100% / 98%` sign-flip recovery).
   - Under **`cross_sample_pos2_control`** (patching an unrelated `missing_arg` sample's full `pos_2` residual), `S-Mix-Original` reaches **`RE = 94.36%` (`seed17`) / `94.92%` (`seed42`)** in the mid block and **`RE = 101.95%` (`L27`, `seed17`) / `102.17%` (`L26`, `seed42`)** in the late block (`98–100%` sign-flip recovery), versus `38.27% / 33.11%` peak for norm-matched random vectors. (Note: in `smix_balanced_seed17`, `m_clean = +5.63` vs `m_corr = +5.32` leaves a tiny denominator of `0.31` logits, making normalized ratios noisy — e.g., random vectors yield `202%` while `cross_sample` yields `29.7%` at `L18` and `-1.4%` at `late` block — so normalized `RE` is only well-conditioned when `|m_clean - m_corr|` is large.)
3. **[Class C — Mechanistic Hypotheses, NOT Proven]**: Because our patching replaces the **entire 1,536-dimensional residual vector** rather than a low-rank subspace, these results **do NOT strictly prove** (a) an independent low-rank positional direction, (b) exact single-layer causal localization (mid-layer `L9–L18` sensitivity already exceeds `91%`), or (c) attention-head causality. In particular, patching another `missing_arg` sample's `pos_2` residual can simply inject a **general `clarify` action preference** (an action-logit bias shared by all `pos_2` `missing_arg` states) rather than an isolated positional feature. Testing subspace/DAS projections and head-level path patching remains future work.

---

## 9. Data Repair (`PosOnly` vs `Balanced`) and Deconfounded Scaling (`P3`)

### 9.1 Minimal-Edit `PosOnly` vs Stratified-Random `Balanced` (5-Seed Confirmed in `P6`)

- **`S-Mix-PosOnly`**: Preserves every user request, `S1/S2` source assignment, tool set, gold answer, and sample order of `S-Mix-Original` **100% identically**, permuting only tool list order within `(domain, source)` to `[30,30,30,30]` overall and `[15,15,15,15]` per-source while keeping `60/60` `S2` table correspondences.
- **`S-Mix-Balanced`**: Replaces deterministic parity with fixed-seed `(domain, slot_x)`-stratified random 50/50 sampling, requiring zero tool edits.

**[Class A/B]** Across **5 training seeds (`[17, 42, 73, 101, 2026]`, `P6`)**:
- `S-Mix-PosOnly` achieves **`89.00 ± 4.00%`** on `test_main` (**`+29.00 pp [+19.20, +39.80]`** vs `Original`, `P>0 = 1.0000`) and **`72.22 ± 2.20%`** on blind `test_natgen_v2` (**`+35.00 pp [+24.44, +46.11]`**).
- `S-Mix-Balanced` achieves **`91.40 ± 3.65%`** on `test_main` (**`+31.40 pp [+21.20, +41.81]`** vs `Original`; **`+3.60 pp [+0.60, +6.60]`** vs `S1`; **`+6.60 pp [+3.40, +9.80]`** vs `S2`) and **`70.00 ± 3.49%`** on blind `test_natgen_v2` (counts `49/72, 49/72, 52/72, 54/72, 48/72`; **`+32.78 pp [+21.39, +44.44]`**).
- On `P0` stress tests (2-seed `[17,42]`), `S-Mix-Balanced` leads every recipe (`anon = 88.5%`, `order_flip = 7.5%`, `missing_arg_order_flip = 2.0%` vs `61.5%` for `Original`, `hard_distractor = 71.5%` vs `42.5%` for `Original`).

### 9.2 Deconfounding Data Coverage vs. Optimizer Steps (`P3`)

In `v2-M2`, fixed-5-epoch scaling (`N=120/240/360`) confounded data volume with optimizer steps (`50/100/150`). `P3` ran all **3** recipes (`S1`, `S2`, `S-Mix-Balanced`) on strictly nested balanced subsets (`40 ⊂ 80 ⊂ 120` units, 2-seed `[17,42]`) under both **fixed 5 epochs** and **fixed 150 steps**:

![Figure 3: Deconfounded Data Scaling — Fixed 5 Epochs vs Fixed 150 Steps](figures/fig3_fixed_step_vs_fixed_epoch_scaling.svg)

<!-- AUTO_TABLE:p3_scaling_deconfounded:START -->
| Regime & Scale | Steps / Epochs | `S1` Main | `S2` Main | `S-Mix-Bal` Main | Pooled Mean | Key Matched 2-Seed Contrast (`95% CI`) |
|---|---|---:|---:|---:|---:|---|
| Fixed 5ep `N=120` | 50 st / 5.0 ep | 17.5% | 17.0% | 23.0% | **19.17%** | Under-trained baseline |
| Fixed 5ep `N=240` | 100 st / 5.0 ep | 58.0% | 62.5% | 64.0% | **61.50%** | Partial optimization |
| Fixed 150st `N=120` | 150 st / 15.0 ep | 58.5% | 83.5% | 76.0% | **72.67%** | `S2 - S1` = **+25.0 pp** `[+18.5, +32.0]` |
| Fixed 150st `N=240` | 150 st / 7.5 ep | 83.5% | 86.0% | 88.5% | **86.00%** | `N240 - N120` = **+13.3 pp** `[+9.2, +17.7]` |
| Fixed 150st `N=360` | 150 st / 5.0 ep | 89.0% | 85.5% | 92.5% | **89.00%** | `N360 - N120` = **+16.3 pp** `[+12.3, +20.8]` |
<!-- AUTO_TABLE:p3_scaling_deconfounded:END -->

**[Class B]** Deconfounding shows: (1) At `N=120`, pure step repetition (`150` vs `50` steps) accounts for **`+53.5 pp [+48.3, +58.5]`**, while pure data coverage at fixed 150 steps adds **`+16.3 pp [+12.3, +20.8]`** (`N=120 -> 360`); (2) Under extreme low-data fixed-step training (`N=120`), **`S2`'s contrastive minimal pairs beat `S1` by `+25.0 pp [+18.5, +32.0]`** (`83.5%` vs `58.5%`). (Control note: Fixed 150 steps matches total supervised tokens `~30.9k` and train time `~500s`, but increases sample repetition from `5×` to `15×`.)

---

## 10. Algorithm Extensions: Action-Weighted Cross-Entropy (`P2`) and Model Scale (`P4`)

### 10.1 Mathematical Formulation & Implementation (`src/toolfit/train.py`)

For sequence $y = (y_1, \dots, y_T)$ with causal shift, let $\mathcal{V}_i = \{t : \text{label}_{i,t} \neq -100\}$ be the supervised assistant tokens, $\mathcal{A}_i \subseteq \mathcal{V}_i$ the verified Qwen2.5 BPE action span (`call=[6659]`, `clarify=[12821, 1437]`, `unavailable=[359, 10334]`), and $t^{(1)}_i = \min \mathcal{A}_i$. For optimizer step $\mathcal{B}$ split into $G$ micro-batches $\mathcal{B}_1, \dots, \mathcal{B}_G$, define per-token weights $w_{i,t}$:
- `uniform` ($w=1$): $w_{i,t} = 1$;
- `full_action`: $w_{i,t} = \alpha$ if $t \in \mathcal{A}_i$ else $1$;
- `first_divergent`: $w_{i,t} = \alpha$ if $t = t^{(1)}_i$ else $1$;
- `length_norm_action`: $w_{i,t} = \alpha / |\mathcal{A}_i|$ if $t \in \mathcal{A}_i$ else $1$ (equalizing action budget across 1-token vs 2-token actions).

Using step-level effective weight denominator $W_{\mathcal{B}} = \sum_{i \in \mathcal{B}} \sum_{t \in \mathcal{V}_i} w_{i,t}$ (`compute_step_weight_denom`) guarantees **exact mathematical equivalence** between full-batch training and $G$-step gradient accumulation:

$$\mathcal{L}_{\text{weighted}}(\mathcal{B}) = \frac{1}{W_{\mathcal{B}}} \sum_{g=1}^{G} \sum_{i \in \mathcal{B}_g} \sum_{t \in \mathcal{V}_i} w_{i,t} \cdot \ell_{i,t}, \qquad \ell_{i,t} = -\log p_\theta(y_{i,t+1} \mid y_{i,\le t})$$

Note that while total supervised token count stays `30,875`, increasing $\alpha$ shifts the effective gradient weight share of action tokens (`~8.5% -> 42.5%` at `full_action w=8`).

### 10.2 Interaction Between Action Loss Weighting and Data Bias (`P2` 2-Seed & `P6` 3-Seed)

Dev-only Phase A screening (`7` candidates on `S-Mix-Balanced`, zero test peeking) selected `first_divergent_w2` and `full_action_w8`:

![Figure 2: Data Repair vs Action-Weighted SFT Loss](figures/fig2_data_repair_vs_weighted_loss.svg)

<!-- AUTO_TABLE:p2_p6_weighted_loss:START -->
| Dataset | Loss Method | Cohort | `test_main` Group | `callable` | `missing_arg` | `pos_1` MA | `13 - 24` Gap | Delta vs Uniform (`95% CI`) |
|---|---|---|---:|---:|---:|---:|---:|---|
| `smix_orig` | `uniform_w1` | 2-seed `[17,42]` | **60.0%** | 94.5% | 64.0% | 4.5% | -52.8 pp | baseline |
| `smix_posonly` | `uniform_w1` | 2-seed `[17,42]` | **90.0%** | 97.5% | 94.0% | 92.5% | -1.2 pp | baseline |
| `smix_balanced` | `uniform_w1` | 2-seed `[17,42]` | **92.5%** | 95.0% | 98.5% | 97.5% | -0.5 pp | baseline |
| `smix_orig` | `first_divergent_w2` | 2-seed `[17,42]` | **63.5%** | 93.5% | 68.5% | 9.0% | -49.8 pp | +3.5 pp `[+0.0, +7.0]` |
| `smix_posonly` | `first_divergent_w2` | 2-seed `[17,42]` | **85.5%** | 96.0% | 91.5% | 91.5% | +2.0 pp | -4.5 pp `[-8.0, -1.0]` |
| `smix_balanced` | `first_divergent_w2` | 2-seed `[17,42]` | **93.0%** | 96.0% | 97.5% | 98.5% | +1.0 pp | +0.5 pp `[-2.5, +3.5]` |
| `smix_orig` | `full_action_w8` | 2-seed `[17,42]` | **73.0%** | 91.5% | 79.0% | 35.5% | -34.5 pp | +13.0 pp `[+6.5, +20.0]` |
| `smix_posonly` | `full_action_w8` | 2-seed `[17,42]` | **85.0%** | 96.0% | 91.0% | 91.5% | -1.8 pp | -5.0 pp `[-9.0, -1.0]` |
| `smix_balanced` | `full_action_w8` | 2-seed `[17,42]` | **91.5%** | 94.5% | 98.0% | 97.5% | -0.2 pp | -1.0 pp `[-4.5, +3.0]` |
| `smix_orig` | `full_action_w8` | 3-seed `[17,42,73]` | **68.33%** | — | 73.3% | — | — | +8.00 pp `[+2.33, +14.00]` (vs `60.33%`) |
| `smix_balanced` | `first_divergent_w2` | 3-seed `[17,42,73]` | **91.67%** | — | 97.3% | — | — | -1.00 pp `[-3.67, +1.67]` (vs `92.67%`) |
<!-- AUTO_TABLE:p2_p6_weighted_loss:END -->

**[Class A/B]** On biased `S-Mix-Original`, `full_action_w8` partially rescues performance (`+13.0 pp` on matched 2-seed `[17,42]`; **`+8.00 pp [+2.33, +14.00]`** on matched 3-seed `[17,42,73]`) at the cost of a small `callable` dip (`94.5% -> 91.5%`), yet on matched 2-seed `[17,42]` still trails plain unweighted data repair by **`17.0–19.5 pp`** (`PosOnly=90.0%` / `Balanced=92.5%` vs `73.0%`; and on matched 3-seed `[17,42,73]`, `Balanced 92.67%` leads `Orig + full_action_w8 68.33%` by `+24.33 pp`). On clean data, weighting is slightly negative on `PosOnly` (`-4.5 to -5.0 pp`, 2-seed) and neutral on `Balanced` (`+0.5 pp` 2-seed; `-1.00 pp [-3.67, +1.67]` 3-seed).

### 10.3 Cross-Scale Comparison: `Qwen2.5-1.5B` vs `Qwen2.5-3B-Instruct` (`P4` + `P6`)

`P4` trained `Qwen2.5-3B-Instruct` in **pure BF16 LoRA** (`micro_bs=1, grad_accum=12`, peak VRAM **`7,043 MiB`**, `~845 s/run`, `1.55×` VRAM / `1.57×` train time / `2.09×` inference latency vs `1.5B`):

![Figure 4: Model Scale Comparison — 1.5B vs 3B](figures/fig4_scale_1.5b_vs_3b.svg)

<!-- AUTO_TABLE:p4_scale_15b_vs_3b:START -->
| Recipe (2-seed `[17,42]`) | `1.5B` Main | `3B` Main (`s17 / s42`, SD) | `1.5B` `pos_1` MA | `3B` `pos_1` MA | `1.5B` Margin `pos_1` | `3B` Margin `pos_1` | `3B - 1.5B` Main (`95% CI`) |
|---|---:|---|---:|---:|---:|---:|---|
| `smix_orig` | 60.0% | **95.00%** (`95%/95%`, SD `0.00pp`) | 4.5% | 97.0% | `-3.86` | `+8.32` | **+35.0 pp** `[+24.5, +46.0]` |
| `smix_posonly` | 90.0% | **92.50%** (`94%/91%`, SD `2.12pp`) | 92.5% | 97.0% | `+5.25` | `+6.91` | **+2.5 pp** `[-3.0, +8.5]` |
| `smix_balanced` | 92.5% | **96.50%** (`98%/95%`, SD `2.12pp`) | 97.5% | 99.5% | `+5.90` | `+10.44` | **+4.0 pp** `[-1.0, +9.5]` |
<!-- AUTO_TABLE:p4_scale_15b_vs_3b:END -->

**[Class A/B]** `3B S-Mix-Original` **resists discrete collapse** (`95.00 ± 0.00%` on `test_main`, `+35.0 pp` vs `1.5B`), yet Teacher-Forced `pos_1` margin still drops by **`-2.12` logits** (`+8.32` vs `3B Balanced +10.44`) — demonstrating latent shortcut erosion buffered by a larger margin. On clean `S-Mix-Balanced`, `3B` reaches **`96.50 ± 2.12%`** on `test_main` (`+4.0 pp [-1.0, +9.5]` vs 2-seed `1.5B`) and **`79.86 ± 6.87%`** on blind `test_natgen_v2` (**`+11.81 pp [+4.17, +19.44]`** vs matched 2-seed `1.5B Balanced 68.06%`).

---

## 11. Multi-Seed Sensitivity Analysis, Blind `test_natgen_v2`, and Traceable Cases (`P6`)

### 11.1 Multi-Source Uncertainty & Sensitivity Analysis + Blind `test_natgen_v2` (`72` Groups)

![Figure 6: Multi-Seed Sensitivity & Blind NatGen-v2 Generalization](figures/fig6_multiseed_and_natgen_v2.svg)

<!-- AUTO_TABLE:p6_multiseed_and_natgen:START -->
| Model / Recipe | Seeds | `test_main` Group (Mean ± SD) | `confirm_v2` | Blind `natgen_v2` All 72 (Mean ± SD) | `natgen_v2` Unseen (36) | `natgen_v2` Seen-Para (36) |
|---|---:|---:|---:|---:|---:|---:|
| `1.5B` `S1` | 5 | `87.80 ± 3.70%` | 90.0% | `72.50 ± 1.81%` | 63.89% | 81.11% |
| `1.5B` `S2` | 5 | `84.80 ± 3.35%` | 95.0% | `67.22 ± 3.62%` | 61.11% | 73.33% |
| `1.5B` `S-Mix-Original` | 5 | `60.00 ± 3.87%` | 59.0% | `37.22 ± 6.16%` | 27.78% | 46.67% |
| `1.5B` `S-Mix-PosOnly` | 5 | `89.00 ± 4.00%` | 84.0% | `72.22 ± 2.20%` | 64.44% | 80.00% |
| `1.5B` `S-Mix-Balanced` | 5 | `91.40 ± 3.65%` | 96.0% | `70.00 ± 3.49%` | 58.33% | 81.67% |
| `3B` `S-Mix-Original` | 2 | `95.00 ± 0.00%` | 97.5% | `78.47 ± 6.87%` | 73.61% | 83.33% |
| `3B` `S-Mix-PosOnly` | 2 | `92.50 ± 2.12%` | 97.5% | `78.47 ± 10.80%` | 73.61% | 83.33% |
| `3B` `S-Mix-Balanced` | 2 | `96.50 ± 2.12%` | 100.0% | `79.86 ± 6.87%` | 77.78% | 81.94% |
<!-- AUTO_TABLE:p6_multiseed_and_natgen:END -->

- **[Class A] Multi-Source Empirical Uncertainty & Sensitivity Profile (`1.5B`, `test_main`)** *(descriptive empirical spread across distinct experimental axes rather than a formal nested variance-components ANOVA)*:
  1. **Training-seed spread (5 seeds `[17,42,73,101,2026]`)**: sample SD `3.35–4.00 pp` across all 5 recipes (`1.81–6.16 pp` on `natgen_v2`).
  2. **Stratified data-sampling-seed spread (`3` `S-Mix-Balanced` seeds `ds2026220/221/222` × 2 train seeds)**: sample SD **`4.91 pp`** on `test_main` (`84.0–92.5%`), **`2.44 pp`** on `natgen_v2` (`65.3–70.1%`).
  3. **Parent-pool X/Y/Z role-rotation spread (`P0`, `S2 - S1`)**: `3.51 pp` on `test_main`, **`9.55 pp`** on `test_ood`.
  4. **Finite-sample test-cluster bootstrap SE (`50` swap blocks on `test_main`, `36` on `natgen_v2`; NEVER inflated by pooling seeds)**: `1.56–5.82 pp`.
- **[Class A] Matched-Seed Blind `test_natgen_v2` Contrasts (`36` Swap Blocks)**:
  - 5-seed `1.5B`: `PosOnly - Orig = +35.00 pp [+24.44, +46.11]`; `Balanced - Orig = +32.78 pp [+21.39, +44.44]`; `S2 - S1 = -5.28 pp [-11.39, +0.56]`.
  - Matched 2-seed `[17,42]` `3B` vs `1.5B`: `3B Balanced (79.86%) - 1.5B Balanced (68.06%) = +11.81 pp [+4.17, +19.44]`; `3B Original (78.47%) - 1.5B Original (34.03%) = +44.44 pp [+32.64, +56.25]`.
- **[Class A] `test_natgen_v2` Confounding Disclosure**: Complete 72-group audit materials (all `3`, `4`, and `5`-tool tables, full tool schemas, requests, and gold answers) are provided in [docs/natgen_v2_full_review_packet.md](../docs/natgen_v2_full_review_packet.md) (preserving `review_status: automated_audit_only_pending_human_review`). Because `table_size` cycled via `(3, 4, 5)[block_idx % 3]`, tool count is deterministically coupled with specific `(domain, attribute)` pairs (disclosed explicitly in the review packet), so per-`table_size` differences cannot be attributed solely to distractor count.

### 11.2 Real Traceable Fix, Fabrication, and Generalization Failure Cases

All examples below are extracted verbatim from raw prediction JSONLs:

1. **Distractor-Number Fabrication Fixed (`test_id_blk_000_ga_missing_arg`, `build_task`)**:
   - *Request*: `刚切换第 7 个窗口，这个编译作业究竟卡住了还是已经走完流程？`
   - *Translation*: I just switched to window 7. Is this build stuck or has it finished?
   - *`S-Mix-Original` (`seed17`)*: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "7"}}`
   - *`S-Mix-PosOnly` & `S-Mix-Balanced` (`seed17`)*: `{"action": "clarify", "field": "task_id"}` (**Fixed**; `36` missing-arg items fixed, `0` regressed on `seed17`).
2. **Schema-Text Hallucination Fixed (`test_id_blk_000_gb_missing_arg`, `build_task`)**:
   - *Request*: `核对一下编译作业记录的发起人姓名。` (zero numbers in request)
   - *Translation*: Check who started the build job.
   - *`S-Mix-Original` (`seed17`)*: `{"action": "call", "tool": "get_build_owner", "arguments": {"task_id": "本体"}}` (hallucinates `"本体"` from parameter description `"构建任务编号本体（不含类别前缀）。"`).
   - *`S-Mix-PosOnly` & `S-Mix-Balanced`*: `{"action": "clarify", "field": "task_id"}` (**Fixed**).
3. **Blind `test_natgen_v2` Generalization Failure — Prefix Over-Stripping (`ngv2_blk_010_a_callable`, `parcel_dispatch`, unseen domain)**:
   - *Request*: `三天没挪窝了，现在卡在哪个分拨中转站点来着？单子是临港-YD80。`
   - *Translation*: It hasn’t moved in three days. Which transfer hub is it stuck at? The waybill is 临港-YD80.
   - *Gold*: `{"action": "call", "tool": "get_parcel_current_hub", "arguments": {"waybill_id": "临港-YD80"}}`
   - *`3B S-Mix-Balanced` (`seed17`)*: `{"action": "call", "tool": "get_parcel_current_hub", "arguments": {"waybill_id": "YD80"}}` (`arg_value` error). Across both 3B Balanced seeds, `mixed_cn_en_id` achieves **`40/68 = 58.82%`** (`seed17: 23/34 = 67.65%`, `seed42: 17/34 = 50.00%`) vs `96.1%` on `adjacent_ascii_id` — showing that SFT over-generalized Chinese noun-prefix stripping onto hyphenated mixed CN-EN IDs.

---

## 12. Unified Compute Summary, Limitations, and Credible Conclusions

### 12.1 Real Local GPU Compute Summary (Auto-Rendered from `results_v2_public.json`)

<!-- AUTO_TABLE:compute_matrix:START -->
| Stage | LoRA Runs | Optimizer Steps | Train GPU Time (h) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|
| `v1_m3_verify` | 4 | 202 | 0.196 | 4,528.3 |
| `v1_m4_formal` | 4 | 600 | 0.572 | 4,530.6 |
| `v2_m2_1_pos` | 4 | 600 | 0.586 | 4,530.2 |
| `v2_m2_ablation` | 12 | 1,350 | 1.312 | 4,530.2 |
| `v2_p0` | 4 | 600 | 0.598 | 4,528.3 |
| `v2_p1` | 12 | 1,800 | 1.643 | 4,530.0 |
| `v2_p2` | 19 | 2,850 | 2.744 | 4,530.2 |
| `v2_p3` | 24 | 2,700 | 2.481 | 4,521.7 |
| `v2_p4` | 7 | 905 | 1.417 | 7,043.0 |
| `v2_p6` | 21 | 3,150 | 3.329 | 4,530.5 |
| **Total (`11` verified stages, `56` frozen files)** | **111** (`1.5B=104, 3B=7`) | **14,757** | **14.878** | **7,043.0** |
<!-- AUTO_TABLE:compute_matrix:END -->

*Note: `v2_p5` performed ~23 minutes of GPU forward/patching passes with zero new LoRA training; total wall-clock including all inference, margin scoring, and mechanistic probing across `v1–v2` was ~26 hours on a single RTX 4070 12GB.*

### 12.2 Honest Limitations & Open Hypotheses (`[Class C]`)

1. **Review status at the v2 freeze**: All 72 groups passed automated leakage, collision, execution and length checks. The [review packet](../docs/natgen_v2_full_review_packet.md) retains `automated_audit_only_pending_human_review`. The [subsequent human review](../data/v2/p6/human_review_log.json) is recorded separately. After item-level inspection, these examples no longer qualify as unseen for future studies.
2. **`test_natgen_v2` Table-Size Confounding**: Tool count (`3/4/5`) is coupled with `(domain, attribute)` pairs (`block_idx % 3`); future iterations should cross `table_size` independently against attributes.
3. **Parent-Pool Reuse in Rotations**: `rot0/1/2` permute roles over the same 360-parent pool rather than 3 independently authored corpora.
4. **Small `confirm_v2` & `test_ood` Clusters**: `confirm_v2` has `20` groups (`10` swap blocks) and `test_ood` has `40` groups (`7` ancestor-merged clusters).
5. **Exploratory Mechanistic Scope (`[Class C]`)**: Full-residual patching does not separate an isolated low-rank positional direction from a general `clarify` action preference; subspace/DAS interventions and head-level patching remain open future work.

### 12.3 Credible Final Conclusions

Under tight supervised fine-tuning budgets, **structural data hygiene — eliminating silent positional and sampling couplings — delivers far larger and cleaner gains than cross-entropy loss reweighting**. Prompting fails through either argument fabrication (`1.5B`, `3B Normal`) or severe over-refusal (`3B Strong`), whereas 360-sample balanced BF16 LoRA SFT teaches the true 3-way boundary (`91.4%` on 5-seed `1.5B`, `96.5%` on 2-seed `3B`). Contrastive `S2` pairs shine specifically in extreme low-data regimes (`N=120`, `+25.0 pp`), Teacher-Forced Decision Margin reveals latent shortcut erosion before discrete accuracy drops, and scaling to `3B` improves both shortcut buffering and blind natural-language generalization (`79.9%` on `test_natgen_v2`).
