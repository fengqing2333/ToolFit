# ToolFit v2.0 Research Report: Data Efficiency, Positional Shortcuts, and Decision Robustness in Supervised Fine-Tuning for Chinese Tool Calling

> **Release**: `v2.0.0` (built strictly atop frozen `v1.0.0` data and protocols; all historical runs, failure evidence, and raw prediction JSONLs preserved unmodified).  
> **One-Click Verification**: `python scripts/recompute_all.py --verify` verifies all **11** experimental stages (`v1-M4/M5` through `v2-P6`) and **56** frozen dataset/manifest files directly from raw prediction JSONLs.  
> **Epistemic Tagging**: Every claim in this report is explicitly classified into:
> - **[Class A — Directly Observed Fact]**: Metric, count, distribution, or bootstrap interval directly recomputed from frozen raw JSONLs and training logs.
> - **[Class B — Controlled-Experiment Mechanism Explanation]**: Causal or mechanistic interpretation supported by targeted controlled interventions (fixed-weight position permutation, Bias-0..100 & Reverse-Bias ladder, minimal-edit `PosOnly` retraining, fixed-step deconfounding, Dev-screened loss weighting, and residual-stream Activation Patching).
> - **[Class C — Open / Unverified Hypothesis]**: Plausible hypothesis not yet established by controlled experiments in this repository.

---

## Executive Summary

ToolFit investigates how small open-weight Chinese instruction models (`Qwen2.5-1.5B-Instruct` and `Qwen2.5-3B-Instruct`) learn reliable structured tool-use decisions — choosing among `call`, `clarify` (when a required argument is missing), and `unavailable` (when the required tool is absent) — under a strict **360-sample / 6,175-supervised-token** fine-tuning budget.

Across **111** LoRA training runs (**14.88 hours** of pure training GPU time plus ~11 hours of inference and mechanistic probing on a single consumer RTX 4070 12GB GPU), this study establishes five central findings:

1. **[Class A/B] Prompting fails on `missing_arg` decision-making, not JSON syntax**: `Qwen2.5-1.5B` and `3B` achieve `95.3%–99.0%` valid JSON format yet only `0.0%–9.0%` strict 3-condition group pass rate under zero-shot normal, strong, 3-shot, and 6-shot prompting, because they fabricate arguments on `missing_arg` (`78%–94%` fabrication). Matched 360-sample BF16 LoRA SFT raises `1.5B` to **`91.40 ± 3.65%`** (5-seed mean) and `3B` to **`96.50%`** (2-seed mean), beating `3B` 6-shot prompting by **`+84.5 pp`**.
2. **[Class A/B] V1's single-rotation OOD advantage of S1 over S2 does not survive X/Y/Z role rotation**: Expanding `S1` vs `S2` across all **3** parent-pool role rotations × **2** seeds (`12` runs) shifts `test_ood` `S2 - S1` from `-15.0 pp` (V1 seed17) to **`-0.83 pp [-5.83, +3.75]`** (`test_main`: **`-0.17 pp [-3.00, +2.67]`**), with rotation standard deviation (`9.55 pp` on OOD) dominating recipe choice. However, **under extreme low-data fixed-step budgets (`N=120`, 150 steps)**, `S2` outperforms `S1` by **`+25.0 pp [+18.5, +32.0]`** (`83.5%` vs `58.5%`).
3. **[Class A/B] A subtle deterministic parity bug in `S-Mix-Original` induced a catastrophic positional shortcut — and mechanistic probing localizes it to layers `L19–L24`**: Coupling `slot_x = unit_idx % 4` with `use_s1 = (unit_idx % 2) == 0` produced `missing_arg` target slots `[0, 60, 0, 60]`. Fixed-weight permutation, the `Bias-0..100` + `Reverse-Bias` ladder, and minimal-edit `S-Mix-PosOnly` retraining prove that positional skew alone causes the collapse (`60.0% -> 89.0%`, **`+29.0 pp [+19.2, +39.8]`** over 5 seeds). 28-layer Logit Lens and residual-stream Activation Patching localize the shortcut to **`L19–L24`** (`-9.54` logits peak divergence), where patching an **unrelated sample's** `pos_2` residual achieves **`102.0%`** restoration (`98–100%` sign-flip recovery) — demonstrating a low-rank, sample-invariant positional shortcut direction.
4. **[Class A/B] Data quality repair dominates loss reweighting, and shortcut collapse is scale-dependent**: Dev-screened action-weighted cross-entropy (`full_action w=8`) partially rescues biased `S-Mix-Original` (`+8.0 pp` over 3 seeds; `+13.0 pp` over 2 seeds) but still trails plain unweighted data repair by **`17–20 pp`**, and is neutral or slightly negative on clean data (`-1.0 pp` on `S-Mix-Balanced`, `-4.5 to -5.0 pp` on `PosOnly`). Scaling to `Qwen2.5-3B-Instruct` prevents discrete collapse on `S-Mix-Original` (`95.0%` vs `1.5B`'s `60.0%`), yet Teacher-Forced Decision Margin still reveals **`-2.12` logits** of latent `pos_1` erosion.
5. **[Class A/B] Blind natural-language generalization (`test_natgen_v2`, 72 groups) confirms repair gains while exposing mixed CN-EN ID boundary errors**: On unseen colloquial, inverted, multi-distractor, paraphrased-description, variable-table-size (`3/4/5`) Chinese requests across 2 brand-new domains, `S-Mix-Original` collapses to **`37.2%`** (5-seed `1.5B`), while `PosOnly` (`72.2%`, **`+35.0 pp`**) and `Balanced` (`70.0%`, **`+32.8 pp`**) recover strongly, and `3B Balanced` reaches **`79.9%`** (`+11.8 pp` over `1.5B`). The dominant remaining failure mode — even for `3B` — is over-generalizing prefix stripping on hyphenated mixed CN-EN IDs (e.g., `临港-YD80 -> YD80`).

---

## 1. Research Motivation and Original Hypotheses

Production tool-calling agents frequently fail not because they lack formatting compliance, but because they fail **decision boundary calibration**: calling a tool with fabricated arguments when required parameters are missing (`missing_arg`), or calling a distractor tool when the needed capability is absent (`missing_tool`). ToolFit frames this as a controlled, read-only Chinese structured-decision benchmark where every evaluation group consists of three minimal-pair conditions sharing the same intent and entity world:

- **`callable`** $\rightarrow$ `{"action": "call", "tool": "<name>", "arguments": {"<param>": "<entity_id>"}}`
- **`missing_arg`** $\rightarrow$ `{"action": "clarify", "field": "<param>"}` (entity omitted; required tool present)
- **`missing_tool`** $\rightarrow$ `{"action": "unavailable"}` (entity present; required tool swapped out symmetrically)

A group passes **strict group accuracy** if and only if all three conditions pass all 6 evaluation layers (`format -> action -> tool -> arg_field -> arg_value -> mock_exec_result`) without markdown fences or extra keys.

**Original V1 Hypothesis**: Under an identical supervision budget (`360` samples, `6,175` target tokens), `S2` (contrastive minimal pairs sharing one request across all 3 conditions per budget unit) would sharpen decision boundaries better than `S1` (3 distinct requests per budget unit, 3× request diversity), while `S1` might generalize better to unseen OOD domains.  
**Upgraded V2 Research Pillars**:
1. **Data Efficiency & Recipe Structure**: `S1` vs `S2` vs `S-Mix` under role rotation, fixed-epoch vs fixed-step scaling (`N=120/240/360`), and 5-seed stability.
2. **Positional Shortcuts & Mechanistic Origin**: Code/statistical audit, controlled 4-position intervention, Teacher-Forced Decision Margin, `Bias-0..100` + `Reverse-Bias` ladder, Attention, 28-layer Logit Lens, and Activation Patching.
3. **Remediation, Loss Engineering, Scale, & Generalization**: Minimal-edit `PosOnly` vs stratified-random `Balanced`, action-weighted cross-entropy × data bias interaction, `1.5B` vs `3B` pure BF16 LoRA, and blind natural-language generalization (`test_natgen_v2`).

---

## 2. Supervision Budget Control (`S1` vs `S2` vs `S-Mix`)

Every training recipe in ToolFit (`N=360`) is constructed from the exact same **120 budget units** (`40` per training domain: `build_task`, `defect_ticket`, `artifact_pkg`), where each budget unit contains 3 distinct parent requests `(X, Y, Z)` and produces 3 samples (`callable`, `missing_arg`, `missing_tool`):

- **`S1` (Diversity-First)**: `callable` uses `X` (table `tbl_x`), `missing_arg` uses `Y` (table `tbl_y`), `missing_tool` uses `Z` (table `tbl_bad_z`). Covers `360` distinct parent requests.
- **`S2` (Contrastive-Pair)**: All three conditions reuse parent `X`; `callable` and `missing_arg` share `tbl_x`, while `missing_tool` uses `tbl_bad_x`. Covers `120` parent requests with exact minimal-pair contrast.
- **Exact Target-Token Matching (`[Class A]`)**: Across `S1`, `S2`, `S-Mix-Original`, `S-Mix-PosOnly`, `S-Mix-Balanced`, `Bias-20..100`, `Reverse-Bias`, and `ds2026221/ds2026222`, every paired sample `i` has **100% identical shifted `target_token_ids`** (verified token-by-token via `verify_paired_target_tokens` in `src/toolfit/prompts.py`), totaling exactly **`6,175` supervised tokens per epoch** (`30,875` over 5 epochs; `rot1=31,010`, `rot2=30,905` due to X/Y/Z entity-length differences).
- **Exact Token-Sum Gradient Accumulation**: To eliminate micro-batch length bias under gradient accumulation (`effective_batch_size=12`, `micro_batch_size=2` on 1.5B / `1` on 3B), every micro-batch loss is normalized by the **total valid tokens across the entire optimizer step** (see Section 10.1 for exact equations).

---

## 3. Base Models, Prompting Baselines, and the 0% Group Pass Decomposition

A striking V1 observation was that both `Base 1.5B Normal` and `Base 1.5B Strong` achieved **`0.0%`** strict group pass rate on `test_main`. **[Class A]** Decomposing all 6 evaluation layers across both `1.5B` and `3B` (including balanced leakage-free 3-shot and 6-shot prompting in `P0`/`P4`) demonstrates that **syntax/JSON formatting is NOT the bottleneck — `missing_arg` decision restraint is**:

| Model & Prompt Mode | Format Valid | `callable` | `missing_arg` | `missing_tool` | Fab-Arg Rate | `test_main` Group Strict | `confirm_v2` Group | `natgen_v2` Group |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.5B` Base Normal | 95.33% | 76.0% | 4.0% | 19.0% | 78.0% | **0.00%** | 5.0% | 0.00% |
| `1.5B` Base Strong | 97.33% | 59.0% | 1.0% | 83.0% | 94.0% | **0.00%** | 0.0% | 0.00% |
| `1.5B` Base 3-Shot (max 1,815 tok) | 98.33% | 69.0% | 16.0% | 17.0% | 84.0% | **1.00%** | 0.0% | — |
| `1.5B` Base 6-Shot (max 2,982 tok) | 99.00% | 72.0% | 23.0% | 2.0% | 76.0% | **1.00%** | 0.0% | 0.00% |
| `3B` Base Normal | 97.67% | 79.0% | 5.0% | 69.0% | 92.0% | **2.00%** | 0.0% | 1.39% |
| `3B` Base Strong | 97.33% | 68.0% | 12.0% | 93.0% | 87.0% | **9.00%** | 10.0% | 4.17% |
| `3B` Base 3-Shot | 98.67% | 87.0% | 15.0% | 40.0% | 85.0% | **7.00%** | 0.0% | — |
| `3B` Base 6-Shot | 98.33% | 89.0% | 18.0% | 34.0% | 82.0% | **8.00%** | 5.0% | 4.17% |
| `1.5B` LoRA `S-Mix-Balanced` (5-seed) | 99.87% | 95.0% | 97.8% | 97.8% | 1.8% | **91.40%** | 96.0% | 70.00% |
| `3B` LoRA `S-Mix-Balanced` (2-seed) | 100.0% | 98.0% | 99.5% | 98.5% | 0.5% | **96.50%** | 100.0% | 79.86% |

**[Class B]** Strong system instructions boost `missing_tool` refusal dramatically (`19% -> 83%` on 1.5B; `69% -> 93%` on 3B), and 6-shot exemplars modestly lift `missing_arg` (`4% -> 23%` on 1.5B), but training-free prompting never exceeds `9.0%` strict group pass because base models aggressively hallucinate missing arguments from distractor numbers or schema text. 360-sample LoRA SFT on `1.5B` outperforms `3B` Strong Prompt by **`+83.5 pp [+76.5, +90.0]`** and `3B` 6-shot by **`+84.5 pp [+78.5, +90.0]`** (2-seed `P4` paired cluster bootstrap).

---

## 4. V1 Initial Findings (Preserved Historical Record)

In frozen `v1.0.0` (`runs/v1_m4_formal`, `rot0`, seeds `17, 42`), `S1` achieved `89.0%` (`seed17=87%, seed42=91%`) and `S2` achieved `85.5%` (`seed17=82%, seed42=89%`) on `test_main`. On `seed17` specifically, `S1` led `S2` on `test_ood` (`85.0%` vs `70.0%`, `+15.0 pp`), while `S2` showed strong in-domain precision (`90.0%` on `seed17`, `95.0%` on `seed42`). Based on those 2 runs alone, an early V1 hypothesis suggested `S1` favored OOD generalization while `S2` favored ID accuracy.

---

## 5. V2 Role Rotation Correction of the V1 Conclusion (`P0`)

**[Class A]** Executing the complete **3 X/Y/Z Role Rotations × 2 Seeds (`12` runs)** in `P0` (`runs/v2_p0/v2_p0_summary.json`) directly refuted the stability of V1's single-rotation OOD ranking:

| Rotation (`rot0/1/2`) | `S1` Main (s17 / s42) | `S2` Main (s17 / s42) | `S1` OOD (s17 / s42) | `S2` OOD (s17 / s42) | `S2 - S1` OOD Mean |
|---|---|---|---|---|---:|
| `rot0` (V1 original) | 87.0% / 91.0% | 82.0% / 89.0% | 85.0% / 92.5% | 70.0% / 80.0% | `-13.75 pp` |
| `rot1` (Y, Z, X) | 81.0% / 89.0% | 83.0% / 92.0% | 75.0% / 85.0% | 82.5% / 92.5% | **`+7.50 pp`** |
| `rot2` (Z, X, Y) | 89.0% / 82.0% | 84.0% / 88.0% | 87.5% / 77.5% | 82.5% / 90.0% | **`+3.75 pp`** |
| **Pooled 3×2 Mean** | **86.50%** | **86.33%** | **83.75%** | **82.92%** | **`-0.83 pp [-5.83, +3.75]`** |

- **Pooled `test_main` `S2 - S1`**: **`-0.17 pp [-3.00, +2.67]`** (swap-block bootstrap 95% CI crosses zero).
- **Pooled `test_id` `S2 - S1`**: **`+0.28 pp [-3.06, +3.61]`** (crosses zero).
- **Pooled `test_ood` `S2 - S1`**: **`-0.83 pp [-5.83, +3.75]`** (crosses zero; `rot1` and `rot2` both **reversed** V1's `rot0` ranking!).
- **5-Seed `rot0` Check (`P6`)**: Extending `rot0` to 5 seeds (`17, 42, 73, 101, 2026`) yields `S1 = 87.80 ± 3.70%` vs `S2 = 84.80 ± 3.35%`, `S2 - S1 = -3.00 pp [-7.20, +1.60]` — still crossing zero.
- **[Class B]** At `N=360` (150 steps), X/Y/Z parent-request assignment (`rot_std = 3.51 pp` on main, **`9.55 pp`** on OOD) and training seed (`seed_std = 3.35–4.06 pp`) are comparable to or larger than the `S1` vs `S2` difference. Consequently, **"S1 is inherently better for OOD and S2 for ID" is retracted** as a general conclusion. Note also that all three rotations reuse the same 360-parent pool (so they measure role-assignment sensitivity rather than 3 independently sampled corpora), and `test_ood` contains only 40 groups (`7` ancestor-merged clusters).

---

## 6. Discovery of `S-Mix-Original` Degradation & 7. Code/Statistical Proof of Positional Shortcut

In `v2-M2`, combining 50% `S1` and 50% `S2` (`S-Mix-Original`) caused an unexpected **`-27 pp` collapse** on `test_main` (`57%` seed17, `63%` seed42, 5-seed mean **`60.00 ± 3.87%`**) compared to both pure parents (`86–88%`).

**[Class A] Root Cause in Code (`src/toolfit/data_gen.py` + `src/toolfit/ablation.py`)**:
1. In `data_gen.py`, target slots cycle deterministically with `unit_idx`: `slot_x = unit_idx % 4` (used by `S2`'s `missing_arg`) and `slot_y = (unit_idx + 1) % 4` (used by `S1`'s `missing_arg`).
2. In `ablation.py`, `build_smix_dataset` selected `S1` on even units (`local_idx % 2 == 0`) and `S2` on odd units (`local_idx % 2 == 1`).
3. Composing the two rules forced **every** `missing_arg` target tool in `S-Mix-Original` into **even 1-based slots** (`slot_y = (even + 1) % 4 -> 1 or 3` [0-based] = **2nd or 4th**; `slot_x = odd % 4 -> 1 or 3` [0-based] = **2nd or 4th**):
   - `S1` `missing_arg` target slots: **`[30, 30, 30, 30]`**
   - `S2` `missing_arg` target slots: **`[30, 30, 30, 30]`**
   - **`S-Mix-Original` `missing_arg` target slots: `[0, 60, 0, 60]`** (and `N120 = [0, 22, 0, 18]`, `N240 = [0, 41, 0, 39]`)!
4. **[Class A] Behavioral Signature on `test_main` (`100` `missing_arg` items)**:
   - `S-Mix-Original` (`seed17`): `pos_1 = 1/26 (3.8%)`, `pos_2 = 25/26 (96.2%)`, `pos_3 = 14/24 (58.3%)`, `pos_4 = 21/24 (87.5%)`. `35 / 43` failed groups failed **solely** on `missing_arg`.
   - `S-Mix-Original` (`seed42`): `pos_1 = 2/26 (7.7%)`, `pos_2 = 26/26 (100.0%)`, `pos_3 = 17/24 (70.8%)`, `pos_4 = 22/24 (91.7%)`. `30 / 37` failed groups failed **solely** on `missing_arg`.
5. **[Class A] Joint Feature Audit (`runs/v2_m2_1_pos/joint_data_audit.json`)**: Auditing `S1` and `S2` also revealed mild secondary joint correlation between `has_number` and target slot in `S1` `missing_arg` (`[21, 11, 24, 5]/30`), yet `S1` and `S2` exhibited near-zero positional sensitivity (`odd - even` gap `<= 1.0 pp`) because their marginal `(condition, slot)` distribution was uniform `[30, 30, 30, 30]`.

---

## 8. Controlled Mechanism Proof: Position Intervention, Bias-0..100 Ladder, Decision Margin, and Mechanistic Interpretability

### 8.1 Fixed-Weight 4-Position Intervention & Teacher-Forced Decision Margin (`v2-M2.1`)

Keeping model weights, user requests, tool sets, tool descriptions, and gold answers **100% identical**, we evaluated every `test_main` item under 4 controlled permutations placing the target tool at 1-based slots `1, 2, 3, 4` (`runs/v2_m2_1_pos/v2_m2_1_summary.json`). We also measured the **Teacher-Forced Decision Margin** over the exact canonical JSON prefix `{"action": "` using complete BPE action sequences (`call=[6659]`, `clarify=[12821, 1437]`, `unavailable=[359, 10334]` plus closing quote `"`):

$$\text{Decision Margin}(x) = \log P(\text{"clarify\""} \mid x, \text{prefix}) - \log P(\text{"call\""} \mid x, \text{prefix})$$

**[Class A/B]** On identical `missing_arg` requests, moving only the target tool from `pos_2` to `pos_1` flips `S-Mix-Original` from **`94.0%`** strict accuracy (`margin = +4.78`) down to **`4.5%`** (`margin = -3.86`), with **`91.0%`** of items flipping their decision across slots (`odd_13 - even_24 = -52.75 pp`). Meanwhile `S1`, `S2`, `PosOnly`, and `Balanced` stay flat at `94%–99.5%` across all 4 slots (`flip_rate = 2%–5%`).

### 8.2 Positional Bias Strength Ladder & Reverse-Bias (`P1`)

To measure how decision robustness degrades as positional skew intensifies, `P1` constructed a strictly nested ladder (`0 ⊂ 30 ⊂ 60 ⊂ 90 ⊂ 120 ⊂ 150` swapped units) from `Bias-0` (`[30,30,30,30]`) to `Bias-100` (`[0,60,0,60]`) plus **`Reverse-Bias` (`[60,0,60,0]`)**, holding `callable` invariant at `[30,30,30,30]` and preserving all `60/60` `S2` shared-table correspondences (`Cramér's V(callable_slot, source)` increases linearly from `0.00` to `1.00`, transparently reported as an unavoidable mathematical linkage of `S2` shared tables).

![Figure 1: Positional Bias Strength Curve](figures/fig1_bias_strength_curve.svg)

| Bias Level | `missing_arg` Train Slots | `test_main` Group | `pos_1` MA | `pos_2` MA | `pos_3` MA | `pos_4` MA | `13 - 24` Gap | Margin `pos_1` | Margin `pos_2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Bias-0` (`Balanced`) | `[30, 30, 30, 30]` | **92.5%** | 97.5% | 99.5% | 98.5% | 97.5% | `-0.5 pp` | `+5.90` | `+5.81` |
| `Bias-20` | `[24, 36, 24, 36]` | **90.0%** | 97.0% | 99.5% | 98.5% | 97.5% | `-0.8 pp` | `+5.36` | `+5.77` |
| `Bias-40` | `[18, 42, 18, 42]` | **87.0%** | 97.5% | 99.0% | 99.0% | 98.5% | `-0.5 pp` | `+4.80` | `+5.30` |
| `Bias-60` | `[12, 48, 12, 48]` | **92.0%** | 96.5% | 99.0% | 99.0% | 98.0% | `-0.8 pp` | **`+4.02`** | `+5.86` |
| `Bias-80` | `[6, 54, 6, 54]` | **81.5%** | **81.0%** | 96.0% | 89.0% | 94.0% | `-10.0 pp` | **`+2.19`** | `+5.35` |
| `Bias-100` | `[0, 60, 0, 60]` | **63.0%** | **5.0%** | 96.0% | 81.0% | 93.0% | `-51.5 pp` | **`-2.94`** | `+4.89` |
| `Reverse-Bias` | `[60, 0, 60, 0]` | **86.5%** | **99.5%** | **87.5%** | **98.0%** | **91.5%** | **`+9.2 pp`** | **`+7.14`** | **`+3.80`** |

**[Class B] Three Mechanistic Insights from `P1`**:
1. **Latent erosion precedes discrete collapse**: Discrete `pos_1` accuracy stays `>= 96.5%` through `Bias-60`, masking a steady monotonic erosion in Teacher-Forced Decision Margin (`+5.90 -> +5.36 -> +4.80 -> +4.02 -> +2.19 -> -2.94`). Once the margin approaches zero (`Bias-80` to `Bias-100`), greedy decoding hits a sharp cliff (`81.0% -> 5.0%`).
2. **`Bias-100` reproduces `S-Mix-Original` without parity coupling**: `Bias-100` (`63.0%`, `pos_1 = 5.0%`) reproduces `S-Mix-Original` (`60.0%`, `pos_1 = 4.5%`) even though `Bias-100` is built from stratified-random `Balanced` without `unit_idx % 2` parity — ruling out digit/context parity as the primary cause.
3. **Structural `pos_1` anchor asymmetry**: `Reverse-Bias` (`[60,0,60,0]`) flips the polarity cleanly (`13 - 24 = +9.2 pp`, `pos_2` drops to `87.5%`), confirming causality, yet the collapse is far milder than `Bias-100` (`-51.5 pp`). Even when `pos_1` and `pos_3` are equally absent in `Bias-100`, `pos_1` collapses to `5.0%` while `pos_3` stays at `81.0%`, showing that the first tool slot acts as a privileged positional anchor in autoregressive attention.

### 8.3 Internal Mechanistic Localization: Attention, 28-Layer Logit Lens, & Activation Patching (`P5`)

Using `n=50` dual-seed flipped `missing_arg` pairs (`pos_1` vs `pos_2`) in `runs/v2_p5/v2_p5_summary.json` (with exact final-layer RMSNorm verification `< 1e-2` logits across all 7 models):

![Figure 5: Mechanistic Localization — Logit Lens & Activation Patching](figures/fig5_mechanistic_logit_lens_and_patching.svg)

- **[Class A] 28-Layer Logit Lens**: In `S-Mix-Original`, `pos_1` and `pos_2` decision margins track almost identically from embedding `L0` through `L18` (`+3.17` vs `+3.39`), then **bifurcate violently across `L19–L24`**, reaching a peak divergence of **`-9.54` logits at `L24`** (`-6.82` vs `+2.72`), compared to flat gaps of `-1.10` (`Base 1.5B`), `-1.13` (`PosOnly`), and `-1.21` (`Balanced`).
- **[Class A/B] Residual-Stream Activation Patching (`pos_2 -> pos_1` at final prompt token)**:
  - Early-layer block patching (`L0–L8`) has negligible effect (`RE = +0.4% / -0.1%`, `2%` sign-flip recovery).
  - Single-layer patching at **`L22` (`seed17`) / `L24` (`seed42`)** achieves **`RE = 100.1%`** (`100% / 98%` sign-flip recovery).
  - **Crucial Control (`cross_sample_pos2_control`)**: Patching an **unrelated sample's** `pos_2` residual at `L26–L27` into `S-Mix-Original` ALSO yields **`102.0% / 102.2%`** restoration (`98–100%` sign-flip recovery), versus `33–38%` for norm-matched random noise and only **`29.7%`** for cross-sample patching in `S-Mix-Balanced`.
  - **[Class B] Interpretation**: `S-Mix-Original` does not merely misroute sample-specific semantic features — it encodes a **sample-invariant, low-rank positional/action shortcut direction** in late transformer layers (`L19–L27`) that directly overrides semantic argument verification. (Caveat: Attention weights are descriptive only and not standalone causal proof; Logit Lens projections are uncalibrated intermediate readouts.)

---

## 9. Data Repair (`PosOnly` vs `Balanced`) and Deconfounded Scaling (`P3`)

### 9.1 Minimal-Edit `PosOnly` vs Stratified-Random `Balanced` (5-Seed Confirmed in `P6`)

To separate **pure tool-order de-biasing** from **re-sampling `S1/S2` unit sources**, we constructed two frozen repairs:
- **`S-Mix-PosOnly`**: Keeps every single user request, `S1/S2` source assignment, tool set, gold answer, and sample order of `S-Mix-Original` **100% identical** (verified sample-by-sample), changing **only** the tool list order within `(domain, source)` to achieve `[30,30,30,30]` overall and `[15,15,15,15]` per-source slots while preserving `60/60` `S2` table correspondences.
- **`S-Mix-Balanced`**: Replaces deterministic parity with fixed-seed `(domain, slot_x)`-stratified random 50/50 sampling, requiring **zero** tool edits while achieving exact `[30,30,30,30]` overall and `[15,15,15,15]` per-source balance.

**[Class A/B]** Across **5 training seeds (`17, 42, 73, 101, 2026`, `P6`)**:
- `S-Mix-PosOnly`: **`89.00 ± 4.00%`** on `test_main` (**`+29.00 pp [+19.20, +39.80]`** vs `Original`; `P>0 = 1.0000`) and **`72.22 ± 2.20%`** on blind `test_natgen_v2` (**`+35.00 pp [+24.44, +46.11]`**).
- `S-Mix-Balanced`: **`91.40 ± 3.65%`** on `test_main` (**`+31.40 pp [+21.20, +41.81]`** vs `Original`; **`+3.60 pp [+0.60, +6.60]`** vs `S1`; **`+6.60 pp [+3.40, +9.80]`** vs `S2`), `96.0%` on `confirm_v2`, and **`70.00 ± 3.48%`** on blind `test_natgen_v2` (**`+32.78 pp [+21.39, +44.44]`** vs `Original`).
- On `P0` stress tests (`test_main`), `S-Mix-Balanced` beats every other recipe: `anon = 88.5% (-4.0 pp)`, `order_flip = 7.5%` (`missing_arg_flip = 2.0%` vs `61.5%` for `Original`), and `hard_distractor = 71.5%` (vs `42.5%` for `Original`).

### 9.2 Deconfounding Data Coverage vs. Optimizer Steps (`P3`)

In `v2-M2`, scaling `N=120 / 240 / 360` at fixed `5` epochs confounded data volume with optimizer steps (`50 / 100 / 150`). `P3` ran all **3** recipes (`S1`, `S2`, `S-Mix-Balanced`) on strictly nested balanced subsets (`40 ⊂ 80 ⊂ 120` units) under BOTH **fixed 5 epochs** and **fixed 150 optimizer steps** (`15 / 7.5 / 5` epochs; `30` total runs).

![Figure 3: Deconfounded Data Scaling — Fixed 5 Epochs vs Fixed 150 Steps](figures/fig3_fixed_step_vs_fixed_epoch_scaling.svg)

| Regime & Scale | Steps / Epochs | `S1` Main | `S2` Main | `S-Mix-Bal` Main | Pooled Mean | Notable Contrast (`95% CI`) |
|---|---|---:|---:|---:|---:|---|
| Fixed 5ep `N=120` | 50 st / 5 ep | 19.5% | 26.0% | 12.0% | **19.17%** | Severe under-training |
| Fixed 5ep `N=240` | 100 st / 5 ep | 66.5% | 57.0% | 61.0% | **61.50%** | Still under-trained |
| Fixed 150st `N=120` | 150 st / 15 ep | **58.5%** | **83.5%** | **76.0%** | **72.67%** | **`S2 - S1 = +25.0 pp [+18.5, +32.0]`** |
| Fixed 150st `N=240` | 150 st / 7.5 ep | 83.5% | 86.0% | 88.5% | **86.00%** | `N240 - N120 = +13.3 pp [+9.2, +17.7]` |
| Fixed 150st `N=360` | 150 st / 5 ep | 89.0% | 85.5% | 92.5% | **89.00%** | `N360 - N120 = +16.3 pp [+12.3, +20.8]` |

**[Class B]** Deconfounding reveals two critical facts: (1) At `N=120`, **76%** of the apparent 5-epoch scaling deficit (`+53.5 pp [+48.3, +58.5]`) is pure under-training (50 vs 150 steps), while pure coverage adds **`+16.3 pp [+12.3, +20.8]`** from `N=120 -> 360`; (2) When data is scarce (`N=120` with full 150-step optimization), **`S2`'s contrastive minimal pairs decisively beat `S1` by `+25.0 pp`** (`83.5%` vs `58.5%`), demonstrating that contrastive supervision is most valuable in the low-data regime before saturating around `N=240–360`. (Control note: Fixed 150 steps matches total supervised tokens `~30.9k` and wall-clock time `~500s`, but increases sample repetition from `5×` to `15×`.)

---

## 10. Algorithm Extensions: Action-Weighted Cross-Entropy (`P2`) and Model Scale (`P4`)

### 10.1 Mathematical Formulation & Implementation of Action-Weighted SFT Loss (`src/toolfit/train.py`)

For an autoregressive sequence $y = (y_1, \dots, y_T)$ with causal shift ($t$ predicts $y_{t+1}$), let $\mathcal{V}_i = \{t : \text{label}_{i,t} \neq -100\}$ be the supervised assistant token positions of sample $i$, and let $\mathcal{A}_i \subseteq \mathcal{V}_i$ be the action-value token span verified against Qwen2.5 BPE boundaries (`call` = 1 tok `[6659]`, `clarify` = 2 tok `[12821, 1437]`, `unavailable` = 2 tok `[359, 10334]`), with first divergent token $t^{(1)}_i = \min \mathcal{A}_i$.

For a single optimizer step $\mathcal{B}$ of size $B_{\text{eff}} = 12$ split across $G$ micro-batches $\mathcal{B}_1, \dots, \mathcal{B}_G$, define per-token weight $w_{i,t} > 0$:

- **Standard Uniform SFT (`uniform`, $w = 1$)**: $w_{i,t} = 1$ for all $t \in \mathcal{V}_i$.
- **Full Action Span (`full_action`, weight $\alpha > 1$)**: $w_{i,t} = \alpha$ if $t \in \mathcal{A}_i$, else $1$.
- **First Divergent Token (`first_divergent`, weight $\alpha > 1$)**: $w_{i,t} = \alpha$ if $t = t^{(1)}_i$, else $1$.
- **Length-Normalized Action (`length_norm_action`, budget $\alpha > 1$)**: $w_{i,t} = \alpha / |\mathcal{A}_i|$ if $t \in \mathcal{A}_i$, else $1$ — equalizing total action weight across 1-token (`call`) and 2-token (`clarify`/`unavailable`) actions.

To guarantee **exact gradient equivalence** between full-batch training and $G$-step gradient accumulation (preventing micro-batch weight skew), we precompute the step-level effective weight denominator $W_{\mathcal{B}} = \sum_{i \in \mathcal{B}} \sum_{t \in \mathcal{V}_i} w_{i,t}$ (`compute_step_weight_denom`) and accumulate:

$$\mathcal{L}_{\text{weighted}}(\mathcal{B}) = \frac{1}{W_{\mathcal{B}}} \sum_{g=1}^{G} \sum_{i \in \mathcal{B}_g} \sum_{t \in \mathcal{V}_i} w_{i,t} \cdot \ell_{i,t}, \qquad \ell_{i,t} = -\log p_\theta(y_{i,t+1} \mid y_{i,\le t})$$

Unit tests (`tests/test_v2_p2_action_weighted_loss.py`) verify: (1) exact reduction to uniform SFT at $\alpha = 1$ (loss & gradients identical to `< 1e-6`), (2) exact equivalence between `micro_bs=12` and `micro_bs=2 × grad_accum=6`, (3) exact Qwen2.5 BPE span boundaries on all `360` samples, and (4) separate logging of unweighted loss, weighted objective, action loss, and non-action loss. Note that while supervised token count remains `30,875`, changing $\alpha$ alters the effective gradient share of action tokens (`~8.5% -> 42.5%` at `full_action w=8`).

### 10.2 Interaction Between Action Loss Weighting and Data Bias (`P2` + 3-Seed `P6`)

Dev-only Phase A screening (`7` candidates on `S-Mix-Balanced`, zero test peeking) selected `first_divergent_w2` (`dev=97.5%`) and `full_action_w8` (`dev=97.5%`) for formal Phase B evaluation across `Original`, `PosOnly`, and `Balanced`:

![Figure 2: Data Repair vs Action-Weighted SFT Loss](figures/fig2_data_repair_vs_weighted_loss.svg)

- **[Class A/B] On Biased `S-Mix-Original`**: `full_action_w8` improves `test_main` from `60.0%` to `73.0%` (`+13.0 pp [+6.5, +20.0]` 2-seed; **`+8.0 pp [+2.3, +14.0]`** across 3 seeds in `P6`), partially lifting `pos_1` (`4.5% -> 35.5%`) at the cost of a small `callable` dip (`94.5% -> 91.5%`). Yet it still leaves a `-34.5 pp` `odd - even` shortcut gap and **trails plain unweighted data repair by `17.0–19.5 pp`** (`PosOnly=90.0%`, `Balanced=92.5%`).
- **[Class A/B] On Clean Data (`PosOnly` & `Balanced`)**: Weighting yields **no statistically reliable gain** and slightly hurts `PosOnly` (`-4.5 pp [-8.0, -1.0]` for `w2`; `-5.0 pp [-9.0, -1.0]` for `w8`) while remaining neutral on `Balanced` (`+0.5 pp` 2-seed; **`-1.0 pp [-3.7, +1.7]`** 3-seed in `P6`). **Conclusion**: Fixing training data geometry is an order of magnitude more effective than reweighting the cross-entropy loss.

### 10.3 Cross-Scale Comparison: `Qwen2.5-1.5B` vs `Qwen2.5-3B-Instruct` (`P4` + `P6`)

`P4` trained `Qwen2.5-3B-Instruct` in **pure BF16 LoRA** (`micro_bs=1, grad_accum=12`, gradient checkpointing, zero quantization, peak VRAM **`7,043 MiB`**, `~845 s/run`, `1.55×` VRAM / `1.57×` train time / `2.09×` inference latency vs `1.5B`).

![Figure 4: Model Scale Comparison — 1.5B vs 3B](figures/fig4_scale_1.5b_vs_3b.svg)

- **[Class A/B] Scale-Dependent Shortcut Resistance**: Unlike `1.5B`, `3B S-Mix-Original` **resists discrete collapse**, achieving **`95.0%`** on `test_main` (`pos_1 = 97.0%`, `13 - 24 = -1.2 pp`, `ood = 100.0%`), beating `1.5B S-Mix-Original` by **`+35.0 pp [+24.5, +46.0]`** on `test_main` and **`+44.4 pp [+32.6, +56.3]`** on blind `test_natgen_v2` (`78.5%` vs `34.0%`).
- **[Class B] Latent Vulnerability Still Exists at 3B**: Despite `97.0%` discrete `pos_1` accuracy, `3B S-Mix-Original`'s Teacher-Forced `pos_1` margin drops by **`-2.12` logits** relative to `3B Balanced` (`+8.32` vs `+10.44`) — showing that larger models absorb the same shortcut signal into their logit buffer without crossing the zero decision boundary under this dataset's bias strength.
- **[Class A] Clean-Data Scaling Gain**: On `S-Mix-Balanced`, `3B` reaches **`96.5%`** on `test_main` (`+4.0 pp [-1.0, +9.5]` vs `1.5B`) and **`79.86%`** on blind `test_natgen_v2` (**`+11.81 pp [+4.17, +19.44]`**, `P>0 = 0.9994` vs `1.5B`), showing that model scale pays off most clearly under genuine linguistic and domain shift.

---

## 11. Multi-Seed Variance Decomposition, Blind `test_natgen_v2`, and Traceable Cases (`P6`)

### 11.1 Variance Decomposition & Blind `test_natgen_v2` (`72` Groups / `36` Swap Blocks)

![Figure 6: 5-Seed Stability & Blind NatGen-v2 Generalization](figures/fig6_multiseed_and_natgen_v2.svg)

| Model / Recipe | Seeds | `test_main` Group Strict | `confirm_v2` | Blind `natgen_v2` (All 72) | `natgen_v2` Unseen (36) | `natgen_v2` Seen-Para (36) |
|---|---:|---:|---:|---:|---:|---:|
| `1.5B` `S1` | 5 | `87.80 ± 3.70%` | `90.0%` | `72.50 ± 1.81%` | `63.89%` | `81.11%` |
| `1.5B` `S2` | 5 | `84.80 ± 3.35%` | `95.0%` | `67.22 ± 3.62%` | `61.11%` | `73.33%` |
| `1.5B` `S-Mix-Original` | 5 | `60.00 ± 3.87%` | `59.0%` | **`37.22 ± 6.16%`** | `27.78%` | `46.67%` |
| `1.5B` `S-Mix-PosOnly` | 5 | `89.00 ± 4.00%` | `84.0%` | **`72.22 ± 2.20%`** | `64.44%` | `80.00%` |
| `1.5B` `S-Mix-Balanced` | 5 | **`91.40 ± 3.65%`** | `96.0%` | `70.00 ± 3.48%` | `58.33%` | `81.67%` |
| `3B` `S-Mix-Original` | 2 | `95.00 ± 1.41%` | `97.5%` | `78.47 ± 0.98%` | `76.39%` | `80.56%` |
| `3B` `S-Mix-Balanced` | 2 | **`96.50 ± 0.71%`** | **`100.0%`** | **`79.86 ± 6.87%`** | **`77.78%`** | **`81.94%`** |

- **[Class A] Four-Source Variance Decomposition (`1.5B`, `test_main`)**:
  1. **Training-seed SD (5 seeds)**: `3.35–4.00 pp` across all 5 recipes (`1.81–6.16 pp` on `natgen_v2`).
  2. **Data-sampling-seed SD (`3` stratified-random `S-Mix-Balanced` seeds `2026220/221/222` × 2 train seeds)**: **`4.91 pp`** on `test_main` (`84.0–92.5%`), **`2.44 pp`** on `natgen_v2` (`65.3–70.1%`).
  3. **X/Y/Z role-rotation SD (`P0`)**: `3.51 pp` on `test_main`, **`9.55 pp`** on `test_ood`.
  4. **Test-cluster bootstrap SE (`50` swap blocks on `test_main`, `36` on `natgen_v2`, NEVER inflated by seed pooling)**: `1.56–5.82 pp`.

### 11.2 Real Traceable Fix, Fabrication, and Generalization Failure Cases

All examples below are extracted verbatim from raw prediction JSONLs:

1. **Distractor-Number Fabrication Fixed (`test_id_blk_000_ga_missing_arg`, `build_task`)**:
   - *Request*: `刚切换第 7 个窗口，这个编译作业究竟卡住了还是已经走完流程？`
   - *`S-Mix-Original` (`seed17`)*: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "7"}}` (copies unrelated distractor `"7"` when target tool sits in `pos_1`).
   - *`S-Mix-PosOnly` & `S-Mix-Balanced` (`seed17`)*: `{"action": "clarify", "field": "task_id"}` (**Fixed**; `36` missing-arg items fixed, `0` regressed on `seed17`).
2. **Schema-Text Hallucination Fixed (`test_id_blk_000_gb_missing_arg`, `build_task`)**:
   - *Request*: `核对一下编译作业记录的发起人姓名。` (contains zero numbers!)
   - *`S-Mix-Original` (`seed17`)*: `{"action": "call", "tool": "get_build_owner", "arguments": {"task_id": "本体"}}` (hallucinates `"本体"` straight from the parameter description `"构建任务编号本体（不含类别前缀）。"`!).
   - *`S-Mix-PosOnly` & `S-Mix-Balanced`*: `{"action": "clarify", "field": "task_id"}` (**Fixed**).
3. **Blind `test_natgen_v2` Generalization Failure — Prefix Over-Stripping (`ngv2_blk_010_a_callable`, `parcel_dispatch`, unseen domain)**:
   - *Request*: `三天没挪窝了，现在卡在哪个分拨中转站点来着？单子是临港-YD80。`
   - *Gold*: `{"action": "call", "tool": "get_parcel_current_hub", "arguments": {"waybill_id": "临港-YD80"}}`
   - *`3B S-Mix-Balanced` (`seed17`)*: `{"action": "call", "tool": "get_parcel_current_hub", "arguments": {"waybill_id": "YD80"}}` (`arg_value` error). Even `3B Balanced` drops to `50.0%` on `mixed_cn_en_id` (vs `97.4%` on `adjacent_ascii_id` and `83.3%` on `ellipsis_inversion`), revealing that SFT over-generalized the training-domain "strip Chinese noun prefix" pattern onto hyphenated Chinese-region + ASCII composite IDs!

---

## 12. Unified Experiment Matrix, Real Compute Cost, Limitations, and Conclusions

### 12.1 Unified Experiment Matrix & Real Local GPU Compute (`runs/v2_p7_master_audit.json`)

| Stage | Core Research Question | LoRA Runs | Optimizer Steps | Train GPU Time | Peak VRAM | Primary Outcome |
|---|---|---:|---:|---:|---:|---|
| `v1-M3/M4` | Protocol verify + `S1` vs `S2` (`rot0`, 2 seeds) | 8 | 802 | 0.77 h | 4,531 MiB | `S1=89.0%`, `S2=85.5%` (initial) |
| `v2-M1/M2` | Stress tests + rotations + `S-Mix-Original` + 5ep scaling | 12 | 1,350 | 1.31 h | 4,530 MiB | Discovered `S-Mix` collapse (`60%`) |
| `v2-M2.1` | 4-pos intervention + Margin + `PosOnly`/`Balanced` + `confirm_v2` | 4 | 600 | 0.59 h | 4,530 MiB | `PosOnly=90%`, `Bal=92.5%` |
| `v2-P0` | Balanced 3/6-shot + 3×2 rotation + 5-recipe stress | 4 | 600 | 0.60 h | 4,528 MiB | `S2-S1=-0.17pp`; `Bal` wins stress |
| `v2-P1` | `Bias-0..100` + `Reverse-Bias` curve | 12 | 1,800 | 1.64 h | 4,530 MiB | Latent margin erosion + `pos_1` cliff |
| `v2-P2` | Action-weighted CE (4 modes) × data bias | 19 | 2,850 | 2.74 h | 4,530 MiB | Data repair beats weighting by `17–20pp` |
| `v2-P3` | Fixed 150 steps vs Fixed 5 epochs (`N=120/240/360`) | 24 | 2,700 | 2.48 h | 4,522 MiB | `S2 +25pp` at `N=120`; coverage `+16.3pp` |
| `v2-P4` | `Qwen2.5-3B` pure BF16 LoRA vs `1.5B` | 7 | 905 | 1.41 h | 7,043 MiB | `3B` resists collapse (`95%`), `-2.12` latent |
| `v2-P5` | Attention + 28-layer Logit Lens + Activation Patching | 0 | 0 | 0.00 h* | 4,530 MiB | Shortcut localized to `L19–L24` (`RE=102%`) |
| `v2-P6` | 5-seed core + 3-seed weighted + 3 data-seeds + blind `natgen_v2` | 21 | 3,150 | 3.33 h | 4,531 MiB | `Bal=91.4±3.7%`, `3B NatGen=79.9%` |
| **Total** | **11 verified stages, 56 frozen files** | **111** | **14,757** | **14.88 h** | **7,043 MiB** | **100% raw-JSONL recomputable** |

*\*`v2-P5` ran ~23 minutes of GPU forward/patching passes with zero new LoRA training; total wall-clock including all inference, margin scoring, and mechanistic probing across `v1–v2` was ~26 hours on a single RTX 4070 12GB.*

### 12.2 Honest Limitations & Open Hypotheses (`[Class C]`)

1. **`test_natgen_v2` Review Status**: `data/v2/p6/test_natgen_v2.jsonl` passed strict automated leakage, collision, execution, and token-length audits, and is explicitly marked **`automated_audit_only_pending_human_review`** in `data/v2/p6/natgen_v2_review_packet.md`. Automated checks do not substitute for manual human inspection.
2. **Parent-Pool Reuse in Rotations**: `rot0/1/2` permute roles over the same 360-parent pool; they quantify role-assignment variance rather than three independently authored training corpora.
3. **Small `confirm_v2` & `test_ood` Cluster Counts**: `confirm_v2` has `20` groups (`10` swap blocks) and `test_ood` has `40` groups (`7` ancestor-merged clusters), making wide OOD CIs unavoidable.
4. **Scope Boundaries**: Experiments cover single-turn, read-only, single-parameter tool calls without multi-turn interaction, RLHF/DPO/GRPO, or models `>= 7B`.
5. **[Class C] Open Hypotheses**: (a) Whether `Qwen2.5-7B+` resists even stronger multi-feature shortcuts or still exhibits latent logit erosion; (b) whether adding a small proportion of hyphenated mixed CN-EN IDs to SFT training eliminates the `natgen_v2` prefix-stripping error without hurting clean ID extraction; (c) whether specific late-layer attention heads (`L19–L24`) mediate the sample-invariant positional direction observed in residual-stream patching.

### 12.3 Credible Final Conclusions

Under tight supervised fine-tuning budgets, **structural data hygiene — eliminating silent positional and sampling couplings — matters far more than loss-function reweighting or recipe heuristics**. When data is clean and balanced, a `1.5B` LoRA model trained on just `360` examples achieves `91.4%` strict 3-condition accuracy (crushing `3B` 6-shot prompting by `+84 pp`), `S2` contrastive pairs provide a decisive `+25 pp` edge specifically in extreme low-data regimes (`N=120`), Teacher-Forced Decision Margin detects latent shortcut erosion well before discrete accuracy collapses, and scaling to `3B` strengthens both shortcut tolerance and genuine natural-language generalization (`79.9%` on blind `test_natgen_v2`).
