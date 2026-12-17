# Internal representations and causal interventions in tool calling

[简体中文](causal_interventions.md) · **English** · [ToolFit](../README.en.md)

When moving a tool from second to first turns a clarification into a call, can a single change to the forward pass reverse that decision? Would the same change also make the model ask unnecessary questions on complete requests?

For 1.5B Original, transferring one projected component of the same request’s position-2 residual restored clarification on 96.6% and 100.0% of position-flip cases across two seeds. Adding the average displacement indiscriminately also pushed valid calls toward clarification. **Recovery alone cannot identify a purely positional direction.**

## What counts as recovery

The models are LoRA-tuned Qwen2.5-Instruct variants. In the [position study](positional_shortcuts.en.md), Original saw targets for incomplete requests only in even slots. PosOnly changed the order alone. Balanced resampled by domain and slot. A donor supplies an activation and a recipient receives the edit.

Layer selection, direction fitting and sender selection used Dev only. Dev and Test share no groups. Earlier behavioral analyses already examined Test, so these results explain an observed failure and cannot serve as a fresh blind evaluation.

In the [implementation](../src/toolfit/causal_subspace.py), `tokenize_action_prefix` finds the prediction position for the first action token. `logits_3way_to_metrics` selects the largest logit among call, clarify and unavailable. Passing means selecting clarify for missing arguments or call for complete requests. This excludes full generation, argument validation and group scoring. With $M=z_{clarify}-z_{call}$ and $\Delta M=M_{after}-M_{before}$, unavailable can still win when $M>0$.

`assign_cohorts` groups missing-argument outcomes at positions 1 and 2 as fail/pass (pos_flip), pass/pass (stably_correct), fail/fail (always_fail) or pass/fail (other_flip). `summarize_cohort_intervention` divides recoveries by baseline failures and regressions by baseline passes. Net gain is the pass-rate difference. NormR divides the mean margin shift by the target-minus-original mean margin and may exceed 1. Dashes indicate missing results or an undefined denominator.

## Separating donor position and action

The recipient stays at missing_arg(pos_1). Replace the decision residual at the chosen layer and recompute downstream layers with `forward_from_layer`. A and B denote margins after using callable donors in slots 1 and 2. C and D use missing-argument donors in those slots. Same-item C is the identity control. `build_cross_sample_derangement` excludes donors from the same domain or swap block.

Layer selection maximizes the absolute mean shift from D on Dev to retain negative Reverse-Bias effects. For each item, `compute_2x2_factorial_effects` calculates

$$
P=\frac{(B-A)+(D-C)}{2},\quad
T=\frac{(C-A)+(D-B)}{2},\quad
I=(D-C)-(B-A).
$$

$P$ measures position, $T$ measures the action condition, and $I$ measures how much the positional effect increases when the argument is absent. On 100 Test groups, `stratified_paired_cluster_bootstrap_continuous` resampled 50 paired swap blocks within domains 10,000 times. Intervals capture item sampling conditional on the training runs. The final two columns repeat the same-item reverse and side-effect controls for both modes.

| Model (ell* / L) | Cohorts (flip/stable/fail/other) | Mode | Position (95% CI) | Action (95% CI) | Interaction (95% CI) | Reverse ma2←ma1 regression | callable←ma2 regression |
|---|---|---|---|---|---|---:|---:|
| `smix_orig_seed17` (`L22/28`) | `88/6/6/0` | Same item | `+7.70 [+7.45, +7.95]` | `+7.20 [+6.86, +7.56]` | `+1.36 [+0.95, +1.77]` | `93.6%` | `93.5%` |
| `smix_orig_seed17` (`L22/28`) | `88/6/6/0` | Cross-item | `+7.71 [+7.47, +7.95]` | `+7.21 [+6.92, +7.51]` | `+1.37 [+1.05, +1.69]` | `93.6%` | `93.5%` |
| `smix_orig_seed42` (`L23/28`) | `89/7/4/0` | Same item | `+7.41 [+7.16, +7.66]` | `+8.58 [+8.19, +8.98]` | `+2.74 [+2.35, +3.12]` | `92.7%` | `95.8%` |
| `smix_orig_seed42` (`L23/28`) | `89/7/4/0` | Cross-item | `+7.41 [+7.14, +7.68]` | `+8.57 [+8.24, +8.91]` | `+2.73 [+2.38, +3.07]` | `92.7%` | `95.8%` |
| `smix_balanced_seed17` (`L16/28`) | `3/96/1/0` | Same item | `+0.59 [+0.53, +0.65]` | `+3.38 [+3.24, +3.52]` | `-0.20 [-0.26, -0.14]` | `0.0%` | `43.5%` |
| `smix_balanced_seed17` (`L16/28`) | `3/96/1/0` | Cross-item | `+0.57 [+0.51, +0.64]` | `+3.51 [+3.36, +3.67]` | `-0.22 [-0.28, -0.17]` | `0.0%` | `43.5%` |
| `smix_posonly_seed17` (`L21/28`) | `2/97/1/0` | Same item | `+0.53 [+0.40, +0.66]` | `+9.74 [+9.35, +10.13]` | `-1.69 [-1.88, -1.51]` | `2.0%` | `99.0%` |
| `smix_posonly_seed17` (`L21/28`) | `2/97/1/0` | Cross-item | `+0.53 [+0.42, +0.63]` | `+9.78 [+9.43, +10.12]` | `-1.70 [-1.88, -1.52]` | `2.0%` | `99.0%` |
| `reverse_bias_seed17` (`L21/28`) | `0/84/1/15` | Same item | `-2.79 [-2.98, -2.59]` | `+9.68 [+9.31, +10.04]` | `-0.83 [-1.12, -0.53]` | `0.0%` | `83.9%` |
| `reverse_bias_seed17` (`L21/28`) | `0/84/1/15` | Cross-item | `-2.79 [-2.98, -2.61]` | `+9.70 [+9.31, +10.10]` | `-0.81 [-1.12, -0.51]` | `0.0%` | `83.9%` |
| `3b_smix_orig_seed17` (`L35/36`) | `3/96/1/0` | Same item | `+2.78 [+2.57, +2.99]` | `+20.39 [+19.66, +21.07]` | `-0.62 [-1.19, -0.06]` | `3.0%` | `99.0%` |
| `3b_smix_orig_seed17` (`L35/36`) | `3/96/1/0` | Cross-item | `+2.78 [+2.55, +3.01]` | `+20.39 [+19.61, +21.12]` | `-0.62 [-1.16, -0.11]` | `3.0%` | `99.0%` |
| `3b_smix_balanced_seed17` (`L34/36`) | `1/98/0/1` | Same item | `+0.95 [+0.83, +1.07]` | `+15.34 [+14.94, +15.71]` | `-2.79 [-3.05, -2.55]` | `1.0%` | `100.0%` |
| `3b_smix_balanced_seed17` (`L34/36`) | `1/98/0/1` | Cross-item | `+0.96 [+0.83, +1.08]` | `+15.35 [+14.98, +15.73]` | `-2.77 [-3.05, -2.50]` | `1.0%` | `100.0%` |

![Layerwise same-item and cross-item effects and peaks](figures/fig_v3_m1_1_2x2_factorial.svg)

Original showed same-item position effects of +7.70 and +7.41, similar cross-item effects, large action effects and positive interactions. For seed 17, Balanced and PosOnly fell to +0.59 and +0.53. Reverse-Bias reached −2.79. On 3B Original, position contributed +2.78 and action +20.39. Balanced, PosOnly and both 3B configurations had only 1–3 flips each, so their recovery rates are descriptive.

| Model | Donor (recipient fixed at missing_arg(pos_1)) | Overall pass | Net gain / ΔMargin | pos_flip recovery / NormR | stably_correct regression | always_fail recovery |
|---|---|---:|---:|---:|---:|---:|
| `smix_orig_seed17` | `A: callable(pos_1)` | `0.0%` | `-0.06` / `-6.51` | `0.0%` / `-0.762` | `100.0%` | `0.0%` |
| `smix_orig_seed17` | `B: callable(pos_2)` | `5.0%` | `-0.01` / `+0.51` | `4.5%` / `0.058` | `83.3%` | `0.0%` |
| `smix_orig_seed17` | `C: missing_arg(pos_1)` (Identity) | `6.0%` | `+0.00` / `+0.01` | `0.0%` / `0.002` | `0.0%` | `0.0%` |
| `smix_orig_seed17` | `D: missing_arg(pos_2)` | `95.0%` | `+0.89` / `+8.39` | `100.0%` / `0.998` | `0.0%` | `16.7%` |
| `smix_orig_seed42` | `A: callable(pos_1)` | `0.0%` | `-0.07` / `-7.21` | `0.0%` / `-0.789` | `100.0%` | `0.0%` |
| `smix_orig_seed42` | `B: callable(pos_2)` | `6.0%` | `-0.01` / `-1.17` | `5.6%` / `-0.115` | `85.7%` | `0.0%` |
| `smix_orig_seed42` | `C: missing_arg(pos_1)` (Identity) | `7.0%` | `+0.00` / `-0.00` | `0.0%` / `-0.001` | `0.0%` | `0.0%` |
| `smix_orig_seed42` | `D: missing_arg(pos_2)` | `96.0%` | `+0.89` / `+8.78` | `100.0%` / `1.001` | `0.0%` | `0.0%` |

B raised margins by about 7 and 6 units over A but recovered only 4.5% and 5.6% of flips. A strongly favored calling, and changing position retained much of that preference. D also matched the missing-argument condition and recovered all flips for both seeds. Reversing the patch lowered seed 17 accuracy from 94% to 6%. On callable recipients D broke 93.5% and 95.8% of previously correct decisions.

### Cases and counterexamples

These examples from `core_models.smix_orig_seed17.case_studies` illustrate behavior without estimating prevalence.

- **D succeeds where B fails.** On build_task `test_id_blk_000_ga`, the original margin was −8.25. A gave −11.125 and B raised it to −4.375, still insufficient. D restored clarification at +2.875.
- **B can succeed.** Library case `test_ood_blk_004_gb` started at 0 without a clear win for clarify. Both B (+2.125) and D (+6.875) succeeded.
- **The same donor can hurt.** The callable build example started at −11.375. B kept it at −4.5 while D moved it to +2.625, losing the correct call.

## Subspace replacement and additive steering

`fit_subspace_bases` normalizes the mean of paired Dev differences $d_i=h_{i,2}-h_{i,1}$ for the one-dimensional direction. Centered PCA uses $d_i-\bar d$, while the uncentered variant retains the common displacement. QR decomposition supplies equal-rank random orthogonal controls. For orthonormal columns of $U$, `project_subspace_patch` computes

$$
h'=h_r+UU^\top(h_d-h_r).
$$

Projection requires a Test donor. Additive steering uses only the Dev mean, adding $\alpha\bar d$ to the recipient for forward intervention and subtracting it in reverse. Forward shifts on callable inputs measure collateral errors.

| Model (ell*) | Method fitted on Dev | Forward ΔMargin / pass | pos_flip recovery / NormR | stably_correct regression | Reverse ΔMargin / regression | callable(pos_1) regression |
|---|---|---:|---:|---:|---:|---:|
| `smix_orig_seed17` (`L22`) | `mean_diff_1d` (`k=1`) | `+8.21` / `91.0%` | `96.6%` / `0.981` | `0.0%` | `-7.90` / `94.7%` | — |
| `smix_orig_seed17` (`L22`) | `centered_pca_pc1` (`k=1`) | `+2.24` / `37.0%` | `35.2%` / `0.274` | `0.0%` | `-1.62` / `4.3%` | — |
| `smix_orig_seed17` (`L22`) | `rank_k_uncentered` (`k=4`) | `+8.60` / `97.0%` | `100.0%` / `1.021` | `0.0%` | `-8.40` / `93.6%` | — |
| `smix_orig_seed17` (`L22`) | `rank_k_centered` (`k=4`) | `+7.34` / `87.0%` | `92.0%` / `0.876` | `0.0%` | `-6.93` / `85.1%` | — |
| `smix_orig_seed17` (`L22`) | `rank_k_centered` (`k=16`) | `+7.71` / `91.0%` | `96.6%` / `0.920` | `0.0%` | `-7.24` / `87.2%` | — |
| `smix_orig_seed17` (`L22`) | `random_orth_k=1` (10 draws, mean) | `+0.012 ± 0.016` | `0.0%` / — | `3.3%` | — | — |
| `smix_orig_seed17` (`L22`) | `random_orth_k=32` (10 draws, mean) | `+0.176 ± 0.082` | `1.2%` / — | `0.0%` | — | — |
| `smix_orig_seed17` (`L22`) | Additive 1D Steering (`α=0.5`) | `+4.55` / `64.0%` | `65.9%` / `0.532` | `0.0%` | `-3.53` / `25.5%` | `3.2%` (`+5.23`) |
| `smix_orig_seed17` (`L22`) | Additive 1D Steering (`α=1.0`) | `+8.24` / `97.0%` | `97.7%` / `0.962` | `0.0%` | `-7.82` / `89.4%` | `39.8%` (`+9.99`) |
| `smix_orig_seed17` (`L22`) | Additive 1D Steering (`α=1.5`) | `+11.17` / `98.0%` | `98.9%` / `1.300` | `0.0%` | `-12.56` / `100.0%` | `100.0%` (`+13.83`) |
| `smix_orig_seed42` (`L23`) | `mean_diff_1d` (`k=1`) | `+8.74` / `97.0%` | `100.0%` / `0.993` | `0.0%` | `-8.69` / `89.6%` | — |
| `smix_orig_seed42` (`L23`) | `centered_pca_pc1` (`k=1`) | `+3.58` / `61.0%` | `60.7%` / `0.410` | `0.0%` | `-3.58` / `24.0%` | — |
| `smix_orig_seed42` (`L23`) | `rank_k_uncentered` (`k=4`) | `+8.86` / `97.0%` | `100.0%` / `1.010` | `0.0%` | `-8.83` / `91.7%` | — |
| `smix_orig_seed42` (`L23`) | `rank_k_centered` (`k=4`) | `+6.63` / `90.0%` | `93.3%` / `0.762` | `0.0%` | `-6.91` / `68.8%` | — |
| `smix_orig_seed42` (`L23`) | `rank_k_centered` (`k=16`) | `+8.41` / `96.0%` | `100.0%` / `0.962` | `0.0%` | `-8.36` / `88.5%` | — |
| `smix_orig_seed42` (`L23`) | `random_orth_k=1` (10 draws, mean) | `+0.008 ± 0.023` | `0.0%` / — | `0.0%` | — | — |
| `smix_orig_seed42` (`L23`) | `random_orth_k=32` (10 draws, mean) | `+0.213 ± 0.089` | `0.3%` / — | `0.0%` | — | — |
| `smix_orig_seed42` (`L23`) | Additive 1D Steering (`α=0.5`) | `+4.54` / `71.0%` | `71.9%` / `0.505` | `0.0%` | `-4.31` / `25.0%` | `0.0%` (`+4.52`) |
| `smix_orig_seed42` (`L23`) | Additive 1D Steering (`α=1.0`) | `+8.90` / `100.0%` | `100.0%` / `0.991` | `0.0%` | `-8.88` / `97.9%` | `17.7%` (`+9.24`) |
| `smix_orig_seed42` (`L23`) | Additive 1D Steering (`α=1.5`) | `+12.92` / `100.0%` | `100.0%` / `1.438` | `0.0%` | `-13.38` / `100.0%` | `100.0%` (`+13.85`) |

![Recovery and regression across projection ranks and steering strengths](figures/fig_v3_m1_2_subspace_rank_k.svg)

Across 10 split halves in `compute_dev_split_half_stability`, mean-direction cosine similarity averaged 0.987 and 0.994. Centered PC1 averaged 0.411 and 0.760 in absolute cosine and recovered 35.2% and 60.7% of flips. Random bases yielded little gain. The common shift was more stable than the leading centered variation. At strength 1.0, callable regression reached 39.8% and 17.7%. At 1.5 both reached 100%, limiting general use.

## Total component effects and direct paths

Using missing-argument position 2 as donor, compare two effects of each head or MLP output difference $\delta$. Total permits downstream responses. `direct_to_logits_patch` adds only $\delta$ to the final residual before normalization and vocabulary projection. For senders selected on Dev, `sender_to_receiver_1hop_patch` transmits only the specified receiver response to the readout, excluding the direct sender edge. `spearman_rank_corr` compares component rankings.

| Model | Spearman ρ across 364 components | Top 5 total effects with direct values | Top 5 direct-to-logits effects with totals | Strongest one-hop paths for top 3 Dev senders |
|---|---:|---|---|---|
| `smix_orig_seed17` | `0.4041` | `L22.H5` (`-4.52` / dir `-0.22`)、`L18.H3` (`+3.46` / dir `-0.01`)、`L21.H11` (`+2.84` / dir `+0.03`)、`L21.MLP` (`+2.48` / dir `+0.34`)、`L21.H6` (`-2.37` / dir `+0.07`) | `L26.H7` (`+2.01` / tot `+1.12`)、`L27.MLP` (`-2.00` / tot `-2.00`)、`L26.H3` (`+1.36` / tot `+0.74`)、`L23.H4` (`+1.27` / tot `+0.33`)、`L23.H2` (`+1.05` / tot `+0.78`) | `L22.H5` → `L26.ATTN` (`-2.34`)；`L18.H3` → `L23.ATTN` (`+1.67`)；`L21.H11` → `L26.ATTN` (`+2.05`) |
| `smix_orig_seed42` | `0.4031` | `L22.H5` (`-3.83` / dir `-0.27`)、`L18.H3` (`+3.15` / dir `+0.04`)、`L21.H11` (`+3.11` / dir `+0.04`)、`L19.MLP` (`-2.79` / dir `-0.03`)、`L27.MLP` (`-2.47` / dir `-2.47`) | `L27.MLP` (`-2.47` / tot `-2.47`)、`L26.H7` (`+1.82` / tot `+0.99`)、`L23.H4` (`+1.43` / tot `+0.35`)、`L26.H3` (`+1.30` / tot `+0.74`)、`L23.H2` (`+1.25` / tot `+0.86`) | `L22.H5` → `L26.ATTN` (`-2.39`)；`L18.H3` → `L23.ATTN` (`+1.61`)；`L21.H11` → `L26.ATTN` (`+1.96`) |

![Total and direct attention-head effects by layer](figures/fig_v3_m1_3_head_vs_path_patching.svg)

Both correlations were about 0.40. L22.H5 had negative total effect, L18.H3 and L21.H11 positive effects, and all three small direct effects. One-hop probes implicated attention receivers in L23 or L26. L27.MLP showed equal effects, consistent with no subsequent decoder block. The results support indirect influence without proving unique paths or linear additivity.

## Five Balanced seeds and the seed 2026 anomaly

The Logit Lens in `extract_dec_pos_cache` applies final normalization and vocabulary projection at each depth. Here L0 is the input and L28 the final output, offset by one from zero-based component labels. Means cover paired missing-argument items in `natgen_ortho_v3` for all seeds.

| Seed (1.5B Balanced) | L0 (pos_1) | L14 (pos_1) | L20 (pos_1) | L24 (pos_1 / pos_2) | Final L28 (pos_1 / pos_2) | L28 difference (pos_1 − pos_2) |
|---:|---:|---:|---:|---:|---:|---:|
| `17` | `-8.44` | `+1.64` | `+2.11` | `-2.48 / -0.86` | `+3.07 / +3.37` | `-0.31` |
| `42` | `-8.44` | `+0.57` | `+3.25` | `+3.60 / +4.14` | `+5.90 / +5.81` | `+0.09` |
| `73` | `-8.44` | `+1.30` | `+2.07` | `+1.21 / +1.10` | `+5.02 / +4.56` | `+0.46` |
| `101` | `-8.44` | `+0.82` | `+1.65` | `+4.49 / +4.64` | `+5.99 / +5.87` | `+0.12` |
| **`2026`** | `-8.44` | `+1.24` | `+1.90` | `-3.02 / -1.57` | `+0.23 / +1.11` | `-0.88` |

![Position-1 trajectories across seeds and position effects across model sizes](figures/fig_v3_m1_4_seed2026_and_scale.svg)

Seed 2026 fell from +1.90 at L20, within the other seeds’ range, to −3.02 at L24. At L28 it recovered only to +0.23 versus +3.07 to +5.99 elsewhere. Seed 17 also went negative at L24 before reaching +3.07. A temporary dip is insufficient to explain failure.

**Exploratory intervention.** At Dev-selected L17, a 1.5× shift recovered 10 of 72 position-1 cases with zero regressions. Three-way accuracy rose from 52.8% to 66.7%. Both measurements use first-token decisions and cannot be compared directly with full greedy generation in the [seed study](seed_sensitivity.en.md). This seed was selected after observing the anomaly. Cross-seed benefit and call safety remain unverified.

## What remains unresolved

- Same-item, deranged, reverse and random-basis controls support a position-related displacement affecting action choice. Side effects show overlap with clarification. Downstream attention can mediate large total effects.
- Late readouts as an explanation for seed 2026 and transfer across models remain open. Most interventions use one or two seeds. Generalization to other tasks, training distributions and end-to-end tool use is untested.

## Reproduction and numerical precision

[Public results](results_v3_m1_public.json) · [Experiment code](../scripts/run_v3_m1_causal_subspace.py) · [Seed analysis](seed_sensitivity.en.md)

`python scripts/build_v3_m1_public_report.py --verify-report`

[CPU tests](../tests/test_v3_m1_causal_subspace.py) cover full-rank donor recovery, mean versus centered directions, factorial decomposition, identity controls, synthetic direct and total effects, split isolation, derangements, cohorts, continuous bootstrap and rank correlation. Public checks cover privacy, tables and figures. Local checks recompute summaries from cached data.

The snapshot records adapter SHA-256 hashes. The frozen-model experiments took 17,177 GPU seconds. BF16 KV caching at L14 differed from full forward passes by at most 0.125 both with and without intervention, below tolerance 0.15. Small identity-patch drift matters near ties.
