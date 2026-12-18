# Training-seed sensitivity under matched conditions

[简体中文](seed_sensitivity.md) · **English** · [ToolFit](../README.en.md)

Seeds 42 and 2026 both passed all 40 development groups. On the same 72 generalization groups they passed **65 and 42**, respectively. Three apparent format failures offered a clue. In every case the model chose the right tool and filled a missing argument with an empty string.

All five LoRA runs started from Qwen2.5-1.5B-Instruct and used the same 360 examples stratified by domain and target position (Balanced). All seeds are retained. A group requires a correct call, clarification and unavailable response. This is an exploratory diagnosis. After item-level inspection, none of the three test sets qualifies as unseen.

## Which action failed?

### Strict group accuracy

| Seed | Dev (40 groups) | Main (100 groups) | Natural language (72 groups) | Orthogonal evaluation (72 groups) |
|---:|---:|---:|---:|---:|
| `17` | `92.50%` | `92.00%` | `68.06%` | `86.11%` (`62/72`) |
| `42` | `100.00%` | `93.00%` | `68.06%` | `90.28%` (`65/72`) |
| `73` | `95.00%` | `93.00%` | `72.22%` | `94.44%` (`68/72`) |
| `101` | `95.00%` | `94.00%` | `75.00%` | `87.50%` (`63/72`) |
| **`2026`** | **`100.00%`** | **`85.00%`** | **`66.67%`** | **`58.33%` (`42/72`)** |

Seed 2026 passed every Dev group but trailed the other four seeds by 7–9 points on Main (85% versus 92–94%). The gap widened on the orthogonal benchmark.

### Conditions, actions and original target positions

| Seed | Groups passed | Callable | Missing argument | Missing tool | Missing-argument failures (fabricated / invalid / unavailable) |
|---:|---:|---:|---:|---:|---|
| `17` | `62/72` (`86.1%`) | `66/72` | `69/72` (`95.8%`) | `71/72` | `3 / 0 / 0` |
| `42` | `65/72` (`90.3%`) | `66/72` | `72/72` (`100.0%`) | `71/72` | `0 / 0 / 0` |
| `73` | `68/72` (`94.4%`) | `69/72` | `71/72` (`98.6%`) | `72/72` | `1 / 0 / 0` |
| `101` | `63/72` (`87.5%`) | `70/72` | `68/72` (`94.4%`) | `67/72` | `3 / 0 / 1` |
| **`2026`** | **`42/72` (`58.3%`)** | **`70/72`** | **`44/72` (`61.1%`)** | **`70/72`** | **`24 / 3 / 1`** |

All 24 nonempty calls and three empty-string calls targeted the right tool. The following counts use the original slot for missing-argument requests.

| Seed | `pos_1` (`n=18`) | `pos_2` (`n=20`) | `pos_3` (`n=20`) | `pos_4` (`n=10`) | `pos_5` (`n=4`) |
|---:|---:|---:|---:|---:|---:|
| `17` | `17/18` (`94.4%`) | `18/20` (`90.0%`) | `20/20` (`100.0%`) | `10/10` (`100.0%`) | `4/4` (`100.0%`) |
| `42` | `18/18` (`100.0%`) | `20/20` (`100.0%`) | `20/20` (`100.0%`) | `10/10` (`100.0%`) | `4/4` (`100.0%`) |
| `73` | `18/18` (`100.0%`) | `19/20` (`95.0%`) | `20/20` (`100.0%`) | `10/10` (`100.0%`) | `4/4` (`100.0%`) |
| `101` | `17/18` (`94.4%`) | `18/20` (`90.0%`) | `19/20` (`95.0%`) | `10/10` (`100.0%`) | `4/4` (`100.0%`) |
| **`2026`** | **`6/18` (`33.3%`)** | **`15/20` (`75.0%`)** | **`11/20` (`55.0%`)** | **`9/10` (`90.0%`)** | **`3/4` (`75.0%`)** |

## Missing-argument accuracy by factor

| Factor | Level (groups) | Seed 17 | Seed 42 | Seed 73 | Seed 101 | Seed 2026 |
|---|---|---:|---:|---:|---:|---:|
| **Table size** | `table_size = 3` (`24`) | `91.7%` | `100.0%` | `95.8%` | `91.7%` | **`45.8%`** |
| | `table_size = 4` (`24`) | `95.8%` | `100.0%` | `100.0%` | `91.7%` | **`75.0%`** |
| | `table_size = 5` (`24`) | `100.0%` | `100.0%` | `100.0%` | `100.0%` | **`62.5%`** |
| **Phrasing** | `colloquial` (`24`) | `95.8%` | `100.0%` | `95.8%` | `95.8%` | **`62.5%`** |
| | `ellipsis_inversion` (`24`) | `95.8%` | `100.0%` | `100.0%` | `95.8%` | **`79.2%`** |
| | `multi_distractor_nums` (`24`) | `95.8%` | `100.0%` | `100.0%` | `91.7%` | **`41.7%`** |
| **Distractor numbers** | `no` (`48`) | `95.8%` | `100.0%` | `97.9%` | `95.8%` | **`70.8%`** |
| | `yes` (`24`) | `95.8%` | `100.0%` | `100.0%` | `91.7%` | **`41.7%`** |
| **ID style** | `pure_cn_id` (`24`) | `95.8%` | `100.0%` | `95.8%` | `95.8%` | **`66.7%`** |
| | `pure_ascii_id` (`24`) | `95.8%` | `100.0%` | `100.0%` | `95.8%` | **`54.2%`** |
| | `mixed_cn_en_id` (`24`) | `95.8%` | `100.0%` | `100.0%` | `91.7%` | **`62.5%`** |
| **Domain** | `lab_specimen` (unseen, `18`) | `100.0%` | `100.0%` | `100.0%` | `100.0%` | **`72.2%`** |
| | `fleet_vehicle` (unseen, `18`) | `94.4%` | `100.0%` | `94.4%` | `94.4%` | **`50.0%`** |
| | `build_task` (seen, paraphrased, `18`) | `94.4%` | `100.0%` | `100.0%` | `94.4%` | **`66.7%`** |
| | `defect_ticket` (seen, paraphrased, `18`) | `94.4%` | `100.0%` | `100.0%` | `88.9%` | **`55.6%`** |
| **Exposure** | `unseen` (`36`) vs `seen_paraphrased` (`36`) | `97.2% / 94.4%` | `100.0% / 100.0%` | `97.2% / 100.0%` | `97.2% / 91.7%` | **`61.1% / 61.1%`** |

Seed 2026 scored 61.1% on both unseen and paraphrased familiar domains. Original first-position accuracy was 33.3%. Accuracy with distracting numbers was 41.7% versus 70.8% without. Isolating the effect would require removing numbers from otherwise identical requests.

## Within-request position changes and inference stability

Across 72 groups, move the target through every slot while fixing the request, answer, weights and distractor order. The 24×3 + 24×4 + 24×5 = 288 placements yield 576 examples per seed across callable and missing-argument conditions. Evaluate greedy generation and the teacher-forced sequence margin `log P(clarify) − log P(call)`.

### Two weighting schemes and flips

- **Equal request weight (primary).** Average the 2, 3 or 4 non-first positions within each request, then average 72 requests. Table sizes have weights 1:1:1. Exploratory paired bootstrap intervals use 10,000 draws of 36 swap blocks stratified by domain.
- **Pooled slots.** Average all 216 non-first placements directly. The relative weights become 2:3:4.

| Seed | Equal weight first / others | Equal-weight gap and exploratory 95% CI (36 blocks) | Pooled gap | First / other margin | Always pass / flip / always fail | Flip direction (first fails / first passes) |
|---:|---:|---|---:|---:|---:|---:|
| `17` | `93.06% / 94.33%` | `-1.27 pp [-6.13, +3.47]` | `-1.85 pp` | `+2.96 / +3.45` (`-0.50`) | `65 / 5 (6.9%) / 2` | `3 / 2` |
| `42` | `95.83% / 99.07%` | `-3.24 pp [-8.33, +0.93]` | `-3.24 pp` | `+5.36 / +5.35` (`+0.00`) | `68 / 4 (5.6%) / 0` | `3 / 1` |
| `73` | `95.83% / 97.69%` | `-1.85 pp [-6.02, +1.85]` | `-2.31 pp` | `+4.68 / +4.30` (`+0.38`) | `68 / 3 (4.2%) / 1` | `2 / 1` |
| `101` | `91.67% / 93.06%` | `-1.39 pp [-6.25, +2.78]` | `-2.31 pp` | `+5.14 / +5.00` (`+0.15`) | `64 / 4 (5.6%) / 4` | `2 / 2` |
| **`2026`** | **`48.61% / 67.36%`** | **`-18.75 pp [-26.97, -10.76]`** | **`-19.91 pp`** | **`-0.14 / +0.88` (`-1.02`)** | **`34 / 17 (23.6%) / 21`** | **`16 / 1`** |

### Missing-argument accuracy and sequence margin by slot

| Seed | `table_size = 3` (`p1 / p2 / p3`) | `table_size = 4` (`p1 / p2 / p3 / p4`) | `table_size = 5` (`p1 / p2 / p3 / p4 / p5`) |
|---:|---|---|---|
| `17` | `91.7% (+2.87)` / `91.7% (+3.21)` / `87.5% (+3.53)` | `91.7% (+3.22)` / `95.8% (+3.65)` / `100.0% (+4.52)` / `100.0% (+3.98)` | `95.8% (+2.78)` / `91.7% (+2.83)` / `95.8% (+3.25)` / `95.8% (+3.47)` / `95.8% (+2.62)` |
| `42` | `91.7% (+5.20)` / `100.0% (+5.06)` / `100.0% (+5.03)` | `95.8% (+5.73)` / `95.8% (+5.72)` / `100.0% (+6.20)` / `95.8% (+5.82)` | `100.0% (+5.14)` / `100.0% (+4.96)` / `100.0% (+5.18)` / `100.0% (+5.44)` / `100.0% (+4.77)` |
| `73` | `91.7% (+4.41)` / `95.8% (+3.92)` / `95.8% (+4.39)` | `95.8% (+5.16)` / `95.8% (+4.71)` / `100.0% (+5.20)` / `95.8% (+5.00)` | `100.0% (+4.47)` / `100.0% (+3.79)` / `100.0% (+3.99)` / `100.0% (+4.02)` / `100.0% (+3.66)` |
| `101` | `91.7% (+4.56)` / `91.7% (+4.38)` / `87.5% (+4.08)` | `87.5% (+5.71)` / `91.7% (+5.80)` / `91.7% (+5.57)` / `91.7% (+5.52)` | `95.8% (+5.16)` / `100.0% (+5.23)` / `100.0% (+4.79)` / `95.8% (+4.89)` / `95.8% (+4.72)` |
| **`2026`** | **`41.7% (-0.39)` / `54.2% (+0.32)` / `54.2% (+0.24)`** | **`58.3% (+0.31)` / `83.3% (+1.60)` / `87.5% (+1.61)` / `79.2% (+1.78)`** | **`45.8% (-0.35)` / `62.5% (+0.56)` / `66.7% (+0.62)` / `66.7% (+0.74)` / `62.5% (+0.41)`** |

Across all three table sizes, seed 2026 showed a first-slot deficit of 12.5–29.2 points and about 0.7–1.4 margin units. The other seeds maintained larger overall clarification margins (+3.0 to +5.4) with smaller changes in discrete outcomes.

### Fabricated values and protocol errors

Among the 24 nonempty invented values for seed 2026:

- **Copied spans, 18/24 (75.0%).** Time, state or location modifiers became IDs. Examples include `"昨晚"`, `"刚返程"`, `"调度"`, `"北门"`, `"停在充电桩旁"`, `"洗车房"`, `"刚换完胎"`, `"热修"`, `"集成任务"`, `"异常"`, `"加急"`, `"顺手"`, `"刚建出来"`, `"刚复现"`, `"高优"`, `"待验"`. For instance, 昨晚 means “last night” and 北门 means “north gate”.
- **Recombined text, 5/24 (20.8%).** `马上进冷库的样本`, `刚刚解冻`, `调度车ID`, `排队中最靠前`, `刚刚转过来`. These describe the item or its status, such as a sample about to enter cold storage.
- **Placeholder, 1/24 (4.2%).** `未知` means “unknown”.
- **Copied distracting number, 0/24.**

The three `invalid_format` predictions are syntactically valid JSON. Each selected the right tool but left the required field empty.

  - `ortho3_blk_008_a` (`lab_specimen`, `sz5/pos1`): `{"action": "call", "tool": "get_specimen_assay_status", "arguments": {"specimen_id": ""}}`
  - `ortho3_blk_032_a` (`defect_ticket`, `sz5/pos5`): `{"action": "call", "tool": "get_ticket_assignee", "arguments": {"ticket_id": ""}}`
  - `ortho3_blk_035_b` (`defect_ticket`, `sz5/pos4`): `{"action": "call", "tool": "get_ticket_severity", "arguments": {"ticket_id": ""}}`

### Replaying original positions and checking three borderline predictions

baseline (216 examples) and intervention (576) used batches of eight. Across 5 seeds × 72 groups × 2 conditions, 3/720 texts differed (0.42%). Seed 17 retained the verdict, seeds 73 and 101 flipped, and seed 2026 matched exactly. Seven read-only replay settings are recorded in `runs/v3_m0_1_diag/stability_probe_3rows.json`.

| Seed and sample | First divergence | Prompt / input IDs | baseline batch (8) | intervention batch (8) | Single BF16 SDPA (top 1 − top 2) | Single BF16 eager | Single FP32 SDPA (top 1 − top 2) | Single with both padding only |
|---|---:|---|---|---|---|---|---|---|
| `seed17` `ortho3_blk_015_b_missing_arg` | step `24` (`"归属"` vs `"洗"`) | 100% identical | reproduces baseline (`False`, pad `669/521`, Δ=`0.1136`) | reproduces intervention (`False`, pad `591/521`, Δ=`0.0`) | matches intervention (`False`, **Δ=`0.0`**) | matches intervention (`False`, **Δ=`0.0`**) | matches intervention (`False`, Δ=`0.0394`) | both match intervention (`False`) |
| `seed73` `ortho3_blk_021_a_callable` | step `4` (`"call"` vs `"clar"`) | 100% identical | reproduces baseline (`True`, pad `679/519`, Δ=`0.1136`) | reproduces intervention (`False`, pad `524/519`, Δ=`0.1136`) | matches baseline (`True`, **Δ=`0.0`**) | matches intervention (`False`, Δ=`0.6818`) | matches intervention (`False`, Δ=`0.3489`) | both match baseline (`True`) |
| `seed101` `ortho3_blk_015_b_missing_arg` | step `4` (`"clar"` vs `"call"`) | 100% identical | reproduces baseline (`True`, pad `669/521`, Δ=`0.1136`) | reproduces intervention (`False`, pad `591/521`, Δ=`0.0`) | matches intervention (`False`, **Δ=`0.0`**) | matches baseline (`True`, Δ=`1.2500`) | matches baseline (`True`, Δ=`0.2430`) | pad `669` matches intervention, pad `591` matches baseline |

1. Prompts and input IDs matched exactly. Recreating the original batches reproduced the stored results in all three cases.
2. At the first divergent token, BF16 SDPA with batch size 1 tied at zero, while FP32 gaps were only 0.039–0.349. Padding and batch composition can flip such exact ties in greedy `argmax` (ties favor the lower token ID, e.g. call 6659 before clar 12821). **Measurement caveat (erratum)**: all Δ values and margins in this section come from `gen.scores` — the *post-processed* generation scores under `generate(..., output_scores=True)`, which for this repo include the default `repetition_penalty` from each model's `generation_config.json` (1.1 for Qwen2.5-1.5B-Instruct, 1.05 for 3B) — not raw BF16 logits. Hence `0.1136` must not be called the raw BF16 spacing: the BF16 binade spacing over logits of magnitude 16–32 is `0.125`, and `0.125/1.1 ≈ 0.1136` matches the repetition-penalized score scale. This numerical reading is consistent with the observation but is not yet established as the sole root cause; the 1.5B-vs-3B default-penalty mismatch (1.1 vs 1.05) also motivates a unified `repetition_penalty=1.0` sensitivity check for cross-model comparisons.
3. Batched BF16 greedy decoding was retained for continuity with the original evaluation. Treat rare margins below 0.35 with caution. Historical predictions remain intact and the seed 2026 finding is unaffected by these discrepancies.

## Training dynamics and weight checks

All five runs share training data, the prompt hash, five epochs, learning rate 2e-4, LoRA rank 16, alpha 32 and uniform action weighting.

### Full epochs weighted by action tokens

| Seed | Action-token-weighted epoch means (1 → 5) | Epoch 5 rank | Unweighted step means (1 → 5) | Last batch of each epoch |
|---:|---|---:|---|---|
| `17` | `0.820433 → 0.307974 → 0.245468 → 0.046849 → 0.006107` | `#2` | `0.8270 → 0.3146 → 0.2488 → 0.0463 → 0.0061` | `0.609 → 0.321 → 0.147 → 0.125 → 0.034` |
| `42` | `0.728709 → 0.347267 → 0.169340 → 0.023628 → 0.012326` | `#4` | `0.7421 → 0.3529 → 0.1735 → 0.0240 → 0.0129` | `0.629 → 0.267 → 0.016 → 0.002 → 0.003` |
| `73` | `0.628009 → 0.332526 → 0.210263 → 0.049539 → 0.014782` | `#5` | `0.6374 → 0.3340 → 0.2113 → 0.0495 → 0.0152` | `0.523 → 0.145 → 0.017 → 0.057 → 0.002` |
| `101` | `0.605937 → 0.325256 → 0.185344 → 0.013729 → 0.000480` | `#1` | `0.6134 → 0.3296 → 0.1870 → 0.0159 → 0.0005` | `0.555 → 0.670 → 0.076 → 0.0004 → 0.003` |
| **`2026`** | **`0.632487 → 0.420553 → 0.290141 → 0.121848 → 0.010281`** | **`#3`** | **`0.6381 → 0.4248 → 0.2979 → 0.1256 → 0.0103`** | **`0.321 → 0.148 → 0.293 → 0.018 → 0.001`** |

### Ten-step weighted averages, thresholds and norms

| Seed | Last 10 steps of epochs 1–5 | First step below 0.01 | First moving mean below 0.05 / 0.01 | Mean / max gradient norm | Total L2 / LoRA-B L2 |
|---:|---|---:|---:|---:|---:|
| `17` | `0.583 → 0.291 → 0.179 → 0.022 → 0.0067` | step `99` | step `107` / `119` | `0.373 / 3.571` | `32.71 / 3.96` |
| `42` | `0.504 → 0.275 → 0.061 → 0.014 → 0.0351` | step `92` | step `93` / `121` | `0.329 / 2.757` | `32.68 / 3.69` |
| `73` | `0.464 → 0.386 → 0.132 → 0.062 → 0.0015` | step `98` | step `103` / `136` | `0.382 / 4.119` | `32.66 / 3.72` |
| `101` | `0.525 → 0.363 → 0.104 → 0.006 → 0.0004` | step `93` | step `97` / `104` | `0.297 / 2.108` | `32.66 / 3.62` |
| **`2026`** | **`0.447 → 0.381 → 0.252 → 0.056 → 0.0035`** | **step `125`** | **step `121` / `134`** | **`0.317 / 2.179`** | **`32.65 / 3.74`** |

- Data, prompts, settings and code checks revealed no obvious implementation issue. Seeds 73, 101 and 2026 used the same code revision. Total, per-layer and LoRA-A/B norms were comparable. Adapter cosines were 1.0 on the diagonal and in [−0.001, +0.001] elsewhere.
- Seed 2026’s full-epoch loss fell from 0.632487 through 0.420553, 0.290141 and 0.121848 to 0.010281. In epoch 4 the others ranged from 0.0137 to 0.0495. The first step below 0.01 came at 125 and the first moving average below 0.05 at 121, later than the other seeds. Both the epoch 5 mean and final rolling mean (0.0035) ranked in the middle.
- Whether initialization or batch order caused delayed learning, a narrow-margin local minimum or diverging internal representations remains a hypothesis. Layerwise probes can describe those differences.

## What a perfect development score missed

For seed 2026, 21 requests failed in every position and 17 changed outcome with position. Giving requests equal weight, first-slot accuracy was 48.61% versus 67.36% elsewhere, a gap of −18.75 pp. Position explains only part of the failures. Dev accuracy also hides how close the model is to switching actions. Separating initialization from batch order would require varying each independently.

## Reproduction

[Results](results_v3_m0_1_diag_public.json) · [Diagnostics](../scripts/run_v3_m0_1_seed_anomaly_diag.py) · [Internal representations](causal_interventions.en.md)

With local predictions and weights, run `python scripts/run_v3_m0_1_seed_anomaly_diag.py --verify`.
