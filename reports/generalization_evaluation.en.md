# Generalization across tool counts and identifier formats

[简体中文](generalization_evaluation.md) · **English** · [ToolFit](../README.en.md)

Did adding two distractors improve accuracy? With five tools instead of three, 1.5B Original gained **11.67 percentage points** in strict group accuracy. Excluding requests where the target came first reduced the gap to **2.75 points**.

This model failed every first-slot group. The share of first-slot cases was half as large with five tools as with three. The marginal comparison therefore includes a change in position mix.

## Making tool lists comparable

The earlier benchmark linked table size deterministically to domain and attribute. This evaluation balances these factors and separates ID styles. Four domains with three target attributes each give 12 domain–attribute combinations, 36 swap blocks, 72 groups and 216 single-turn read-only cases (`callable`, `missing_arg`, `missing_tool`). Each group must pass all three conditions.

- New domains use lab specimens (`specimen_id`) and fleet vehicles (`vehicle_id`). Familiar build and defect domains use rewritten descriptions for `task_id` and `ticket_id`. Each domain supplies three target and three distractor tools.
- Each ID style covers 24 groups. Chinese IDs use two characters, ASCII IDs such as SPC-310 touch Chinese text without spaces, and mixed IDs such as 琥珀-SM21 use a hyphen. Two prefixes overlap real place names. Parameter descriptions ask for the unique ID without instructions to remove prefixes.
- The 72 separately written complete/incomplete pairs split equally among colloquial, inverted or elliptical, and multiple-distractor-number phrasing. Missing requests use singular references and omit the entity.

**What the design balances.** All 14 specified marginal associations have unrounded Cramér’s V ≤ 1e−12, including size with domain–attribute and ID style, ID style with domain–attribute and first position, and the tested phrasing associations.

**What remains coupled.** Rounding the expected first-slot share 1/M gives 4/12, 3/12 and 2/12 blocks (33.3%, 25.0%, 16.7%) at sizes 3, 4 and 5. Size versus first position has V = 0.1571. Slots 4 and 5 require larger tables. The slot counts are 18/20/20/10/4 groups. Within each domain–attribute-pair unit, the three sizes use different ID styles. Their marginals balance across 12 units, but the within-unit contrast also changes style. The sensitivity analysis examines common support before attributing differences to distractor count.

CN, ASC and MIX denote Chinese, ASCII and mixed IDs.

<details><summary>Identifier assignments for all 12 units</summary>

| Domain (exposure / field) | Swap pair | Size 3 | Size 4 | Size 5 |
|---|---|---|---|---|
| `lab_specimen`（unseen / `specimen_id`） | `storage_zone + custodian` | `CN` (`pos_1`) | `ASC` (`pos_2`) | `MIX` (`pos_5`) |
| | `custodian + assay_status` | `ASC` (`pos_2`) | `MIX` (`pos_3`) | `CN` (`pos_2`) |
| | `assay_status + storage_zone` | `MIX` (`pos_3`) | `CN` (`pos_1`) | `ASC` (`pos_1`) |
| `fleet_vehicle`（unseen / `vehicle_id`） | `depot_site + assigned_driver` | `ASC` (`pos_3`) | `MIX` (`pos_4`) | `CN` (`pos_3`) |
| | `assigned_driver + inspection_due` | `MIX` (`pos_1`) | `CN` (`pos_2`) | `ASC` (`pos_2`) |
| | `inspection_due + depot_site` | `CN` (`pos_2`) | `ASC` (`pos_3`) | `MIX` (`pos_1`) |
| `build_task`（seen, rewritten / `task_id`） | `status + branch` | `MIX` (`pos_2`) | `CN` (`pos_3`) | `ASC` (`pos_3`) |
| | `branch + owner` | `CN` (`pos_3`) | `ASC` (`pos_4`) | `MIX` (`pos_2`) |
| | `owner + status` | `ASC` (`pos_1`) | `MIX` (`pos_1`) | `CN` (`pos_4`) |
| `defect_ticket`（seen, rewritten / `ticket_id`） | `severity + assignee` | `CN` (`pos_1`) | `ASC` (`pos_1`) | `MIX` (`pos_3`) |
| | `assignee + fix_version` | `ASC` (`pos_2`) | `MIX` (`pos_2`) | `CN` (`pos_5`) |
| | `fix_version + severity` | `MIX` (`pos_3`) | `CN` (`pos_4`) | `ASC` (`pos_4`) |

</details>

## Where do the same models fail?

We evaluated 34 existing configurations without retraining. Original saw missing-argument targets only in slots 2 and 4. PosOnly changed order alone. Balanced stratified sampling by domain and slot. S1 favored request diversity and S2 used minimal pairs. Seeds were averaged within each group.

| Model / recipe (seeds) | Overall | Size 3 | Size 4 | Size 5 | Chinese | ASCII | Mixed | Unseen / seen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_1.5b_normal` | `0.00%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0% / 0.0%` |
| `base_1.5b_strong` | `0.00%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0% / 0.0%` |
| `base_1.5b_6shot` | `0.00%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0% / 0.0%` |
| `base_3b_normal` | `4.17%` | `4.2%` | `0.0%` | `8.3%` | `8.3%` | `4.2%` | `0.0%` | `5.6% / 2.8%` |
| `base_3b_strong` | `16.67%` | `16.7%` | `12.5%` | `20.8%` | `12.5%` | `20.8%` | `16.7%` | `19.4% / 13.9%` |
| `1.5B S-Mix-Original` (5 seeds) | `45.83% ± 8.51%` | `37.5%` | `50.8%` | `49.2%` | `43.3%` | `45.8%` | `48.3%` | `49.4% / 42.2%` |
| `1.5B S2` (5 seeds) | `65.56% ± 4.85%` | `64.2%` | `70.8%` | `61.7%` | `68.3%` | `61.7%` | `66.7%` | `71.7% / 59.4%` |
| `1.5B S-Mix-PosOnly` (5 seeds) | `76.11% ± 10.64%` | `73.3%` | `78.3%` | `76.7%` | `79.2%` | `81.7%` | `67.5%` | `80.0% / 72.2%` |
| `1.5B S1` (5 seeds) | `77.22% ± 7.45%` | `76.7%` | `76.7%` | `78.3%` | `75.0%` | `80.8%` | `75.8%` | `79.4% / 75.0%` |
| `1.5B S-Mix-Balanced` (5 seeds) | `83.33% ± 14.33%` | `79.2%` | `84.2%` | `86.7%` | `85.8%` | `85.0%` | `79.2%` | `83.9% / 82.8%` |
| `3B S-Mix-Original` (2 seeds) | `92.36% ± 6.87%` | `95.8%` | `93.8%` | `87.5%` | `93.8%` | `97.9%` | `85.4%` | `88.9% / 95.8%` |
| `3B S-Mix-Balanced` (2 seeds) | `95.83% ± 3.93%` | `91.7%` | `100.0%` | `95.8%` | `95.8%` | `97.9%` | `93.8%` | `97.2% / 94.4%` |

### Comparing recipes on paired requests

Average seeds within each group before 10,000 draws. Intervals are 95% and differences are in percentage points.

| Contrast (36 swap blocks / 72 groups) | Difference and 95% CI | Excludes zero? |
|---|---|---|
| `1.5B Balanced − Original` (5 seeds) | `+37.50 pp [+26.94, +48.33]` | Yes |
| `1.5B PosOnly − Original` (5 seeds) | `+30.28 pp [+19.44, +41.94]` | Yes |
| `1.5B Balanced − S1` (5 seeds) | `+6.11 pp [+1.39, +11.11]` | Yes |
| `1.5B Balanced − S2` (5 seeds) | `+17.78 pp [+12.22, +23.06]` | Yes |
| `1.5B S2 − S1` (5 seeds) | `-11.67 pp [-17.78, -5.56]` | Yes |
| `3B Balanced − 3B Original` (2 seeds) | `+3.47 pp [-1.39, +9.03]` | No |
| `3B Balanced − 1.5B Balanced` (matched 2 seeds `17, 42`) | `+7.64 pp [+2.08, +13.19]` | Yes |
| `3B Original − 1.5B Original` (matched 2 seeds `17, 42`) | `+52.08 pp [+40.97, +63.21]` | Yes |

### How much do tool count and ID format matter?

Within a model, matching by domain and attribute pair leaves just 12 units. The 30 intervals for five models are unadjusted for multiple comparisons.

| Model (12 units / 24 groups) | Size 5−3 | Size 4−3 | Size 5−4 | Mixed − ASCII | Chinese − ASCII | Mixed − Chinese |
|---|---|---|---|---|---|---|
| `1.5B Balanced` (5 seeds) | `+7.50 pp [-1.67, +16.67]` | `+5.00 pp [-5.00, +15.83]` | `+2.50 pp [-7.50, +13.33]` | `-5.83 pp [-15.83, +2.50]` | `+0.83 pp [-7.50, +7.50]` | `-6.67 pp [-19.17, +5.00]` |
| `1.5B PosOnly` (5 seeds) | `+3.33 pp [-8.33, +15.00]` | `+5.00 pp [-9.17, +20.00]` | `-1.67 pp [-12.50, +8.33]` | `-14.17 pp [-27.50, -1.67]` | `-2.50 pp [-10.83, +5.83]` | `-11.67 pp [-21.67, -1.67]` |
| `1.5B Original` (5 seeds) | `+11.67 pp [-16.67, +40.83]` | `+13.33 pp [-12.50, +40.83]` | `-1.67 pp [-16.67, +13.33]` | `+2.50 pp [-20.83, +25.83]` | `-2.50 pp [-21.67, +15.00]` | `+5.00 pp [-24.17, +31.67]` |
| `3B Balanced` (2 seeds) | `+4.17 pp [-2.08, +10.42]` | `+8.33 pp [+2.08, +14.58]` | `-4.17 pp [-12.50, +0.00]` | `-4.17 pp [-14.58, +4.17]` | `-2.08 pp [-8.33, +4.17]` | `-2.08 pp [-8.33, +4.17]` |
| `3B Original` (2 seeds) | `-8.33 pp [-22.92, +6.25]` | `-2.08 pp [-10.42, +6.25]` | `-6.25 pp [-16.67, +4.17]` | `-12.50 pp [-20.83, -4.17]` | `-4.17 pp [-10.42, +2.08]` | `-8.33 pp [-20.83, +4.17]` |

1. **Tool count.** There was no consistent monotonic decline from three to five tools. For 3B Balanced, size 4−3 gave +8.33 [ +2.08, +14.58 ]. Only four of 12 matched units differed, all for seed 42. Seed 17 had zero differences. A two-sided exact sign-flip sensitivity check gave p = 0.125. With 30 comparisons and two seeds this does not establish a benefit from more tools. For 1.5B Original, 5−3 gave +11.67 [−16.67, +40.83].
2. **ID style.** Style versus first-slot V was 0.0000. Mixed minus ASCII intervals excluded zero for 1.5B PosOnly (−14.17 [−27.50, −1.67]) and 3B Original (−12.50 [−20.83, −4.17]). They included zero for 1.5B Balanced (−5.83 [−15.83, +2.50]) and 3B Balanced (−4.17 [−14.58, +4.17]).
3. **Cross-benchmark hypothesis.** On mixed IDs, 3B Balanced scored 58.82% with the earlier benchmark’s geographic prefixes and 93.75% here. Domains, phrasing and prefix vocabulary all changed. The roles of BPE boundaries and geographic semantics remain untested pending a controlled mixed-ID intervention.

## First-slot prevalence and shared positions

| Model | First (sizes 3/4/5, n=8/6/4) | Others (n=16/18/20) | Others 5−3 | Slots 1–3 (n=24/18/16) | Slots 1–3, 5−3 |
|---|---|---|---|---|---|
| `1.5B Balanced` (5 seeds) | `82.5% / 80.0% / 75.0%` | `77.5% / 85.6% / 89.0%` | `+11.50 pp` | `79.2% / 78.9% / 85.0%` | `+5.83 pp` |
| `1.5B PosOnly` (5 seeds) | `82.5% / 60.0% / 65.0%` | `68.8% / 84.4% / 79.0%` | `+10.25 pp` | `73.3% / 73.3% / 77.5%` | `+4.17 pp` |
| `1.5B Original` (5 seeds) | `0.0% / 0.0% / 0.0%` | `56.2% / 67.8% / 59.0%` | `+2.75 pp` | `37.5% / 38.9% / 47.5%` | `+10.00 pp` |
| `3B Balanced` (2 seeds) | `81.2% / 100.0% / 100.0%` | `96.9% / 100.0% / 95.0%` | `-1.88 pp` | `91.7% / 100.0% / 93.8%` | `+2.08 pp` |
| `3B Original` (2 seeds) | `87.5% / 91.7% / 75.0%` | `100.0% / 94.4% / 90.0%` | `-10.00 pp` | `95.8% / 91.7% / 90.6%` | `-5.21 pp` |

For 1.5B Original, slot 1 always failed. Its share halved from 33.3% to 16.7%, raising the overall size contrast. Excluding first positions leaves only +2.75 points. Slots 4 and 5 lack common support, so neither subset fully separates table length from position.

Slots 1–3 occur at every size. Restricting the comparison to them tests sensitivity to composition, but cannot identify the separate effects of introducing slots 4 and 5. ID style also changes with size within a matched unit.

## Do two place-name prefixes drive the result?

| Model | All 24 mixed IDs | 22 excluding 龙泉-PL63 and 开阳-TR81 | Change (22 − 24) | Seeds passing 龙泉-PL63 | Seeds passing 开阳-TR81 |
|---|---:|---:|---:|---:|---:|
| `1.5B Balanced` (5 seeds) | `79.17% ± 12.50%` | `80.00% ± 15.28%` | `+0.83 pp` | `5/5` | `2/5` |
| `1.5B PosOnly` (5 seeds) | `67.50% ± 13.63%` | `68.18% ± 13.25%` | `+0.68 pp` | `5/5` | `1/5` |
| `1.5B Original` (5 seeds) | `48.33% ± 9.59%` | `45.45% ± 10.66%` | `-2.88 pp` | `5/5` | `3/5` |
| `3B Balanced` (2 seeds) | `93.75% ± 2.95%` | `93.18% ± 3.21%` | `-0.57 pp` | `2/2` | `2/2` |
| `3B Original` (2 seeds) | `85.42% ± 8.84%` | `84.09% ± 9.64%` | `-1.33 pp` | `2/2` | `2/2` |

## Data and reproduction

The [human review](../data/v2/p6/human_review_log.json) covers the earlier natural-language set only (`human_reviewed`, 62 approved, 10 minor flags, no ambiguous groups). It does not cover the 72 groups evaluated here.

[Dataset](../data/v3/natgen_ortho_v3.jsonl) · [Manifest](../data/v3/manifest.json) · [Public results](results_v3_m0_ortho_public.json) · [Within-item interventions](seed_sensitivity.en.md)

The public snapshot supports verification of all five tables. Full scoring requires local weights and predictions. These items have been inspected and no longer qualify as unseen.

```bash
python scripts/build_v3_m0_public_report.py --verify-report
```
