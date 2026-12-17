# ToolFit v2.1 | M0 execution and validation report

[简体中文](v2_1_m0_execution_report.md) · **English** · [ToolFit](../README.en.md)

> Three deliverables passed the checks on `feat/v2.1-m0-human-audit-ortho`. The researcher completed the 72-group NatGen V2 review. The new 216-item benchmark passed 14 orthogonality checks and both tokenizer audits. Evaluation covered 34 frozen v2.0.0 configurations, including SHA-256 verification of 29 adapter weight files. At the time of this report, merging and tagging awaited confirmation.

## 1. Branch and frozen assets

| Check | Recorded status |
|---|---|
| Branch | `feat/v2.1-m0-human-audit-ortho` |
| Base | `6fa1b53`, the 2026-12-16 review fixes on local main, before README update `0d79bce` |
| Previous branch | `feat/v2.1-human-audit-and-ortho` remained at `0d79bce`. No rebase, reset, force push or main push during the study |
| Roadmap | M0 branch updated to `feat/v2.1-m0-human-audit-ortho` in `docs/ROADMAP_V3.md` at `0a21841` |
| Data | All 56 / 56 historical files in `data/v1/` and `data/v2/` passed SHA256 checks (100% unchanged), including the pinned digest of `data/v2/p0/fewshot_exemplars.json` |
| Outputs | No changes to `runs/v1_*`, `runs/v2_*`, `reports/results_v2_public.json`, `reports/v2_report.md` or `reports/figures/*.svg` |
| New data | Dataset, metadata and manifest under `data/v3/` frozen before evaluation and left untouched |
| Privacy | No local absolute paths, private document terms, raw runs or model weights in the audited changes |

## 2. Deliverable 2 · Orthogonal benchmark

### 2.1 Graeco-Latin allocation and residual constraints

NatGen V2 linked table size deterministically to domain and attribute. Ortho V3 balances these factors and separates ID styles. Four domains with three target attributes each give 12 domain–attribute combinations, 36 swap blocks, 72 groups and 216 single-turn read-only cases (`callable`, `missing_arg`, `missing_tool`).

- New domains use lab specimens (`specimen_id`) and fleet vehicles (`vehicle_id`). Familiar build and defect domains use rewritten descriptions for `task_id` and `ticket_id`. Each domain supplies three target and three distractor tools.
- Each ID style covers 24 groups. Chinese IDs use two characters, ASCII IDs such as SPC-310 touch Chinese text without spaces, and mixed IDs such as 琥珀-SM21 use a hyphen. Two prefixes overlap real place names. Parameter descriptions ask for the unique ID without instructions to remove prefixes.
- The 72 separately written complete/incomplete pairs split equally among colloquial, inverted or elliptical, and multiple-distractor-number phrasing. Missing requests use singular references and omit the entity.

**What the design balances.** All 14 specified marginal associations have unrounded Cramér’s V ≤ 1e−12, including size with domain–attribute and ID style, ID style with domain–attribute and first position, and the tested phrasing associations.

**What remains coupled.** Rounding the expected first-slot share 1/M gives 4/12, 3/12 and 2/12 blocks (33.3%, 25.0%, 16.7%) at sizes 3, 4 and 5. Size versus first position has V = 0.1571. Slots 4 and 5 require larger tables. The slot counts are 18/20/20/10/4 groups. Within each domain–attribute-pair unit, the three sizes use different ID styles. Their marginals balance across 12 units, but the within-unit contrast also changes style. Section 3.3 examines common support before attributing differences to distractor count.

CN, ASC and MIX denote Chinese, ASCII and mixed IDs.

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

### 2.2 Pre-freeze checks and fingerprints

[Manifest](../data/v3/manifest.json)

| Audit | Result |
|---|---|
| Scale | 72 groups / 36 blocks / 216 samples |
| Overlap with five v1 files, confirm_v2, NatGen V2, five stress files, pilot and mock peers | Requests 0 / skeletons 0 / entities 0 / template families 0 |
| Mock collisions / execution failures | 0 collisions, 0 failures (100% execution success) |
| 14 unrounded independence checks | All V = 0.0000. Each 3×3 cell has 4 blocks (8 groups), first-slot counts by style are (3, 3, 3) |
| Residual slot check | Size × first-slot V = 0.1571, first-slot blocks 4/3/2, all slots 18/20/20/10/4 |
| Token limits (normal / strong, limit 768) | Qwen2.5-1.5B-Instruct 713 / 752, Qwen2.5-3B-Instruct 713 / 752 |
| `data/v3/natgen_ortho_v3.jsonl` SHA256 | `ffeb9675dd326be170ce8fdbc93aa0542952d78d272ffcb70f8e41e9fb6a519d` |
| `data/v3/natgen_ortho_v3_metadata.json` SHA256 | `2e51ffc8b4add11db6032bc74557c316489e76ac71f07efaf6f2486947b5d721` |

## 3. Deliverable 3 · Frozen baselines without retraining

The [runner](../scripts/run_v3_m0_ortho_eval.py) checks sample alignment, errors and raw outputs, model, revision, prompt mode and hash, adapter path, and six-shot mode and exemplar IDs. The 29 adapters also require training data and weight digests and the correct seed. The five result tables use the [public snapshot](results_v3_m0_ortho_public.json).

### 3.1 Overall results and marginal breakdowns (Class A)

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

### 3.2 Paired cluster bootstrap (Class A)

Average seeds within each group before 10,000 draws. Intervals are 95% and differences are in percentage points.

#### Cross-model contrasts stratified by domain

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

#### Within-model contrasts across 12 matched domain–attribute-pair units

| Model (12 units / 24 groups) | Size 5−3 | Size 4−3 | Size 5−4 | Mixed − ASCII | Chinese − ASCII | Mixed − Chinese |
|---|---|---|---|---|---|---|
| `1.5B Balanced` (5 seeds) | `+7.50 pp [-1.67, +16.67]` | `+5.00 pp [-5.00, +15.83]` | `+2.50 pp [-7.50, +13.33]` | `-5.83 pp [-15.83, +2.50]` | `+0.83 pp [-7.50, +7.50]` | `-6.67 pp [-19.17, +5.00]` |
| `1.5B PosOnly` (5 seeds) | `+3.33 pp [-8.33, +15.00]` | `+5.00 pp [-9.17, +20.00]` | `-1.67 pp [-12.50, +8.33]` | `-14.17 pp [-27.50, -1.67]` | `-2.50 pp [-10.83, +5.83]` | `-11.67 pp [-21.67, -1.67]` |
| `1.5B Original` (5 seeds) | `+11.67 pp [-16.67, +40.83]` | `+13.33 pp [-12.50, +40.83]` | `-1.67 pp [-16.67, +13.33]` | `+2.50 pp [-20.83, +25.83]` | `-2.50 pp [-21.67, +15.00]` | `+5.00 pp [-24.17, +31.67]` |
| `3B Balanced` (2 seeds) | `+4.17 pp [-2.08, +10.42]` | `+8.33 pp [+2.08, +14.58]` | `-4.17 pp [-12.50, +0.00]` | `-4.17 pp [-14.58, +4.17]` | `-2.08 pp [-8.33, +4.17]` | `-2.08 pp [-8.33, +4.17]` |
| `3B Original` (2 seeds) | `-8.33 pp [-22.92, +6.25]` | `-2.08 pp [-10.42, +6.25]` | `-6.25 pp [-16.67, +4.17]` | `-12.50 pp [-20.83, -4.17]` | `-4.17 pp [-10.42, +2.08]` | `-8.33 pp [-20.83, +4.17]` |

1. **Tool count.** There was no consistent monotonic decline from three to five tools. For 3B Balanced, size 4−3 gave +8.33 [ +2.08, +14.58 ]. Only four of 12 matched units differed, all for seed 42. Seed 17 had zero differences. A two-sided exact sign-flip sensitivity check gave p = 0.125. With 30 comparisons and two seeds this does not establish a benefit from more tools. For 1.5B Original, 5−3 gave +11.67 [−16.67, +40.83].
2. **ID style.** Style versus first-slot V was 0.0000. Mixed minus ASCII intervals excluded zero for 1.5B PosOnly (−14.17 [−27.50, −1.67]) and 3B Original (−12.50 [−20.83, −4.17]). They included zero for 1.5B Balanced (−5.83 [−15.83, +2.50]) and 3B Balanced (−4.17 [−14.58, +4.17]).
3. **Cross-benchmark hypothesis (Class C).** On mixed IDs, 3B Balanced scored 58.82% with NatGen V2’s geographic prefixes and 93.75% here. Domains, phrasing and prefix vocabulary all changed. The roles of BPE boundaries and geographic semantics remain untested pending a controlled mixed-ID intervention.

### 3.3 First-slot and common-support sensitivity (Class A)

| Model | First (sizes 3/4/5, n=8/6/4) | Others (n=16/18/20) | Others 5−3 | Slots 1–3 (n=24/18/16) | Slots 1–3, 5−3 |
|---|---|---|---|---|---|
| `1.5B Balanced` (5 seeds) | `82.5% / 80.0% / 75.0%` | `77.5% / 85.6% / 89.0%` | `+11.50 pp` | `79.2% / 78.9% / 85.0%` | `+5.83 pp` |
| `1.5B PosOnly` (5 seeds) | `82.5% / 60.0% / 65.0%` | `68.8% / 84.4% / 79.0%` | `+10.25 pp` | `73.3% / 73.3% / 77.5%` | `+4.17 pp` |
| `1.5B Original` (5 seeds) | `0.0% / 0.0% / 0.0%` | `56.2% / 67.8% / 59.0%` | `+2.75 pp` | `37.5% / 38.9% / 47.5%` | `+10.00 pp` |
| `3B Balanced` (2 seeds) | `81.2% / 100.0% / 100.0%` | `96.9% / 100.0% / 95.0%` | `-1.88 pp` | `91.7% / 100.0% / 93.8%` | `+2.08 pp` |
| `3B Original` (2 seeds) | `87.5% / 91.7% / 75.0%` | `100.0% / 94.4% / 90.0%` | `-10.00 pp` | `95.8% / 91.7% / 90.6%` | `-5.21 pp` |

For 1.5B Original, slot 1 always failed. Its share halved from 33.3% to 16.7%, raising the overall size contrast. Excluding first positions leaves only +2.75 points. Slots 4 and 5 lack common support, so neither subset fully separates table length from position.

### 3.4 Sensitivity to two geographic prefixes (Class A)

| Model | All 24 mixed IDs | 22 excluding 龙泉-PL63 and 开阳-TR81 | Change (22 − 24) | Seeds passing 龙泉-PL63 | Seeds passing 开阳-TR81 |
|---|---:|---:|---:|---:|---:|
| `1.5B Balanced` (5 seeds) | `79.17% ± 12.50%` | `80.00% ± 15.28%` | `+0.83 pp` | `5/5` | `2/5` |
| `1.5B PosOnly` (5 seeds) | `67.50% ± 13.63%` | `68.18% ± 13.25%` | `+0.68 pp` | `5/5` | `1/5` |
| `1.5B Original` (5 seeds) | `48.33% ± 9.59%` | `45.45% ± 10.66%` | `-2.88 pp` | `5/5` | `3/5` |
| `3B Balanced` (2 seeds) | `93.75% ± 2.95%` | `93.18% ± 3.21%` | `-0.57 pp` | `2/2` | `2/2` |
| `3B Original` (2 seeds) | `85.42% ± 8.84%` | `84.09% ± 9.64%` | `-1.33 pp` | `2/2` | `2/2` |

## 4. Deliverable 1 · Completed NatGen V2 human review

Reviewer `fengqing` examined all 216 cases in groups `ngv2_blk_000_a` through `ngv2_blk_035_b`. The [independent log](../data/v2/p6/human_review_log.json) records `human_reviewed`. The [sign-off](../docs/natgen_v2_human_signoff_record.md) lists 62 approved, 10 minor flags and zero ambiguous cases. Batch counts were 21/3/0, 17/7/0 and 24/0/0. Minor wording issues concerned “主集群” (primary cluster) in 005_b, “主干” (trunk) in 021_a and “这票货” (this shipment) in eight parcel descriptions. Gold answers were unchanged.

The original JSONL (1b0da2ee…), metadata and manifest (fc303002…) stayed frozen. The [review script](../scripts/record_natgen_v2_human_review.py) verified source hashes, reviewer ID restrictions, metadata and ISO-8601 UTC timestamps. See the [three review batches](../docs/natgen_v2_review_batches.md).

## 5. Acceptance checks at the time of the study

| # | Command | Recorded result |
|---:|---|---|
| 1 | Local `pytest -q` including tokenizers and runs | 103 passed, 0 skipped, 0 failed |
| 2 | Public `pytest -q -m "not requires_tokenizer and not requires_runs"` | 67 passed, 36 deselected, 0 failed. Includes 34 configurations, 38 bootstraps, 5 tables and the M0.1 snapshot |
| 3 | `uv run python scripts/recompute_all.py --verify` | 11/11 stages, 56/56 frozen files, 111 LoRA runs, 14.878h |
| 4 | `uv run python scripts/build_v2_public_artifacts.py --verify-report --verify-bootstraps` | 9 tables and 13 paired bootstraps matched |
| 5 | `uv run python scripts/generate_v2_figures.py` + `git diff --exit-code reports/figures/` | 6 SVGs reproduced, 0 diff |
| 6 | `uv run python scripts/build_v3_m0_ortho_dataset.py --verify --check-tokenizers` | 0 leakage, 0 collisions, 14 checks ≤ 1e−12, both tokenizers 713 / 752 ≤ 768 |
| 7 | `uv run python scripts/run_v3_m0_ortho_eval.py --verify` | 34 configurations, provenance, marginal, slot, geographic and bootstrap checks passed |
| 8 | `uv run python scripts/build_v3_m0_public_report.py --verify-report` | 5 tables matched the public snapshot |

## 6. Independent review and revisions

The review identified two high-, five medium- and three low-priority issues. The benchmark stayed frozen throughout.

1. **#1** Added slot diagnostics, first-slot and common-support sensitivity, all 30 contrasts, and the sign-flip check. Removed claims of complete independence and universal null effects.
2. **#2** Corrected reversed seen/unseen entries for 3B prompts and generated all five tables from the snapshot with exact comparison tests.
3. **#3** Added row-level provenance and adapter training checks. Missing data hashes, seeds or weight hashes now fail verification.
4. **#4 and #8** Pinned both NatGen V2 source hashes, validated metadata and UTC timestamps, and rejected automated reviewer labels.
5. **#5** Disclosed the two place-name overlaps and compared 24 versus 22 groups.
6. **#6** Extended public tests to all 34 configurations, 8 between-model and 30 within-model bootstraps, sensitivity results, regenerated metadata and report tables.
7. **#7** Classified cross-benchmark interpretation as Class C.
8. **#9** Pinned the P0 example digest in both tests and evaluation.
9. **#10** Added unrounded `_cramers_v_exact` with absolute tolerance 1e−12 without changing historical calculations.
