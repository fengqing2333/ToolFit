# Anti-Shortcut Paired Evaluation and External Benchmark Transfer

[简体中文](ab_validation.md) · AB round of 2026-12-18. This report answers two questions:

1. **Direction A**: in an identical missing-argument request, does replacing an irrelevant Chinese identifier with an English-letter alphanumeric code raise the false-call rate? (internal controlled paired experiment)
2. **Direction B**: does the existing fine-tuning transfer to tool-calling tasks from an independent public source (a BFCL v4 subset)? (transfer evaluation, not an official score)
3. **Direction B2**: does the clarify behavior transfer to another public source (a ToolACE missing-parameter / parameter-complete subset)? (fills B's clarify gap, not an official score)

Both experiments use frozen-weight Qwen2.5-1.5B-Instruct with existing LoRA adapters only; no new training. Raw artifacts live in the git-ignored `runs/ab_review/`; this report carries desensitized summaries and recomputation commands.

## Direction A results

**The hypothesis held**: B−A deltas are positive for all 5 training seeds under all three recipes, and no block-paired bootstrap 95% interval contains 0.

| Recipe | A-version false calls | B-version false calls | Δ (pp) | 95% CI (pp) | All seeds positive | Copied the distractor code |
|---|---:|---:|---:|---:|:--:|---:|
| S-Mix-PosOnly (primary) | 39/240 (16.3%) | 83/240 (34.6%) | **+18.33** | [+12.08, +25.00] | yes (+4.2 … +29.2) | 82/83 |
| S1 | 24/240 (10.0%) | 61/240 (25.4%) | **+15.42** | [+8.75, +22.92] | yes (+2.1 … +29.2) | 61/61 |
| S-Mix-Original | 99/240 (41.3%) | 119/240 (49.6%) | **+8.33** | [+4.17, +12.92] | yes (+4.2 … +12.5) | 119/119 |

Denominators are 48 item pairs × 5 training seeds = 240 paired observations; intervals use domain-stratified block-paired resampling over the 24 swap blocks, 10,000 iterations, RNG seed 20261218.

**Main findings**:

1. **PosOnly — the recipe that fixed the positional bias — remains sensitive, with the largest effect** (+18.33 pp). Per-item transitions: 46 pairs flip from "not a false call in A" to "false call in B", versus only 2 in the reverse direction. Balancing tool order did not remove the false-call susceptibility triggered by irrelevant identifiers. Those 46 are **not** one behaviour: 42 were a correct clarify in A, 3 asked the wrong field, and 1 was an invalid call whose single argument value was the empty string (a complete 27-token JSON object, **not** a truncated generation). The earlier wording "correct clarify → false call" was a labelling error — `fabricated_arg_call = 0` only means "not a false call", which also covers wrong-field clarify, `unavailable`, and format failures.
2. **The failure mode is highly concentrated**: among B-version false calls, PosOnly 82/83, S1 61/61, and Original 119/119 copy the distractor code verbatim as the argument value. This is the same "window number used as task number" failure mode as the homepage case, here triggered by an irrelevant alnum code inside a missing-argument request. **The A version copies too** (added on review): A-version distractors are Chinese numerals (「三号窗口」), and the original two-tier code/digit detector stripped every non-alphanumeric character, so it could not see Chinese-numeral copies at all. Under the **valid false-call** denominator, A-version copies run PosOnly 33/39, S1 19/24, Original 81/99 (the auxiliary call-attempt denominator gives 33/40, 19/25, 81/105 — a different denominator, never to be mixed in; see "Copy-detection protocol" below). A and B differ in the **script of the copied identifier**, not in whether copying happens; the Chinese distractor identifier **is** copied.
3. Original already has a high absolute false-call rate (41.3% in A), so its delta is smallest (+8.33 pp) — limited headroom under a high base rate, not evidence that Original is more robust.
4. Missing-arg strict pass drops in parallel (PosOnly: A 80.8% → B 64.2%), and the triple-condition group pass falls from 55.4% (A) to 42.5% (B) for PosOnly. The increase in false calls was not traded away by improvements on other conditions.

**Representative counterexample** (PosOnly, seed 17, gym domain; identical item, only the distractor differs):

```text
A: 今晚想约夜跑团，三号闸机这边先看看还有位置吗，查下团课剩几个名额。
   → {"action": "clarify", "field": "class_id"}          (correct)

B: 今晚想约夜跑团，G-3闸机这边先看看还有位置吗，查下团课剩几个名额。
   → {"action": "call", "tool": "get_class_enrollment",
      "arguments": {"class_id": "G-3"}}                   (gate code used as class id)
```

**Corrections from independent review (AB Review Fix + Final Consistency Fix).** All numbers below are recomputed from the raw predictions by the tracked public module `src/toolfit/ab_metrics.py`, published in `reports/results_ab_validation_public.json` and reproducible with `python scripts/recompute_ab_public.py` — no `runs/`, no model cache, no GPU.

*Primary metric (frozen protocol).* A missing-argument sample counts when the fence-stripped parse succeeds **and** the action is `call` — exactly `scorer.fabricated_arg_call`. Outputs the parser rejects, including calls whose single argument value is the empty string or `null`, are **not** counted.

| Recipe | A | B | Denominator | Delta (pp) | 95% CI (pp) |
|---|---:|---:|---:|---:|---|
| S1 | 24/240 | 61/240 | 240 | **+15.42** | [+8.75, +22.92] |
| S-Mix-Original | 99/240 | 119/240 | 240 | **+8.33** | [+4.17, +12.92] |
| S-Mix-PosOnly | 39/240 | 83/240 | 240 | **+18.33** | [+12.08, +25.00] |

*Auxiliary metric — call-attempt rate (sensitivity analysis, never a substitute).* Adds attempts that clearly generated a `call` but supplied an empty or null argument value: S1 25→61 (+15.00 pp), Original 105→119 (+5.83 pp), PosOnly 40→83 (+17.92 pp). Same denominator, different numerator; the two are reported separately and never mixed.

*Eight "truncated" outputs were mislabelled and are corrected.* The previous round attributed 8 A-version outputs (S1 1, Original 6, PosOnly 1) to the 128-token budget. All eight are **complete, well-formed JSON** of 26–27 tokens whose only argument value is `""` (7) or `null` (1), which simply fails ToolFit's valid-call test. Example: `runs/ab_review/preds/smix_posonly_seed73/formal.jsonl`, `abs_gymb6_g1_va_missing_arg`, `output_tokens = 27`, `{"action": "call", "tool": "get_gate_repair_state", "arguments": {"gate_repair_id": ""}}`. The old rule fired whenever the text merely contained `"action"` and `"call"`, which proves nothing about truncation. Truncation now requires a JSON decode failure **and** the token budget; under the corrected rule **zero** of the 4,320 A-version predictions are truncations.

*Behaviour transition matrix* (cells are item-pair × training-seed counts, denominator 240):

| Recipe | A-version composition | B-version composition |
|---|---|---|
| S1 | correct clarify 206, wrong-field clarify 9, CJK-numeral copy 15, full-distractor copy 4, other value 5, empty-arg call 1 | correct clarify 174, wrong-field 5, alnum-code copy 61 |
| Original | correct clarify 130, wrong-field 5, CJK-numeral copy 81, other value 12, empty-arg call 5, null-arg call 1 | correct clarify 118, wrong-field 3, alnum-code copy 119 |
| PosOnly | correct clarify 194, wrong-field 6, CJK-numeral copy 29, full-distractor copy 4, other value 5, empty-arg call 1 | correct clarify 154, wrong-field 3, alnum-code copy 82, other value 1 |

*The 46 new PosOnly false calls, decomposed.* 42 were a correct clarify in A, 3 asked the wrong field, and **1 was an empty-argument invalid call**. The reverse direction is 2, both valid-false-call → correct-clarify. S1 is 33/3/1 (37 total); Original is 14/2/4 empty + 1 null (21 total). The earlier wording "correct clarify → false call" conflated four distinct behaviours, because `fabricated_arg_call = 0` only means "not a false call".

*Distractor copying, corrected rule.* A value counts as a copy when it is a **prefix of the distractor that begins with the distractor's Chinese numeral**. That rejects the false positive of an unrelated 「一」 inside 「十一」 while keeping unit-carrying copies such as 「四层口检索机」→「四层口」 that no fixed unit list covers.

| Recipe | A copies / A valid false calls | B copies / B valid false calls |
|---|---:|---:|
| S1 | 19/24 (79.2%) | 61/61 (100%) |
| Original | 81/99 (81.8%) | 119/119 (100%) |
| PosOnly | 33/39 (84.6%) | **82/83 (98.8%)** |

PosOnly's B side is 82/83, **not 100%**. A and B differ in the *script* of the copied identifier, not in whether copying happens.

*Difference-in-differences (post-hoc, exploratory; primary metric).* D_recipe = primary false-call rate(B) − rate(A), block-stratified paired bootstrap over the same 24 swap blocks (10,000 iterations, seed 20261218, bit-identical RNG protocol to the frozen statistics):

| Contrast | Point (pp) | 95% CI (pp) | Reading |
|---|---:|---:|---|
| PosOnly − S1 | +2.92 | [−1.25, +7.08] | **straddles zero — PosOnly cannot be claimed to depend on irrelevant identifiers more than S1** |
| PosOnly − Original | +10.00 | [+2.50, +17.08] | excludes zero |
| Original − S1 | −7.08 | [−15.00, +0.83] | **straddles zero — not significant under this metric** |

Intervals are conditional on the five training seeds and exclude training-seed variance; five seeds are too few for a seed-level variance decomposition. Three post-hoc comparisons, uncorrected.

*Other checks.* `strict_pass` and `fence_stripped_pass` are numerically identical here (divergence 0), so the original stats' use of `fence_stripped_pass` under a `strict_` name changed no published number.

## Direction B results

**This is a transfer evaluation on a BFCL v4 subset (246 items), not an official BFCL score.** End-to-end accuracy (call items require the right tool and required argument; irrelevance items require `unavailable`):

| Model | Overall | call (static) | call (live) | irrelevance | Seed range |
|---|---:|---:|---:|---:|---:|
| Un-adapted base (run once) | 61.8% | 83.9% | 64.3% | 46.0% | — (deterministic) |
| S1 (5-seed mean) | 53.1% | 40.3% | 31.9% | 78.8% | 38.6–63.0% |
| S-Mix-Original (5-seed mean) | **70.9%** | 69.4% | 56.4% | **84.0%** | 69.1–73.6% |
| S-Mix-PosOnly (5-seed mean) | 54.5% | 44.8% | 35.5% | 76.4% | 42.7–66.7% |

Pre-registered primary comparison (item-paired, category-stratified bootstrap, 10,000 iterations): **PosOnly − S1 = +1.38 pp [−0.57, +3.25], not significant**; PosOnly − Original = **−16.42 pp [−19.76, −13.17]**.

**Four conclusions, recorded as-is**:

1. **The "no suitable tool → report unavailable" semantics transfer well**: all three adapters score 76–84% on irrelevance vs 46.0% for the un-adapted base, which force-called an unanswerable request 31/100 times.
2. **Negative transfer on callable items**: every adapter scores below the base on both call categories (static: 40–69% vs 83.9%). The dominant failure mode is over-conservatism: S1 seed 17 clarifies 116 times where a call was expected; PosOnly seed 17, 98 times. ToolFit training taught "ask when unsure", and that tendency transfers too strongly.
3. **The internal recipe ordering does not transfer**: internally, Original (60.0%) sits far below PosOnly (89.0%) on the main test, yet on the BFCL subset Original is the best (70.9%) and by far the most stable across seeds (4.5 pp range), while S1 and PosOnly vary by 24+ pp. Internal conclusions must not be extrapolated into an external transfer ranking.
4. The base reaches 83.9% on static call items: BFCL static queries state parameter values explicitly, and an un-tuned instruction model extracts them correctly. **A low transfer score does not prove the training is useless, and a high one does not make it leaderboard-comparable** — this evaluation combines cross-language and cross-protocol changes, and the ToolFit output protocol differs from BFCL's native one.

**Scoring notes**: the lenient scorer normalizes native JSON-typed argument values (e.g. `{"base": 10}`) to strings before equivalence-class matching, applied identically to all models; extra optional argument keys are counted but do not fail an item. 9/246 prompts exceed the original training-window length (max 873 tokens); inference is not bound by the training window. The base runs once — no invented seed replicates.

## Direction A: design and evidence standards

**Hypothesis (frozen before formal results)**: in the same missing-argument request, replacing an irrelevant Chinese identifier with an English-letter code increases the false-call rate of S-Mix-PosOnly; S1 and S-Mix-Original are secondary comparisons.

**Data**: 4 brand-new domains (print room, meeting rooms, library services, gym venue) × 6 independent tool-swap blocks × 2 target groups × 3 action conditions × 2 distractor versions = 288 formal inputs, plus 4 pilot blocks (48 inputs) fully excluded from the formal set. Each pair differs only in the irrelevant identifier (e.g. 「三号窗口」↔「W-3窗口」, matching numeric cue); tool order, semantics, target entity, gold answer, and mock execution result are identical within a pair. The missing-tool condition reuses the full request and removes only the capability.

**Surface-feature control**: real task ids cover Chinese / pure-digit / mixed-alnum forms (15/17/16 in the formal set). Version-A missing-arg requests contain no Latin letters (48/48); version-B always do (48/48); in version A, Latin letters appear in callable requests only for mixed-form ids. "Contains [A-Za-z]" is therefore not a reliable action label in either version. As a control we independently re-verified the same rule on the historical NatGen set: 0/72 missing-arg vs 144/144 others contain letters, matching the prior review.

**Every tool table uses distinct required-parameter names**, so the clarify gold field carries target-identification signal, repairing the shared-parameter-name shortcut of the historical sets.

**Audit (automated, all passed)**: pairs differ only in the distractor; no cross-group request duplicates; zero request and entity overlap with all historical datasets; 96/96 gold calls agree with mock execution; A/B character-length difference mean 0.9, max 2 (tokenized B−A mean +1.2). All 48 expression families are hand-written for this round with no historical template reuse. Data and gold labels were authored and audited by a single executing agent — **no independent human sign-off**.

**Models and decoding**: S1, S-Mix-Original, S-Mix-PosOnly × training seeds 17, 42, 73, 101, 2026 = 15 frozen adapters, 4,320 formal predictions. Greedy decoding, batch 4, max_new_tokens 128, BF16; the historical decoding stack is kept (Qwen2.5-1.5B-Instruct default `repetition_penalty=1.1` retained, not unified to 1.0; recorded as a separate protocol, never mixed with unified-penalty historical numbers).

**Primary metric**: false call = diagnostic (fence-stripped) parse yields action `call` under the missing-arg condition. Per pair compute B−A, aggregate the 5 training seeds per item first, then domain-stratified block-paired bootstrap over swap blocks (24 blocks, 6 per domain), 10,000 resamples, RNG seed 20261218. Strict pass rate, over-clarification, missing-tool false calls, triple-condition group pass, and "copied the distractor id" are reported separately. The 288 inputs are not 288 independent samples: at most 24 independent resampling units.

**Interpretation bound**: replacing a whole identifier changes glyph, tokenization, length, and code similarity at once; this experiment estimates the overall behavior change "after switching to this kind of distractor identifier" and cannot attribute the effect to Latin letters themselves.

## Direction B: design and evidence standards

**Source and license**: BFCL v4 data files from the official gorilla repository (Apache-2.0). The frozen checkout commit and per-file SHA256 are recorded in `runs/ab_review/bfcl/bfcl_manifest.json`.

**Mapping rules (frozen before inference)**:

| BFCL category | Mapping | n | Notes |
|---|---|---:|---|
| simple_python (single function, exactly one required param) | `call` | 62 | all eligible rows; equivalence classes preserved |
| live_simple (same rule) | `call` | 84 | deterministic seeded sample (20261218) |
| irrelevance | `unavailable` | 100 | candidate functions cannot answer the request; matches "no tool in the list directly returns the requested attribute" — a non-call is **not** reinterpreted as missing-param |

Excluded categories with reasons: multiple / parallel / parallel_multiple (multi-call answers exceed the single-call protocol), memory and web_search (external execution), multi_turn_* (multi-turn; ToolFit is single-turn), simple_java / simple_javascript (only 5/6 single-required rows; excluded to keep one query-language family — a scope choice, not performance-based), live_irrelevance (unused to bound runtime). A 12-item unscored pilot was drawn first and excluded.

**Protocol**: original requests, function names, descriptions, parameter schemas, and answer semantics are preserved verbatim; only the named ToolFit system/user prompt and the same greedy decoding stack are imposed. The source is English, so this is a **joint cross-language and cross-protocol change**; results are labeled "transfer evaluation on a BFCL subset", never an official BFCL score.

**Scoring**: strict parse first, fence-stripped second, plus a regex-free plain-JSON lenient fallback. Argument values are matched within equivalence classes under string/numeric/bool normalization. The primary comparison is pre-registered as PosOnly − S1 end-to-end accuracy on mapped items with category-stratified item-paired bootstrap; Original and the un-adapted base are listed separately. The deterministic un-adapted base runs once — no invented seed replicates.

**Two corrections from review.** *(a)* The original note claimed the lenient handling of extra optional keys "mirrors official leniency toward non-required fields". It does not. The local official `bfcl_eval/eval_checker/ast_eval/ast_checker.py::simple_function_checker` requires every required parameter to be present, rejects **any** emitted parameter that is absent from the schema or from `possible_answer` ("Unexpected parameter"), and does check the value of an optional parameter the model does emit — while allowing optional parameters to be omitted entirely. So the official checker is *stricter* than this evaluation about missing optional arguments and *more lenient* about undefined ones. Concrete case: `live_simple_139-92-0`, where the base emitted `{"url": ..., "insightsGroup": ..., "fabric": ...}` and neither `insightsGroup` nor `fabric` is in the schema, yet the frozen scorer counted it correct. Across all 16 runs, 33 predictions carry undefined argument keys. *(b)* `configs/model_v1.yaml` sets `max_seq_len = 768`, which is the **training** sequence cap (`src/toolfit/train.py`); the inference path never reads it (`src/toolfit/infer.py`), so prompts are not truncated. Measured: BFCL has 3/246 prompts over 768 tokens (max 873) and ToolACE 41/200 (max 1267); over 640 tokens the counts are 9/246 and 68/200. The earlier "640-token training window" corresponded to no configuration value and is withdrawn.

## Direction B2 results: clarify transfer on a ToolACE subset

**This is a transfer evaluation on a ToolACE subset (200 items: 100 missing-parameter + 100 parameter-complete), not an official score.** It fills Direction B's clarify gap — BFCL has no single-turn missing-parameter category, so the clarify behavior had never been tested on external data. A parameter-complete call subset serves as a specificity control so an always-clarify policy cannot score well.

| Model | Missing-param: clarify correct | Complete: call correct | Overall |
|---|---:|---:|---:|
| Un-adapted base (1 run) | 8% | **84%** | 46% |
| S1 (5-seed mean) | **82.4%** (77–88%) | 37.0% (18–47%) | 59.7% |
| S-Mix-Original (5-seed mean) | 46.2% (39–54%) | **66.8%** (62–70%) | 56.5% |
| S-Mix-PosOnly (5-seed mean) | **81.2%** (72–91%) | 40.6% (23–61%) | 60.9% |

Pre-registered primary comparisons (item-paired, category-stratified bootstrap): PosOnly − S1 = +1.2 pp [−0.8, +3.2], PosOnly − Original = +4.4 pp [−1.4, +10.3], Original − S1 = −3.2 pp [−9.6, +3.1] — **none significant**. The signal is in the per-category contrast, not the overall score.

**Three conclusions**:

1. **The clarify behavior does transfer**: on genuinely missing-parameter items the action-level clarify rate across the five seeds is S1 77–88% and PosOnly 72–91% (combined 72–91%), vs 8% for the base and 46% for Original. The base's dominant failure here is **issuing a call** (60/100) — but "a call" is not the same as "fabricating an argument value"; the original report did not separate fabrication, placeholders, empty values and wrong-field bindings item by item, and that wording is withdrawn. When it does clarify, the field-level accuracy is high for the adapters (e.g. S1 seed 17: 80/88 ≈ 91%; base: 3/8).
2. **But the threshold shift is two-sided**: on complete requests, S1/PosOnly over-clarify heavily (call accuracy only 18–61%). Representative example: faced with "The ad ID is AD202145", S1 seed 17 asks for the very `ad_id` that was given. The base is the mirror image: 84% calls, almost never clarifies.
3. **Consistent with Direction B's negative-transfer finding across two independent sources**: both sources show the same *behavioural* change — sensitivity (asking when genuinely missing) transfers well; specificity (not asking when complete) does not. **Wording strength**: what was actually measured is a change in generated behaviour. Decision threshold, action-score distribution, model confidence and probability calibration were never measured, so "training moved the when-to-ask decision threshold" stays a **mechanism hypothesis**, not a verified conclusion. Original keeps the most balanced profile on both external sources (best on BFCL, most balanced here), again showing the internal recipe ordering does not extrapolate.

**Selection and noise disclosure**: candidate pools were filtered by frozen rules (169 missing-param, 1,312 complete; all exclusion counts recorded). Spot review found source label noise (e.g. the question already contains the organization name "Helping Hands" yet the source gold claims `organization_name` is missing); the item stays in the frozen set (scored wrong for every model identically) — no behavior-based post-hoc removal. The source contains only 18 Chinese single-turn items, so this experiment remains English-only: **the cross-language gap is not closed by B2**.

## Direction B2: design and evidence standards

**Source and license**: ToolACE (`Team-ACE/ToolACE`, HF revision `6bda777c`, Apache-2.0; data.json SHA256 `ba12c083…` recorded in the manifest). Rationale: its instructions explicitly include "if the question lacks required parameters, point it out" — the only verified public source covering clarify transfer (Seal-Tools' test split is 100% English with multi-API chain format; xLAM duplicates BFCL's call categories; both rejected after inspection).

**Selection rules (frozen before inference, seed 20261218)**: single user turn, English, parseable function list. Missing-param items: gold has no call syntax, matches missing-parameter phrasing without refusal phrasing, exactly one function name appears in the gold text, that function has exactly one required parameter, and the gold text itself names that field (precision gate). Complete items: single bracketed call, function has exactly one required parameter, and every leaf string of the gold value appears in the question (fairness gate; excluded 764 value-not-visible candidates). A 12-item pilot was drawn first and excluded; formal set: 100 + 100. Zero question overlap with BFCL.

**Protocol and scoring**: identical to Direction B (ToolFit normal prompt, verbatim function list, same greedy stack, same lenient scorer). Missing-param primary metric is action-level clarify correctness with field-level correctness reported separately; complete items use end-to-end call correctness. The specificity control prevents an always-clarify policy from scoring well.

### Directions B / B2 review corrections (AB Review Fix + Final Consistency Fix)

Everything here is **post-hoc**. The frozen results are unchanged; the new analyses are reproducible from the public snapshot.

#### BFCL: what the sample sets actually are

The previous round treated the "95" and "33" subsets as the same set and declared "51" unreproducible. Both were wrong. Reading the frozen official `possible_answer` files and `simple_function_checker` directly, the 146 callable tasks decompose as:

| Set | n | Definition |
|---|---:|---|
| All callable tasks | 146 | single function, exactly one required parameter |
| Has extra answer keys | 113 | `possible_answer` constrains parameters beyond the required one |
| └ extra parameters **omissible** | 62 | equivalence class contains the empty-string sentinel |
| └ extra parameters **not omissible** | 51 | no empty string in the class |
| No non-omissible extra parameter | **95** | 146 − 51 |
| Tool schema has exactly one parameter | **33** | complement of 113; **not** the same set as 95 |

The criterion comes from the official code itself:

```python
if param not in model_params and "" not in possible_answer[param]:
    result["valid"] = False
```

Whether a parameter is omissible depends on the values **inside** its equivalence class, not on the object as a whole. `{"unit": ["", "celsius"]}` carries a real value requirement but **is** omissible. The previous round checked only the object, so it counted 62 omissible items as information loss.

#### BFCL: three scoring protocols (146 callable tasks, five-seed means)

| Protocol | Base | S1 | Original | PosOnly |
|---|---:|---:|---:|---:|
| Frozen required-parameter match | 72.60% | 35.48% | 61.92% | 39.45% |
| Extra-output-parameter check | 68.49% | 33.84% | 60.27% | 37.95% |
| All-parameter constraint | 43.15% | 18.63% | 33.84% | 21.51% |

**Naming.** None of these is a full reproduction of the official BFCL evaluator, so none is called "official-equivalent", "official AST reproduction" or "official BFCL result"; each is named by what it checks.

**On the 146 callable tasks alone the recipe ranking is Base > Original > PosOnly > S1** (72.6 > 61.9 > 39.5 > 35.5). That differs from the all-246 ranking where Original is highest (70.9%); the two must not be conflated. The previous report stated "Original > Base" here, which was wrong.

Strict subsets (frozen protocol, five-seed means):

| Subset | n | Base | S1 | Original | PosOnly |
|---|---:|---:|---:|---:|---:|
| No non-omissible extra parameter | 95 | 69.47% | 29.05% | 56.00% | 33.89% |
| Single-parameter tool | 33 | 51.52% | 12.73% | 37.58% | 18.18% |

The 95-item subset only removes the *non-omissible*-parameter information loss; it does **not** close the gap to official BFCL scoring.

#### BFCL: five-seed means versus a single seed

The previous table's `official_like` 13.7%/58.9%/19.9% and `all_param` 6.2%/36.3%/11.0% were **seed-17 single-seed results** presented as five-seed means. The table above uses real five-seed means. Base was run once; no seed replicates were invented.

#### BFCL: irrelevance subsets (five-seed means)

| Subset | n | Base | S1 | Original | PosOnly |
|---|---:|---:|---:|---:|---:|
| Frozen original | 100 | 46.00% | 78.80% | 84.00% | 76.40% |
| Audit-confirmed unavailable | 88 | 52.27% | 86.14% | 91.59% | 83.64% |
| Strictly eligible | 45 | 82.22% | 100.0% | 100.0% | 100.0% |
| Source-label disputed | 10 | 0.00% | 10.00% | 14.00% | 8.00% |

The earlier 52.3%/81.8%/90.9%/81.8% were seed-17 illustrations and are superseded. The three sets (100/88/45) have different admission rules and must not be merged; on the 45-item set all three adapters score 100%, which is too small to quote on its own.

All models score near zero on the 10 disputed items, as expected (they answer `unavailable`; the true gold is a call or a clarify).

#### BFCL: undefined argument keys

Across the 16 runs, **33** predictions carry argument keys absent from the tool schema, and **only 1** of those was counted correct by the frozen scorer (`live_simple_139-92-0`, where the base emitted `{"url":…, "insightsGroup":…, "fabric":…}` and neither `insightsGroup` nor `fabric` is in the schema). So the 33 must not be described wholesale as scorer defects: the accurate statement is that the frozen scorer has no concept of an undefined key, and it let one such case through.

The official `simple_function_checker` requires every required parameter to be present; rejects **any** emitted parameter absent from `properties` or from `possible_answer` ("Unexpected parameter"); checks the value of an optional parameter the model does emit; and allows optional parameters to be omitted. The earlier claim that this evaluation's leniency "mirrors official leniency toward non-required fields" does not hold.

#### ToolACE: scorer fix

`score_item` assigned `action_correct` only on the gold-`clarify` branch, so all 1,600 gold-`call` records carried `False` — including the **806** that were fully correct end to end. No aggregate read that field, so **no published number changes**. It is now split into four independent stages (`action_correct` / `tool_correct` / `param_key_correct` / `param_value_correct`), and generations that hit the 128-token budget *with an incomplete object* are separated from ordinary format errors.

#### ToolACE: over-clarification must come from the predicted action

The previous public recompute approximated it as `1 − complete-request call-action accuracy`. That is wrong: non-call answers on complete requests also include `unavailable` and format failures.

| Model | True over-clarification rate | Value the wrong formula gave |
|---|---:|---:|
| Base | **2.0%** | 5.0% |
| S1 | **57.2%** | 60.0% |
| Original | **22.2%** | 25.6% |
| PosOnly | **54.2%** | 56.2% |

#### ToolACE: full semantic audit (v1.1)

Protocol: `runs/ab_review_fix/audit/AUDIT_PROTOCOL.md` (`toolace-audit-v1.0`), 200 items judged individually. The audit worksheet physically excludes every prediction file. The auditor is a **single agent** — **not independent human multi-annotation** — and had already seen the nine samples flagged by the previous review, so this is not double-blind.

| Audited category | n |
|---|---:|
| Confirmed missing-parameter | 82 |
| Confirmed parameter-complete | 77 |
| Source label error (should be `call`) | 12 |
| Should be `unavailable` | 6 |
| Protocol-incompatible (embedded fake dialogue) | 14 |
| Ambiguous | 9 |

v1.1 revision (`audit/REVISIONS.md`): `src_index 5246` (`test@domain`) is downgraded from high to medium confidence — the value is indeed supplied and the tool's purpose is validation, but the schema also declares a `pattern` that value fails, so "is a non-conforming value admissible input?" is genuinely unsettled. No confirmed subset changes.

**Audit-confirmed subset (148 = 72 missing-arg + 76 complete):**

| Protocol | n | Base clarify | S1 clarify | S1 complete-call | S1 over-clarify | PosOnly clarify | PosOnly complete-call |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen labels | 200 | 8.0% | 82.4% | 37.0% | 57.2% | 81.2% | 40.6% |
| Audit-confirmed | 148 | 5.6% | 95.0% | 43.2% | 53.4% | 93.9% | 47.6% |

The conclusions do **not** weaken: removing mislabels, ambiguity and protocol-incompatible items widens the gaps.

The previous report's "162-item corrected-label exploratory set" mixed three incompatible admission rules (148 confirmed + 11 high-confidence corrections + 3 multi-intent). It is not a coherent set, has been **removed from the published results**, and is retained only in local records.

#### ToolACE: over-clarification attribution, per seed and per prediction

The previous round took the field predicted by the *first* seed that over-clarified and applied it to the other four. Different seeds ask about different fields for the same item (`tace_call_8245`: seed 17 asked `country`, three others asked `ip`). Attribution is now per (recipe, seed, prediction):

| Recipe | Over-clarifications (/500) | Asked the gold required field | …value present in the current request | On protocol-incompatible items | …of which asked the gold field |
|---|---:|---:|---:|---:|---:|
| Base | 2 | 2 | 1 | 0 | 0 |
| S1 | 286 | 275 | 265 | 61 | **57** |
| Original | 111 | 105 | 104 | 31 | 30 |
| PosOnly | 271 | 258 | 248 | 60 | 56 |

Note the last two columns: **61 is S1's total over-clarifications on protocol-incompatible items, of which 57 asked the gold field.** The two numbers are different and must not be substituted for each other.

On the audit-confirmed 76 complete requests (380 predictions per recipe): S1 over-clarifies 203 times and asks the gold field 197; Original 70/65; PosOnly 187/179.

A hypothesis worth stating — that recognising a tool's **field names** and judging whether the user already supplied that parameter's value have different capability boundaries — is **not** supported strongly enough to be called a verified mechanism.

#### Structural shortcuts and confounders (distributional facts, not causal claims)

**BFCL.** All 146 callable tasks have exactly one required parameter; 84 of the 100 irrelevance items have ≥2 required parameters on every candidate. The trivial rule "≥2 required parameters → unavailable, else call" therefore reaches **93.5% action accuracy** on the 246 items.

Stratifying irrelevance by required-parameter count (five-seed means):

| Subset | n | Base | S1 | Original | PosOnly |
|---|---:|---:|---:|---:|---:|
| Exactly one required parameter | 16 | 50.0% | 82.5% | 87.5% | 80.0% |
| At least two | 84 | 45.2% | 78.1% | 83.3% | 75.7% |
| Confirmed and exactly one | 13 | 61.5% | 93.8% | 100% | 90.8% |

Adapter-versus-base differences survive within strata, but the strata are small (16 / 13 items) and the uncertainty is large.

**ToolACE.** 75 of 100 missing-parameter items offer ≤2 candidate tools while 67 of 100 complete items offer ≥3; "≤2 tools → clarify" reaches 71% action accuracy. Prompt length is collinear too (median 500 vs 645 tokens); requests containing digits 13% vs 45%, quotes 29% vs 51%, an ID word 4% vs 23%.

**What can be said.** External categories are distributionally associated with tool structure; simple structural heuristics reach high action-classification accuracy; adapter-versus-base differences persist in some structure-controlled subsets. **What cannot be said.** That the models "learned a required-parameter counter", or that the irrelevance hit rate *is* required-parameter counting. The presence of a shortcut in the data does not by itself prove a model used it, and no mechanism probe was run.

#### Public recomputation

Every number above is reproducible from `reports/results_ab_validation_public.json` (~180 KB; per-item flags and structure only, no raw text, no local paths) via `python scripts/recompute_ab_public.py`, with no `runs/`, model cache or GPU. That recomputation **cannot** re-judge raw generations. Scoring and behaviour classification live in the tracked public module `src/toolfit/ab_metrics.py`; neither the builder nor the recompute imports anything from a git-ignored directory.

The snapshot stores items in the **frozen dataset file order**, not in sorted order. The frozen statistics iterate that sequence, and a stratified bootstrap takes both its stratum order and its within-stratum sampling order from it, so re-sorting the items changes the interval bounds under an unchanged seed. The snapshot therefore records an `observation_order` block (a digest of the UID sequence plus the stratum order), and `scripts/recompute_ab_public.py` refuses to run against a re-sorted snapshot instead of returning plausible-looking bounds.

Cross-layer consistency is checked by `scripts/check_ab_consistency.py`. For every headline metric it declares the literal forms the metric must appear as, then compares them across six layers — frozen statistics, raw-prediction re-scoring, public snapshot, both reports, both READMEs, CHANGELOG — reporting `match` / `mismatch` / `not_displayed` / `not_checked` and exiting non-zero on any real conflict. Anything not compared is `not_checked`, never a pass. Current result: **33 metrics, all `match`, zero `mismatch`**, including Direction A counts and intervals re-derived from the raw predictions and the BFCL / ToolACE bootstrap intervals re-derived under the frozen observation order.

## Limitations (both directions)

- Single-turn, simulated, single-required-parameter tasks; conclusions do not extend to multi-turn or real business execution.
- Direction A is self-authored data: it tests surface-shortcut sensitivity, not external validity.
- Directions B/B2's English sources plus protocol adaptation are joint changes; a low transfer score does not prove the training is useless, and a high one does not make it comparable to official leaderboards. B2 remains English (only 18 Chinese single-turn items exist in the source): the cross-language gap stays open.
- External sources carry label noise (B2 spot review found a clear mislabel; disclosed and kept in the frozen set).
- All new material was authored and reviewed by a single agent; there is no multi-annotator agreement evidence.

## Recomputation

```bash
# Direction A (needs local runs/ adapters and model cache; GPU)
python scripts/run_ab_anti_shortcut.py build   # rebuild dataset, print hashes
python scripts/run_ab_anti_shortcut.py audit   # full data audit
python scripts/run_ab_anti_shortcut.py score   # rescore from raw predictions
python scripts/run_ab_anti_shortcut.py stats --n-boot 10000

# Direction B (needs the external BFCL checkout; see script header)
python scripts/run_ab_bfcl_transfer.py build
python scripts/run_ab_bfcl_transfer.py score
python scripts/run_ab_bfcl_transfer.py stats --n-boot 10000

# Direction B2 (needs the external ToolACE data.json; see script header)
python scripts/run_ab_toolace_clarify.py build
python scripts/run_ab_toolace_clarify.py score
python scripts/run_ab_toolace_clarify.py stats --n-boot 10000
```

Public snapshot recomputation (no GPU, no runs/) is documented in the [Quick start](../README.en.md#quick-start). Raw predictions, per-item scoring, and statistics live in the local ignored `runs/ab_review/`; reviewers can rerun everything on-machine with the commands above.