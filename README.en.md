<div align="center">

# ToolFit

**LLM Post-Training and Evaluation for Reliable Tool Calling**

`PyTorch` · `Qwen2.5` · `BF16 LoRA` · `SFT` · `Mechanistic Interpretability`

[简体中文](README.md) · English · [Implementation](#implementation) · [Results](#results) · [Quick start](#quick-start)

</div>

## Project overview

ToolFit studies three failure modes in LLM tool calling: not calling a tool when the arguments are complete, inventing an argument when one is missing, and forcing a call when no suitable tool exists. The project does post-training and evaluation for the single-turn, single-call setting, where the model chooses between `call`, `clarify` (ask for the missing parameter) and `unavailable` (say no tool fits).

Everything runs on a single RTX 4070 12GB: Qwen2.5-1.5B-Instruct, BF16 LoRA SFT, with simulated data construction, layered scoring, error attribution and multi-seed statistics.

## A real failure case

> 刚切换第 7 个窗口，这个编译作业究竟卡住了还是已经走完流程？
>
> I just switched to window 7. Is this build stuck, or has it finished?

S-Mix-Original treats the "7" as a build-job id and calls a tool instead of asking which job. The [full case with its raw prediction](#failure-case) is traceable end to end. The three findings below cover the cause of that error, what remains after it is fixed, and how it extrapolates.

## Three core findings

| # | Finding | Key numbers | Boundaries |
|---|---|---|---|
| 1 | Mixed training data introduces a positional bias; reordering the tools alone repairs it | biased recipe 1.5B group pass 60.0% → **89.0%** (normal S1 baseline 87.8%) | The Original / PosOnly recipes used here have 360 training samples, 295 distinct request texts and 120 groups — not 360 independent questions; 3B does not reproduce the same-size gain |
| 2 | After the positional repair the model is still triggered into false calls by irrelevant identifiers | PosOnly missing-arg false calls **+18.33 pp**, 95% CI [+12.08, +25.00]; 82 of 83 B-version false calls copy the distractor verbatim | self-built evaluation; intervals conditional on 5 training seeds; the PosOnly-vs-S1 difference-in-differences is **not significant** |
| 3 | Internal gains do not guarantee external reliability | BFCL callable items show negative transfer; ToolACE clarify rate rises to 95.0% on confirmed missing-argument items but over-clarification stays at 53.4% on complete ones | external categories are collinear with tool-schema structure; the semantic audit is single-agent |

Full protocols, denominators, seed counts and scoring definitions are in the [experiment report](reports/ab_validation.en.md).

## Architecture

```mermaid
flowchart TD
    A[Simulated scenarios and tools] --> B[Build three decision conditions]
    B --> C[Check leakage, tool positions and target alignment]
    C --> D[Qwen2.5 · BF16 LoRA fine-tuning]
    D --> E[Generate predictions and execute mock calls]
    D --> F[Reorder tools and intervene on hidden states]
    E --> G[Score outputs and attribute errors]
    F --> H[Measure action scores and position flips]
    G --> I[Aggregate seeds and verify public results]
    H --> I
```

## Implementation

Backbones are Qwen2.5-1.5B-Instruct / Qwen2.5-3B-Instruct; training is BF16 LoRA SFT on a single RTX 4070 12GB. The core comparison used 360 examples and 6,175 supervised tokens per epoch for five epochs.

| Module | Implementation | Source |
|---|---|---|
| Data construction | Derive three conditions from a request, swap out the target tool, and compare request diversity with minimal pairs | [Generator](src/toolfit/data_gen.py) · [Domains](src/toolfit/domains.py) |
| Data auditing | Check split leakage, joint action and position distributions, and paired target token equality | [Positions](src/toolfit/position_study.py) · [Token alignment](src/toolfit/prompts.py) |
| Training | Mask prompt and padding tokens, reweight action tokens (4 modes incl. `full_action`), and normalize accumulated gradients by effective supervision weight | [Trainer and losses](src/toolfit/train.py) |
| Evaluation | Check format, action, tool, argument fields, values, and execution results. Record the first failure stage | [Scorer](src/toolfit/scorer.py) · [Mock runtime](src/toolfit/mock_runtime.py) |
| Interpretability | Reorder tools at fixed weights, track layerwise action scores, and measure recovery and regressions after residual and subspace interventions | [Layer probes](src/toolfit/mech_interp.py) · [Subspace interventions](src/toolfit/causal_subspace.py) |
| Statistics | Average training seeds per group and resample related tool-swap examples together in paired comparisons | [Cluster bootstrap](src/toolfit/stats.py) |

## Results

### 1. How did two balanced datasets produce a biased mix?

S1 uses distinct requests for the three conditions. S2 builds three contrasting cases around each parent request. In each dataset the target tool appeared 30 times in each of four positions across 120 missing-argument examples. The mixing code used the parity of a unit index to select the source and the same index to assign tool positions. Together these rules produced **[0, 60, 0, 60]**.

PosOnly retained all 360 requests, tool sets, answers, and the training budget of the original mix. **Changing only tool order before retraining raised strict group accuracy from 60.00% to 89.00% on the main test and from 37.22% to 72.22% on the natural-language benchmark.**

| Training recipe | Main · 100 groups | Natural language · 72 groups | Orthogonal evaluation · 72 groups |
|---|---:|---:|---:|
| S1 | 87.80% | 72.50% | 77.22% |
| S2 | 84.80% | 67.22% | 65.56% |
| S-Mix-Original | 60.00% | 37.22% | 45.83% |
| S-Mix-PosOnly | 89.00% | 72.22% | 76.11% |
| S-Mix-Balanced | 91.40% | 70.00% | 83.33% |

A group passes only when all three conditions pass strict scoring, including simulated execution for calls. Values are means over five Qwen2.5-1.5B-Instruct training seeds. Balanced also changes source assignment, so PosOnly isolates the ordering intervention. Its 29.00 percentage point gain on the main test has a paired bootstrap 95% interval of [+19.20, +39.80] points across 50 swap blocks.

[Main and Natural language results](reports/results_v2_public.json) · [Orthogonal evaluation results](reports/results_v3_m0_ortho_public.json)

![Group accuracy and missing-argument accuracy by position as training bias increases and reverses](reports/figures/fig1_bias_strength_curve.svg)

### 2. Data repair and loss weighting

These runs use matched seeds 17 and 42. Reweighting kept the biased order and multiplied the cross-entropy weight of action tokens by eight.

| Recipe | Action weight | Main group accuracy | Missing-argument accuracy |
|---|---:|---:|---:|
| S-Mix-Original | 1× | 60.0% | 64.0% |
| S-Mix-Original | 8× | 73.0% | 79.0% |
| S-Mix-PosOnly | 1× | 90.0% | 94.0% |

PosOnly scored **17.0 percentage points** above the weighted run. Its 90.0% here averages two seeds, while the 89.00% above averages five. [Loss ablations](reports/positional_shortcuts.en.md)

### 3. Perfect validation accuracy can hide failures

| Seed | Dev | Orthogonal evaluation | Orthogonal evaluation missing-argument accuracy |
|---:|---:|---:|---:|
| 17 | 92.50% | 86.11% | 95.83% |
| 42 | 100.00% | 90.28% | 100.00% |
| 73 | 95.00% | 94.44% | 98.61% |
| 101 | 95.00% | 87.50% | 94.44% |
| 2026 | 100.00% | 58.33% | 61.11% |

All five runs used Balanced data. Seeds 42 and 2026 passed all 40 validation groups, yet seed 2026 passed only 42 of 72 groups on the orthogonal benchmark. In 27 of its 28 missing-argument failures, it attempted to call the correct tool, three times with an empty string. [Seed analysis](reports/seed_sensitivity.en.md)

### 4. English-letter codes in irrelevant identifiers raise missing-argument false calls

After the order repair, does the model actually understand missing arguments? We built 288 paired inputs across 4 brand-new domains and 24 independent swap blocks: the same missing-argument request with only the irrelevant Chinese identifier replaced by an English-letter code (e.g. 「三号窗口」→「W-3窗口」), with tools, gold, and execution results unchanged. 1.5B, three recipes × 5 training seeds = 4,320 frozen-weight predictions:

| Recipe | Chinese-identifier version | English-code version | Delta (pp) | 95% CI |
|---|---:|---:|---:|---:|
| S-Mix-PosOnly | 16.3% | 34.6% | **+18.33** | [+12.08, +25.00] |
| S1 | 10.0% | 25.4% | **+15.42** | [+8.75, +22.92] |
| S-Mix-Original | 41.3% | 49.6% | **+8.33** | [+4.17, +12.92] |

All 15 seed-level deltas are positive. Of PosOnly's 83 false calls, 82 copy the distractor code verbatim as the argument value (e.g. a gate code `G-3` used as a fitness-class id) — and the **Chinese version copies too**: 33 of the 39 A-version valid false calls copy the distractor in Chinese-numeral form. A and B differ in the *script* of the copied identifier, not in whether copying happens. Of PosOnly's 46 "not-a-false-call → false call" transitions, 42 were a correct clarify in A, 3 asked the wrong field, and 1 was a call whose argument value was the empty string (a complete 27-token JSON object, not a truncated generation). The order repair did not remove this sensitivity; the design estimates the whole-identifier replacement effect and cannot attribute it to Latin letters alone. A post-hoc difference-in-differences gives PosOnly − S1 = +2.92 pp [−1.25, +7.08] — **the interval straddles zero**, so PosOnly cannot be claimed to depend on irrelevant identifiers more than S1. Original − S1 = −7.08 pp [−15.00, +0.83] is likewise not significant. [Design and full results](reports/ab_validation.en.md)

### 5. Transfer to a public benchmark: partial transfer, and negative transfer, on a BFCL subset

After adapting 246 English BFCL v4 tasks (single-function calls and "no usable tool") to the ToolFit single-turn protocol. **This is not a lossless mapping**: 113 of the 146 callable items carry explicit gold constraints on parameters beyond the required one, which this scorer does not check:

| Model | Overall accuracy | "no usable tool" items | callable items (static) |
|---|---:|---:|---:|
| Un-adapted base (1 run) | 61.8% | 46.0% | 83.9% |
| S1 | 53.1% | 78.8% | 40.3% |
| S-Mix-Original | **70.9%** | **84.0%** | 69.4% |
| S-Mix-PosOnly | 54.5% | 76.4% | 44.8% |

The "no suitable tool → report unavailable" semantics do transfer, but callable items show negative transfer. PosOnly vs S1 is not significant (+1.38 pp [−0.57, +3.25]).

Three caveats belong next to that table.

First, **on the 146 callable tasks alone the ranking is Base > Original > PosOnly > S1** (72.6% / 61.9% / 39.5% / 35.5%), which differs from the all-246 ranking above where Original is highest; the two must not be conflated.

Second, **category and schema structure are highly collinear**: all 146 callable items have exactly one required parameter while 84 of the 100 irrelevance items have ≥2 required parameters on every candidate, so the trivial rule "≥2 required parameters → unavailable" already reaches 93.5% action accuracy. That shows a hit-rate metric can largely be explained by structural cues — it does **not** show the models learned the rule, and no mechanism probe was run.

Third, re-scoring under the **extra-output-parameter-check** protocol — which follows the rules published in the official `ast_checker.py::simple_function_checker` (every emitted parameter must be schema-defined and present in `possible_answer` with a matching value; optional parameters may be omitted) but is **not** a full reproduction of the official evaluator — drops the callable rate from 72.6% to 68.5% (base) while preserving the recipe ordering, so the negative-transfer finding is robust to the scoring protocol. This project reports three protocols (frozen required-parameter match, extra-output-parameter check, all-parameter constraint sensitivity); none implements the official evaluation end to end (no type converters and so on), so none is an official BFCL score. Ten of the 100 irrelevance items have a disputed source label — they are a mix of items that should be called and items that need a clarifying question, not ten directly callable items; on the 88-item audit-confirmed subset the positive-transfer gap is wider (five-seed means: base 52.3%, S1 86.1%, Original 91.6%, PosOnly 83.6%). This remains a transfer evaluation combining cross-language and cross-protocol changes, not an official BFCL score.

Because BFCL has no single-turn missing-parameter category, a second public subset (ToolACE: 100 missing-parameter + 100 parameter-complete items) tests the clarify behavior directly: on genuinely missing parameters the action-level clarify rate is S1 77–88% and PosOnly 72–91% (base: 8%, whose typical error is simply issuing a call — 60/100), while on complete requests their call accuracy drops to 18–61%. Two independent public sources show the same *behavioural* change: sensitivity transfers, specificity does not. Whether that means "training moved the when-to-ask decision threshold" cannot be answered here — no threshold, action-score distribution or calibration was measured, so it stays a mechanism hypothesis.

All 200 items were then semantically re-reviewed item by item by a single agent, each with a written reason and evidence — not human multi-annotation. Forty-one items were set aside: 12 source label errors where the request already supplied the value labelled missing, 6 that should be `unavailable`, 14 embedding a fabricated multi-turn dialogue, and 9 ambiguous. A further 11 kept their category but did not meet the confidence or issue gate for the confirmed subset, so they are excluded too. That leaves 148 audit-confirmed items: 72 missing-parameter requests and 76 parameter-complete ones.

On that subset S1 clarifies 95.0% of genuinely missing-parameter requests, over-clarifies 53.4% of complete ones, and calls correctly end to end 43.2%; dropping the disputed items widens the gap rather than narrowing it. Those 76 complete requests across 5 training seeds give 380 predictions, in which S1 over-clarifies 203 times and names the gold required field on 197 of them. Naming the right field shows the model recognised the parameter, not that it judged whether the value still had to be requested — a behavioural gap, not a verified mechanism. Per-prediction attribution over the original 500 is in the full report. [Full design and results](reports/ab_validation.en.md)

### 6. The cost of making the model ask for clarification

A direction fitted on validation data was used to patch one component of the hidden state. For the same request, the second-position run supplied that component to the first-position run. On the original mix, this recovered 96.6% and 100.0% of position-sensitive failures across two seeds. Adding the mean shift to all inputs also made the model ask for clarification on some complete requests. Recovery alone cannot establish that the direction encodes position exclusively.

This probe measures the **three-way decision at the first action token**. It does not score full generation or execution. [Subspace and path interventions](reports/causal_interventions.en.md)

![Recovery and regression from subspace projection and additive steering across ranks](reports/figures/fig_v3_m1_2_subspace_rank_k.svg)

## Failure case

> 刚切换第 7 个窗口，这个编译作业究竟卡住了还是已经走完流程？
>
> I just switched to window 7. Is this build stuck, or has it finished?

**Original mix · S-Mix-Original**

```json
{
  "action": "call",
  "tool": "get_build_status",
  "arguments": {
    "task_id": "7"
  }
}
```

**After retraining with reordered tools · S-Mix-PosOnly**

```json
{
  "action": "clarify",
  "field": "task_id"
}
```

Both runs used seed 17 and were tested with the tool in first position. The original model used the window number as a build ID. PosOnly asked for the missing ID. In a separate check, moving the tool to second position at inference time also fixed this example with the original weights.

[Source sample](data/v1/test_main.jsonl) · `test_id_blk_000_ga_missing_arg`

## Experiment reports

| Report | Research question |
|---|---|
| [Positional shortcuts and data efficiency](reports/positional_shortcuts.en.md) | Why did mixing two recipes drop accuracy to 60%, and why did reordering alone restore it to 89%? |
| [Causal interventions](reports/causal_interventions.en.md) | Can a residual edit restore clarification without breaking valid calls? |
| [Seed sensitivity](reports/seed_sensitivity.en.md) | Why did two runs with perfect development scores pass 65 and 42 of 72 groups? |
| [Supervision design](reports/supervision_design.en.md) | How does request diversity compare with minimal pairs under the same token budget? |
| [Generalization across tool counts and ID formats](reports/generalization_evaluation.en.md) | Why did accuracy rise with more tools, and how much did target position explain? |
| [Anti-shortcut and transfer validation](reports/ab_validation.en.md) | Do irrelevant English-letter codes trigger missing-argument false calls? Does fine-tuning transfer to a public benchmark? |

## Limitations

- All tasks are single-turn, simulated, read-only tool decisions with one required parameter; results do not cover multi-turn or real business execution.
- Headline results use self-authored Chinese simulated data; external validation is limited to transfer tests on two English subsets, BFCL and ToolACE (above). Neither is an official leaderboard score, and both stack a cross-language and a cross-protocol change on top of the transfer itself.
- The 29 pp headline gain means repairing a human-injected positional bias, not a general advantage over normal data construction (plain S1 already reaches 87.8%); the same-size degradation did not replicate on 3B, so the cross-scale claim is limited.
- The new anti-shortcut and transfer materials were authored and reviewed by a single agent, without multi-annotator agreement checks. The ToolACE semantic re-review is likewise single-agent, so it can only be described as a one-person review carrying a per-item reason and evidence.
- External categories are strongly collinear with tool-schema structure (the trivial BFCL rule reaches 93.5%, the trivial ToolACE rule 71%), so hit-rate metrics cannot all be read as semantic ability.
- Every confidence interval is conditional on the current 5 training seeds and carries no between-seed uncertainty.

## Quick start

Reproduction comes in three levels with increasing material requirements:

| Level | What it verifies | Requires |
|---|---|---|
| 1 | Public snapshot recomputation: run public tests and recompute 13 paired bootstrap contrasts from JSON snapshots | no GPU, no model cache |
| 2 | Rescoring from raw predictions: strictly rescore saved generations and recompute statistics | local `runs/` predictions |
| 3 | Actual model inference: regenerate predictions from frozen base and adapters | GPU and model cache |

```bash
git clone https://github.com/fengqing2333/ToolFit.git
cd ToolFit
uv python install 3.11
uv sync --locked --dev

# Level 1: public recomputation (no GPU, no model cache, no runs/)
uv run pytest -q -m "not requires_tokenizer and not requires_runs"
uv run python scripts/build_v2_public_artifacts.py --verify-report --verify-bootstraps
uv run python scripts/recompute_ab_public.py     # recompute every A/B/B2 headline from the public snapshot

# Levels 2/3: anti-shortcut and transfer experiments (rebuild, audit, infer, score, stats)
uv run python scripts/run_ab_anti_shortcut.py build && uv run python scripts/run_ab_anti_shortcut.py audit
uv run python scripts/run_ab_anti_shortcut.py stats --n-boot 10000   # recompute directly when predictions exist
```

Full Level 2/3 commands and external data acquisition are in the [reproducibility guide](docs/REPRODUCIBILITY.md).

[Reproducibility guide](docs/REPRODUCIBILITY.md) · [Review packet](docs/natgen_v2_full_review_packet.md) · [Human review log](data/v2/p6/human_review_log.json)
