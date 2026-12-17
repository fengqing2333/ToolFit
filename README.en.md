<div align="center">

# ToolFit

**LLM Post-Training and Evaluation for Reliable Tool Calling**

`PyTorch` · `Qwen2.5` · `BF16 LoRA` · `SFT` · `Mechanistic Interpretability`

[简体中文](README.md) · English · [Implementation](#implementation) · [Results](#results) · [Quick start](#quick-start)

</div>

## Project overview

ToolFit is a Chinese tool-calling project that combines synthetic data generation, LoRA fine-tuning, simulated execution, and error analysis on one RTX 4070 12GB. The model chooses among three actions. It should call a tool when the request is complete (`call`), ask for a missing argument (`clarify`), or report that no suitable tool is available (`unavailable`).

**Why did the model use window number 7 as a build ID?** Investigating [failures like this one](#failure-case) by reordering tools exposed a positional bias in the training data. Keeping all 360 requests and answers fixed and changing only tool order before retraining raised the 1.5B model’s strict group accuracy from **60% to 89%** across five seeds.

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

| Module | Implementation | Source |
|---|---|---|
| Data construction | Derive three conditions from a request, swap out the target tool, and compare request diversity with minimal pairs | [Generator](src/toolfit/data_gen.py) · [Domains](src/toolfit/domains.py) |
| Data auditing | Check split leakage, joint action and position distributions, and paired target token equality | [Positions](src/toolfit/position_study.py) · [Token alignment](src/toolfit/prompts.py) |
| Training | Mask prompt and padding tokens, reweight action tokens, and normalize accumulated gradients by effective supervision weight | [Trainer and losses](src/toolfit/train.py) |
| Evaluation | Check format, action, tool, argument fields, values, and execution results. Record the first failure stage | [Scorer](src/toolfit/scorer.py) · [Mock runtime](src/toolfit/mock_runtime.py) |
| Interpretability | Reorder tools at fixed weights, track layerwise action scores, and measure recovery and regressions after residual and subspace interventions | [Layer probes](src/toolfit/mech_interp.py) · [Subspace interventions](src/toolfit/causal_subspace.py) |
| Statistics | Average training seeds per group and resample related tool-swap examples together in paired comparisons | [Cluster bootstrap](src/toolfit/stats.py) |

## Stack and experimental setup

| Module | Experimental design |
|---|---|
| Backbone | Qwen2.5-1.5B-Instruct / Qwen2.5-3B-Instruct |
| Fine-tuning | BF16 LoRA SFT |
| Data Construction | Original simulated tool calls and minimal pairs |
| Training Objective | Cross-Entropy, Action Token Reweighting |
| Controlled Experiments | Position Intervention, Reverse Bias, Fixed-Step Scaling |
| Interpretability | Logit Lens, Activation Patching, PCA, Subspace Intervention |
| Evaluation | [Strict structured scoring](src/toolfit/scorer.py) and simulated tool execution |
| Statistics | Multi-Seed Evaluation, Paired Cluster Bootstrap |
| Hardware | NVIDIA RTX 4070 12GB |

The core comparison used 360 examples and 6,175 supervised tokens per epoch for five epochs.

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

### 4. The cost of making the model ask for clarification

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

## Quick start

Install [uv](https://docs.astral.sh/uv/) to run the public tests and recompute 13 paired bootstrap contrasts from the snapshot without a GPU or model weights.

```bash
git clone https://github.com/fengqing2333/ToolFit.git
cd ToolFit
uv python install 3.11
uv sync --locked --dev
uv run pytest -q -m "not requires_tokenizer and not requires_runs"
uv run python scripts/build_v2_public_artifacts.py --verify-report --verify-bootstraps
```

[Reproducibility guide](docs/REPRODUCIBILITY.md) · [Review packet](docs/natgen_v2_full_review_packet.md) · [Human review log](data/v2/p6/human_review_log.json)
