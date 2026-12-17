# ToolFit

**Data Quality, Positional Shortcuts, and Post-Training Robustness in Chinese Tool Calling**

[简体中文](README.md) · English · [Research reports](#research-reports) · [Reproducibility](docs/REPRODUCIBILITY.md)

## Why does a model pick the right tool and invent its argument?

> 刚切换第 7 个窗口，这个编译作业究竟卡住了还是已经走完流程？
>
> I just switched to window 7. Is this build stuck, or has it finished?

The user never supplied a build ID. A fine-tuned Qwen2.5-1.5B selected the correct tool but used the window number as the build ID. With the weights and request fixed, moving the target tool from first to second made the model ask for the missing ID.

| Target position | Model output |
|---|---|
| First | `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "7"}}` |
| Second | `{"action": "clarify", "field": "task_id"}` |

[Source sample](data/v1/test_main.jsonl) · `test_id_blk_000_ga_missing_arg` · S-Mix-Original, seed 17

ToolFit uses original Chinese simulations to study three decisions. A model should call a tool when the request is complete (`call`), ask for a missing argument (`clarify`), or report that the required tool is absent (`unavailable`).

What shortcuts can training data introduce? How does changing tool order compare with reweighting the loss? Do the gains hold across training seeds and new scenarios?

## How did two balanced datasets produce a biased mix?

S1 uses distinct requests for the three conditions. S2 builds three contrasting cases around each parent request. In each dataset the target tool appeared 30 times in each of four positions across 120 missing-argument examples. The mixing code used the parity of a unit index to select the source and the same index to assign tool positions. Together these rules produced **[0, 60, 0, 60]**.

PosOnly retained all 360 requests, tool sets, answers, and the training budget of the original mix. **Changing only tool order before retraining raised strict group accuracy from 60.00% to 89.00% on the main test and from 37.22% to 72.22% on NatGen V2.**

| Training recipe | Main · 100 groups | NatGen V2 · 72 groups | Ortho V3 · 72 groups |
|---|---:|---:|---:|
| S1 | 87.80% | 72.50% | 77.22% |
| S2 | 84.80% | 67.22% | 65.56% |
| S-Mix-Original | 60.00% | 37.22% | 45.83% |
| S-Mix-PosOnly | 89.00% | 72.22% | 76.11% |
| S-Mix-Balanced | 91.40% | 70.00% | 83.33% |

A group passes only when all three conditions pass strict scoring, including simulated execution for calls. Values are means over five Qwen2.5-1.5B-Instruct training seeds. Balanced also changes source assignment, so PosOnly isolates the ordering intervention. Its 29.00 percentage point gain on the main test has a paired bootstrap 95% interval of [+19.20, +39.80] points across 50 swap blocks.

[Main and NatGen V2 results](reports/results_v2_public.json) · [Ortho V3 results](reports/results_v3_m0_ortho_public.json)

![Group accuracy and missing-argument accuracy by position as training bias increases and reverses](reports/figures/fig1_bias_strength_curve.svg)

## Which interventions helped?

### Data repair and loss weighting

For matched seeds 17 and 42, the original mix scored 60.0% on the main test. Giving action tokens eight times the loss weight raised the score to 73.0%. PosOnly with uniform weighting reached 90.0%, **17.0 points above the weighted run**. [Loss ablations](reports/v2_report.md)

### Perfect validation accuracy can hide failures

The five Balanced runs passed 62, 65, 68, 63, and 42 groups on Ortho V3. The last run (seed 2026) passed all 40 validation groups but only 44 of 72 missing-argument cases on Ortho V3. In 27 of its 28 failures, it attempted to call the correct tool, three times with an empty string. Changing tool order flipped the verdict on 17 requests. [Seed analysis](reports/v3_m0_1_anomaly_diagnosis.md)

### The cost of making the model ask for clarification

A direction fitted on validation data was used to patch one component of the hidden state. For the same request, the second-position run supplied that component to the first-position run. On the original mix, this recovered 96.6% and 100.0% of position-sensitive failures across two seeds. Adding the mean shift to all inputs also made the model ask for clarification on some complete requests. Recovery alone cannot establish that the direction encodes position exclusively.

This probe measures the **three-way decision at the first action token**. It does not score full generation or execution. [Subspace and path interventions](reports/v3_m1_report.md)

![Recovery and regression from subspace projection and additive steering across ranks](reports/figures/fig_v3_m1_2_subspace_rank_k.svg)

## Methods and scope

- **Training** — BF16 LoRA on Qwen2.5-1.5B and 3B-Instruct using one RTX 4070 12GB. The core recipe comparison used 360 examples and 6,175 supervised tokens per epoch for five epochs.
- **Evaluation** — The [strict scorer](src/toolfit/scorer.py) checks format, action, tool, argument fields, values, and simulated execution. Outcomes are averaged across seeds per group before resampling paired swap blocks.
- **Limits** — The tasks are single-turn simulations. All three test sets have been examined for errors. The interval above measures test sampling uncertainty conditional on the fitted models. It does not cover new training seeds or production deployments.

## Research reports

| Topic | Evidence |
|---|---|
| [Supervision design](reports/v1_report.md) | Request diversity and minimal pairs |
| [Positional shortcuts and data efficiency](reports/v2_report.md) | Order interventions, loss weighting, data and model scale |
| [Orthogonal evaluation](reports/v2_1_m0_execution_report.md) | Tool count, ID style, and residual position confounding |
| [Seed sensitivity](reports/v3_m0_1_anomaly_diagnosis.md) | Within-request flips, fabricated arguments, and decision margins |
| [Model internals](reports/v3_m1_report.md) | Residual projections, attention heads, and direct paths |

## Quick verification

With [uv](https://docs.astral.sh/uv/) installed, run these commands from the repository root to verify the main report tables and 13 paired bootstrap contrasts from the public snapshot. No GPU or model weights are required.

```bash
uv python install 3.11
uv sync --locked --dev
uv run python scripts/build_v2_public_artifacts.py --verify-report --verify-bootstraps
```

[Reproducibility guide](docs/REPRODUCIBILITY.md) · [Review packet](docs/natgen_v2_full_review_packet.md) · [Human review log](data/v2/p6/human_review_log.json)
