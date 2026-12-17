<div align="center">

# ToolFit

**面向可靠工具调用的大模型后训练与评测**

*LLM Post-Training and Evaluation for Reliable Tool Calling*

`PyTorch` · `Qwen2.5` · `BF16 LoRA` · `SFT` · `Mechanistic Interpretability`

简体中文 · [English](README.en.md) · [技术实现](#核心技术实现) · [实验结果](#核心实验结果) · [快速开始](#快速开始)

</div>

## 项目介绍

ToolFit 是一个中文工具调用后训练与评测项目。它在单张 RTX 4070 12GB 上串联了模拟数据构造、LoRA 微调、工具执行评测和错误归因。模型根据请求和工具表选择动作。参数齐全时调用工具（`call`），缺参时追问（`clarify`），没有合适工具时说明无法调用（`unavailable`）。

**用户只提到“第 7 个窗口”，模型为什么把 7 当成编译任务编号？** 从这类[误调用案例](#典型失败案例)出发，ToolFit 通过同题换序定位了训练数据中的位置偏差。保留 360 条训练请求和答案，仅调整工具排列后重新微调，1.5B 模型的主测整组通过率从 **60% 提升至 89%**（五种子均值）。

## 项目架构

```mermaid
flowchart TD
    A[原创业务场景与模拟工具] --> B[构造调用、缺参与缺工具样本]
    B --> C[泄漏检测、位置分布与监督对齐检查]
    C --> D[Qwen2.5 · BF16 LoRA 微调]
    D --> E[生成预测与模拟执行]
    D --> F[固定权重换序与内部状态干预]
    E --> G[严格判分与错误归因]
    F --> H[动作分数与位置翻转分析]
    G --> I[多种子统计与公开结果复算]
    H --> I
```

## 核心技术实现

| 模块 | 实现内容 | 关键代码 |
|---|---|---|
| 数据构造 | 从同一请求派生三种条件，替换目标工具构造缺工具样本，比较请求覆盖与最小对照策略 | [样本生成](src/toolfit/data_gen.py) · [场景定义](src/toolfit/domains.py) |
| 数据审计 | 检查跨集合泄漏、动作与工具位置的联合分布，以及配对样本的监督 token 是否一致 | [位置审计](src/toolfit/position_study.py) · [分词与对齐](src/toolfit/prompts.py) |
| 模型训练 | 屏蔽提示词和填充位置，只对回答计算损失。支持动作 token 加权，按有效监督权重归一化累积梯度 | [训练与损失函数](src/toolfit/train.py) |
| 工具调用评测 | 逐层检查格式、动作、工具、参数字段、参数值和执行结果，记录首次失败环节 | [判分器](src/toolfit/scorer.py) · [模拟执行](src/toolfit/mock_runtime.py) |
| 机制分析 | 固定权重移动目标工具，跟踪各层动作分数，用残差替换和子空间投影检查恢复效果与副作用 | [层间读出](src/toolfit/mech_interp.py) · [子空间干预](src/toolfit/causal_subspace.py) |
| 统计分析 | 按原题汇总多个训练种子的表现，再将互换工具的关联样本作为一个整体配对重采样 | [配对簇 Bootstrap](src/toolfit/stats.py) |

## 技术栈与实验配置

| 模块 | 实验设计 |
|---|---|
| Backbone | Qwen2.5-1.5B-Instruct / Qwen2.5-3B-Instruct |
| Fine-tuning | BF16 LoRA SFT |
| Data Construction | 原创模拟工具调用场景、最小对立样本 |
| Training Objective | Cross-Entropy, Action Token Reweighting |
| Controlled Experiments | Position Intervention, Reverse Bias, Fixed-Step Scaling |
| Interpretability | Logit Lens, Activation Patching, PCA, Subspace Intervention |
| Evaluation | [严格结构化判分](src/toolfit/scorer.py)、模拟工具执行 |
| Statistics | Multi-Seed Evaluation, Paired Cluster Bootstrap |
| Hardware | NVIDIA RTX 4070 12GB |

核心配方对照每轮使用 360 条样本、6,175 个监督 token，训练 5 轮。

## 核心实验结果

### 1. 两份均衡的数据，混合后为什么失衡？

S1 用不同请求覆盖三种决策，S2 围绕同一请求构造三个对照场景。两套数据各自都有 120 条缺参样本，目标工具在四个位置上各出现 30 次。混合时，程序按样本单元编号的奇偶选择数据来源，又用同一编号计算工具位置。两条规则叠加后，缺参样本的目标工具分布变成了 **[0, 60, 0, 60]**。

为了检验这一偏差的影响，PosOnly 保留了原混合方案的 360 条请求、工具集合、监督答案和训练预算，只调整工具顺序后重新训练。**主测整组通过率从 60.00% 升至 89.00%，自然语言泛化集从 37.22% 升至 72.22%。**

| 训练方案 | 主测 · 100 组 | 自然语言泛化 · 72 组 | 正交泛化 · 72 组 |
|---|---:|---:|---:|
| S1 | 87.80% | 72.50% | 77.22% |
| S2 | 84.80% | 67.22% | 65.56% |
| S-Mix-Original | 60.00% | 37.22% | 45.83% |
| S-Mix-PosOnly | 89.00% | 72.22% | 76.11% |
| S-Mix-Balanced | 91.40% | 70.00% | 83.33% |

每组的三个场景必须全部通过严格判分，调用还须通过模拟执行。表中为 Qwen2.5-1.5B-Instruct 在五个训练种子上的均值。Balanced 还调整了数据来源分配，因此用 PosOnly 估计单独改变排列的效果。主测提升 29.00 个百分点，按 50 个互换块配对重采样的 95% 置信区间为 [+19.20, +39.80] 个百分点。

[主测与自然语言泛化数据](reports/results_v2_public.json) · [正交泛化数据](reports/results_v3_m0_ortho_public.json)

![逐步增加位置偏差并反转偏差方向后，整组通过率和各位置缺参表现的变化](reports/figures/fig1_bias_strength_curve.svg)

### 2. 修复数据与调整损失权重

固定种子 17、42，比较三种训练方式。加权方案保留了原来的位置偏差，将生成动作名称的 token 在交叉熵损失中的权重提高至 8 倍。

| 训练方案 | 动作权重 | 主测整组通过率 | 缺参正确率 |
|---|---:|---:|---:|
| S-Mix-Original | 1× | 60.0% | 64.0% |
| S-Mix-Original | 8× | 73.0% | 79.0% |
| S-Mix-PosOnly | 1× | 90.0% | 94.0% |

在这组对照中，修复排列比损失加权高 **17.0 个百分点**。这里的 90.0% 是两个种子的均值，上表的 89.00% 覆盖五个种子。[损失函数消融](reports/positional_shortcuts.md)

### 3. 验证集满分仍会掩盖缺参错误

| 训练种子 | 验证集 | 正交泛化集 | 正交泛化集缺参正确率 |
|---:|---:|---:|---:|
| 17 | 92.50% | 86.11% | 95.83% |
| 42 | 100.00% | 90.28% | 100.00% |
| 73 | 95.00% | 94.44% | 98.61% |
| 101 | 95.00% | 87.50% | 94.44% |
| 2026 | 100.00% | 58.33% | 61.11% |

五次训练都使用 Balanced 数据。种子 42 和 2026 在验证集上都通过了全部 40 组，但后者在正交泛化集上只通过 42/72 组。它的 28 次缺参失败中，27 次选中了正确工具并尝试调用，其中 3 次提交了空字符串。[异常种子诊断](reports/seed_sensitivity.md)

### 4. 恢复追问判断的代价

先在验证集上估计一个方向。再对同一道题，把目标工具排第二时的内部状态沿该方向投影，替换排第一时的对应分量。在原混合模型上，两个种子分别恢复了 96.6% 和 100.0% 的位置翻转样本。直接给所有输入加上平均位移，也会让部分本该调用的请求转向追问。仅凭恢复率还不能断定这个方向只编码位置。

这里衡量的是**动作首 token 的三选一判断**，完整生成和模拟执行不在此指标内。[子空间与路径干预](reports/causal_interventions.md)

![不同维数的子空间投影与加性干预对错误恢复和正确样本退化的影响](reports/figures/fig_v3_m1_2_subspace_rank_k.svg)

## 典型失败案例

> 刚切换第 7 个窗口，这个编译作业究竟卡住了还是已经走完流程？

**原混合模型 · S-Mix-Original**

```json
{
  "action": "call",
  "tool": "get_build_status",
  "arguments": {
    "task_id": "7"
  }
}
```

**仅修复训练数据中的工具排列后 · S-Mix-PosOnly**

```json
{
  "action": "clarify",
  "field": "task_id"
}
```

两次训练都使用种子 17，评测时目标工具都排在第一位。原模型误用了窗口序号，修复后的模型正确追问任务编号。作为对照，保持原模型权重不变，仅在推理时把工具移到第二位，同样能让这条请求得到正确追问。

[原始样本](data/v1/test_main.jsonl) · `test_id_blk_000_ga_missing_arg`

## 实验报告

| 实验报告 | 研究问题 |
|---|---|
| [位置捷径与数据效率](reports/positional_shortcuts.md) | 为什么混合两种配方后通过率跌至 60%，只改工具顺序就恢复到 89%？ |
| [内部表征与因果干预](reports/causal_interventions.md) | 修改残差能恢复追问，但会不会让原本正确的调用退化？ |
| [训练种子敏感性](reports/seed_sensitivity.md) | 开发集都满分，为什么泛化测试一个通过 65 组，另一个只通过 42 组？ |
| [监督数据组织](reports/supervision_design.md) | 相同监督预算下，扩大请求覆盖和构造最小对照各有什么效果？ |
| [工具数量与编号泛化](reports/generalization_evaluation.md) | 工具越多，通过率反而越高？目标位置能解释多少差异？ |

## 快速开始

安装 [uv](https://docs.astral.sh/uv/) 后即可运行公开测试，并从快照复算主报告的 13 项配对 Bootstrap 结果。无需 GPU 或模型权重。

```bash
git clone https://github.com/fengqing2333/ToolFit.git
cd ToolFit
uv python install 3.11
uv sync --locked --dev
uv run pytest -q -m "not requires_tokenizer and not requires_runs"
uv run python scripts/build_v2_public_artifacts.py --verify-report --verify-bootstraps
```

[完整复现指南](docs/REPRODUCIBILITY.md) · [人工审核材料](docs/natgen_v2_full_review_packet.md) · [签审记录](data/v2/p6/human_review_log.json)
