<div align="center">

# ToolFit

**中文工具调用中的数据质量、位置捷径与后训练鲁棒性研究**

*Data Quality, Positional Shortcuts, and Post-Training Robustness in Chinese Tool Calling*

简体中文 · [English](README.en.md) · [核心发现](#核心研究发现) · [实验方法](#实验方法) · [研究报告](#研究报告)

`Qwen2.5` · `LoRA` · `SFT` · `Mechanistic Interpretability` · `PyTorch`

</div>

## 研究简介

**为什么模型选对了工具，却编造了参数？** 在一次编译任务查询中，用户只提到了“第 7 个窗口”，模型却把 7 当成任务编号。把同一个工具从列表第一位移到第二位，模型就改为追问编号。

ToolFit 用原创中文模拟场景研究工具调用中的三种决策。当信息齐全时，模型应调用工具（`call`）。缺少必要参数时，应追问（`clarify`）。工具列表中缺少所需能力时，应明确说明无法调用（`unavailable`）。

实验在单张 RTX 4070 12GB 上微调 Qwen2.5-1.5B 和 3B，结合数据消融、同题位置干预与模型内部分析，研究工具顺序如何影响决策。

## 核心研究问题

- **RQ1 · 数据组织**　监督预算相同时，扩大请求覆盖和构造最小对照样本各有什么效果？
- **RQ2 · 位置捷径**　两份各自均衡的数据混合后，模型为什么会依赖工具顺序？
- **RQ3 · 修复方法**　调整工具排列与提高动作损失权重，哪种方法更能减少误调用？
- **RQ4 · 内部机制**　改变模型内部状态能否恢复追问判断？会不会误伤本应调用的请求？
- **RQ5 · 训练稳定性**　修复数据后，不同随机种子在新场景中的表现是否一致？

## 核心研究发现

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

在这组对照中，修复排列比损失加权高 **17.0 个百分点**。这里的 90.0% 是两个种子的均值，上表的 89.00% 覆盖五个种子。[损失函数消融](reports/v2_report.md)

### 3. 验证集满分仍会掩盖缺参错误

| 训练种子 | 验证集 | 正交泛化集 | 正交泛化集缺参正确率 |
|---:|---:|---:|---:|
| 17 | 92.50% | 86.11% | 95.83% |
| 42 | 100.00% | 90.28% | 100.00% |
| 73 | 95.00% | 94.44% | 98.61% |
| 101 | 95.00% | 87.50% | 94.44% |
| 2026 | 100.00% | 58.33% | 61.11% |

五次训练都使用 Balanced 数据。种子 42 和 2026 在验证集上都通过了全部 40 组，但后者在正交泛化集上只通过 42/72 组。它的 28 次缺参失败中，27 次选中了正确工具并尝试调用，其中 3 次提交了空字符串。[异常种子诊断](reports/v3_m0_1_anomaly_diagnosis.md)

### 4. 恢复追问判断的代价

先在验证集上估计一个方向。再对同一道题，把目标工具排第二时的内部状态沿该方向投影，替换排第一时的对应分量。在原混合模型上，两个种子分别恢复了 96.6% 和 100.0% 的位置翻转样本。直接给所有输入加上平均位移，也会让部分本该调用的请求转向追问。仅凭恢复率还不能断定这个方向只编码位置。

这里衡量的是**动作首 token 的三选一判断**，完整生成和模拟执行不在此指标内。[子空间与路径干预](reports/v3_m1_report.md)

![不同维数的子空间投影与加性干预对错误恢复和正确样本退化的影响](reports/figures/fig_v3_m1_2_subspace_rank_k.svg)

## 实验方法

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

核心配方对照每轮使用 360 条样本、6,175 个监督 token，训练 5 轮。评测时先按原题汇总种子表现，再按互换块配对重采样，避免重复计算测试样本。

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

## 研究报告

| 主题 | 实验与证据 |
|---|---|
| [监督数据组织](reports/v1_report.md) | 请求覆盖与最小对照样本 |
| [位置捷径与数据效率](reports/v2_report.md) | 位置干预、损失加权、训练规模与模型规模 |
| [正交泛化评测](reports/v2_1_m0_execution_report.md) | 工具数量、编号形态与槽位混杂 |
| [训练种子敏感性](reports/v3_m0_1_anomaly_diagnosis.md) | 逐题位置翻转、编造来源与决策裕度 |
| [模型内部机制](reports/v3_m1_report.md) | 残差投影、注意力头与直接路径 |

## 快速复现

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

## 研究局限

- 实验使用原创单轮模拟请求，尚未验证真实业务中的多轮工具调用。
- 训练对照覆盖 Qwen2.5 的两个模型规模，跨模型家族的效果仍需验证。
- 三个测试集均已用于误差分析。配对置信区间反映给定训练运行下的测试抽样波动，无法覆盖重新训练的全部不确定性。
- 内部状态干预属于探索性分析。动作判断恢复不代表完整调用成功，也不能单独证明模型学到了独立的位置方向。
