<div align="center">

# ToolFit

**面向中文工具调用的监督微调数据效率、位置捷径与决策鲁棒性研究**

**简体中文** | [English](README.en.md)

[![Release](https://img.shields.io/badge/release-v2.1.0-2563eb.svg)](https://github.com/fengqing2333/ToolFit/releases/tag/v2.1.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab.svg)](pyproject.toml)
[![Public CI](https://github.com/fengqing2333/ToolFit/actions/workflows/ci.yml/badge.svg)](https://github.com/fengqing2333/ToolFit/actions/workflows/ci.yml)

</div>

**目录** · [项目简介](#项目简介) · [核心研究交付物](#核心研究交付物) · [核心发现摘要](#核心发现摘要) · [快速开始](#快速开始) · [复现与验证体系](#公开仓库复现与三层验证体系) · [仓库目录结构](#仓库目录结构) · [贡献与引用](#参与贡献引用与开源许可)

---

## 项目简介

ToolFit 是一个严格受控的后训练算法与数据质量研究项目，研究小参数中文指令模型（`Qwen2.5-1.5B-Instruct` 与 `Qwen2.5-3B-Instruct`）在**完全相同的监督预算**（`360` 条训练样本 / `6,175` 个监督答案 token，逐样本 `target_token_ids` 100% 对齐）下，如何学会在三种工具调用决策之间做出可靠判断：

- **`call`**：参数完整且存在匹配工具时准确调用并完成确定性模拟执行；
- **`clarify`**：所需工具存在但关键参数缺失时克制不编造，精准追问缺失字段；
- **`unavailable`**：当前工具表缺少所需能力时明确拒绝，不乱调干扰工具。

全项目在单张消费级 RTX 4070 12GB 上完成了 **11 个实验阶段、111 次 BF16 LoRA 训练**（纯训练 GPU 时间 14.88 小时；其中含 4 次 `v1_m3_verify` 基础设施验证跑，正式研究训练为 107 次 / 14.68 小时）。所有核心表格均由隐私审计后的机器可读快照自动渲染，并受自动化一致性测试保护。

---

## 核心研究交付物

- **最终综合研究报告（v2.0.0）**：[reports/v2_report.md](reports/v2_report.md)（严格区分 **Class A 直接事实**、**Class B 受控机制解释** 与 **Class C 待验证机制假设**，全部 9 张主表自动生成）
- **隐私审计后的公开结构化快照**：[reports/results_v2_public.json](reports/results_v2_public.json)（内置脱敏逐组 `0/1` 严格通过矩阵，无需本地 `runs/` 即可校验 9 张报告表、独立复算 13 项配对簇 Bootstrap 95% CI 并重绘 6 张矢量图）
- **真实数据矢量图表**：`reports/figures/fig1_bias_strength_curve.svg` – `fig6_multiseed_and_natgen_v2.svg`
- **完整 72 组 `test_natgen_v2` 人工审核材料**：[docs/natgen_v2_full_review_packet.md](docs/natgen_v2_full_review_packet.md)（覆盖全部 3/4/5 工具表定义、请求与标准 JSON 答案，当前保留 `automated_audit_only_pending_human_review` 并披露工具数 × 属性混杂）
- **`v2.1.0`（M0 + M0.1）新增交付物**：
  - **正交集与 34 模型零重训基线报告**：[reports/v2_1_m0_execution_report.md](reports/v2_1_m0_execution_report.md) & [reports/results_v3_m0_ortho_public.json](reports/results_v3_m0_ortho_public.json)（`data/v3/natgen_ortho_v3.jsonl`，72 组 / 36 互换块 / 14 项 Cramér's V = `0.0000`）
  - **`test_natgen_v2` 真实人工签审记录**：[data/v2/p6/human_review_log.json](data/v2/p6/human_review_log.json)（`review_status = "human_reviewed"`，`62 approved / 10 flagged_minor / 0 flagged_ambiguous`，原始纪要见 [docs/natgen_v2_human_signoff_record.md](docs/natgen_v2_human_signoff_record.md)；历史冻结 `v2.0.0` 数据与快照零改动）
  - **M0.1 异常种子探索性诊断（Class C，零重训）**：[reports/v3_m0_1_anomaly_diagnosis.md](reports/v3_m0_1_anomaly_diagnosis.md) & [reports/results_v3_m0_1_diag_public.json](reports/results_v3_m0_1_diag_public.json)（保留全部 5 种子；`seed2026` 等权 `pos_1 vs non_pos_1 = -18.75 pp`、槽位合并 `-19.91 pp`；并明确披露已逐题排查的 `natgen_ortho_v3` / `test_main` / `test_natgen_v2` 不再声称为未观察独立盲测集）
- **下一阶段规划（`v2.1 → v3.0`）**：[docs/ROADMAP_V3.md](docs/ROADMAP_V3.md)（M1 因果子空间与路径补丁、M2 算法验收方案见 [docs/M2_ALGORITHM_ACCEPTANCE_PLAN.md](docs/M2_ALGORITHM_ACCEPTANCE_PLAN.md)——M2 当前暂缓）
- **V1 历史基线报告**：[reports/v1_report.md](reports/v1_report.md)

---

## 核心发现摘要

> 本节全部数字与 [reports/results_v2_public.json](reports/results_v2_public.json) 严格一致，并由自动化一致性测试逐项守护。

1. **提示词失败存在“编造调用”与“过度拒绝”两类对立机制**：`1.5B/3B` 基座格式合法率达 `94.00%–100.00%`，但 `test_main` 整组严格通过率仅 `0.00%–9.00%`（`test_natgen_v2` 为 `0.00%–11.11%`）。`1.5B Normal`（编造率 `78.0%`）、`1.5B Strong`（编造率 `68.0%`）和 `3B Normal`（`55.0%`）主要因缺参编造失败；而 **`3B Strong` 将编造率压至 `3.0%`，却转向严重过度拒绝**（`65/100` 缺参题与 `44/100` 可调用题输出 `unavailable`，导致 `callable = 38.0%`、`missing_arg = 22.0%`、`missing_tool = 98.0%`、`natgen_v2 = 8/72 = 11.11%`）。360 条 BF16 LoRA SFT 将 `1.5B S-Mix-Balanced` 提升至 `92.50%`（匹配 2 种子 `[17,42]`；5 种子 `91.40 ± 3.65%`），`3B S-Mix-Balanced` 提升至 `96.50 ± 2.12%`（2 种子 `[17,42]`）。
2. **角色轮换修正了 V1 初始排序，极低数据量下 `S2` 显著占优**：跨 3 套 X/Y/Z 角色轮换 × 2 种子（`12` 次训练），`N=360` 时 `S2 - S1 = -0.17 pp [-3.00, +2.67]`（跨域 `-0.83 pp [-5.83, +3.75]`）；但在固定 150 步、`N=120` 极低数据量下（2 种子 `[17,42]`），`S2` 以 `+25.0 pp [+18.5, +32.0]` 显著领先 `S1`（`83.5%` vs `58.5%`）。
3. **奇偶耦合导致的位置捷径与探索性内部探针**：`S-Mix-Original` 的 `[0,60,0,60]` 缺参槽位偏差导致 `pos_1` 坍塌至 `4.5%`；固定权重置换、`Bias-0..100` + `Reverse-Bias`（`moved_sample_count = 0..150` / `360` 样本）与 `PosOnly` 最小干预重训（5 种子 `+29.00 pp`）证实了位置偏差的因果作用。探索性 28 层 Logit Lens 在 `L19–L24` 出现读出分化（峰值 `-9.54` logits），完整残差流 Activation Patching 在中后期层呈现高敏感性（`paired_pos2_patch` 中层块 `L9–L18` 归一化 margin restoration 为 `seed17 = 91.83%`、`seed42 = 91.10%`，单层峰值 `L22/L24` 为 `100.14%`；`cross_sample_pos2_control` 中层块为 `94.36% / 94.92%`，晚期块为 `101.95% / 102.17%`）；是否存在独立低秩位置方向或仅为通用 `clarify` 动作偏好注入，严格作为待验证机制假设（Class C）保留。
4. **数据修复优于损失加权，捷径坍塌具尺度依赖性**：`PosOnly` 与 `Balanced` 在 5 种子上带来 `+29.00 pp` / `+31.40 pp` 恢复；在匹配 2 种子 `[17,42]` 口径下，纯数据修复领先 `Orig + full_action_w8` **`17.0–19.5 pp`**（`90.0% / 92.5%` vs `73.0%`；匹配 3 种子 `[17,42,73]` 下 `Balanced 92.67%` 领先 `68.33%` 达 `+24.33 pp`）。`3B` 在 `S-Mix-Original` 上抵抗离散坍塌（`95.00 ± 0.00%`），但 Decision Margin 仍暴露 `-2.12` logits 潜伏侵蚀。
5. **独立盲测 `test_natgen_v2`（72 组）**：1.5B 5 种子下 `PosOnly`（`72.22 ± 2.20%`, `+35.00 pp`）与 `Balanced`（`70.00 ± 3.49%`，五种子通过组数 `49/72, 49/72, 52/72, 54/72, 48/72`，`+32.78 pp`）显著修复 `Original`（`37.22 ± 6.16%`）；`3B Balanced` 达 `79.86 ± 6.87%`（较匹配 2 种子 `1.5B Balanced 68.06%` 高 `+11.81 pp [+4.17, +19.44]`），主要剩余瓶颈为中英混合编号过度去前缀（`mixed_cn_en_id` 合计 `40/68 = 58.82%`）。

6. **`v2.1.0` 正交基准 `natgen_ortho_v3` 与 M0.1 诊断**：在解除 `table_size × (domain, attribute)` 混杂的 72 组正交集上（34 个冻结 `v2.0.0` 模型零重训），`1.5B S-Mix-Balanced`（5 种子 `83.33 ± 14.33%`）与 `3B S-Mix-Balanced`（2 种子 `95.83 ± 3.93%`）大幅领先 `1.5B Original`（`45.83 ± 8.51%`）；`3B Balanced size 4−3` 虽原始 Bootstrap CI 未跨 0，但 12 单元仅 4 个非零且全来自 `seed42`（精确符号翻转 `p = 0.125`），不表述为确定性工具数收益。M0.1 探索性诊断定位了 `1.5B Balanced seed2026`（`42/72`）的缺参 `clarify` 决策 margin 偏低与 `pos_1` 凹陷（`-18.75 pp` 等权 / `-19.91 pp` 合并）。

<p align="center">
  <img src="reports/figures/fig1_bias_strength_curve.svg" alt="Positional Bias Strength Curve" width="92%">
</p>
<p align="center">
  <img src="reports/figures/fig6_multiseed_and_natgen_v2.svg" alt="Multi-Seed Sensitivity and Blind NatGen-v2" width="92%">
</p>

---

## 快速开始

本项目锁定 **Python 3.11**（`requires-python = ">=3.11,<3.12"`）与锁文件 `uv.lock`：

```bash
# 克隆仓库
git clone https://github.com/fengqing2333/ToolFit.git
cd ToolFit

# 安装 uv（如尚未安装）：https://docs.astral.sh/uv/
# 创建 Python 3.11 环境并按 uv.lock 精确同步依赖（含 pytest）
uv python install 3.11
uv sync --locked --dev

# 激活虚拟环境（Windows PowerShell）
.\.venv\Scripts\Activate.ps1
# Linux / macOS：source .venv/bin/activate
```

---

## 公开仓库复现与三层验证体系

模型权重、本地模型缓存与原始运行产物（`runs/`、`.cache/`、`.venv/`）不纳入 Git 版本控制。测试与复现命令按外部依赖清晰分为三层：

| 验证层级 | 命令 | 所需外部依赖 | 可验证内容说明 |
|---|---|---|---|
| **1a. 纯公开仓库（无 `runs/`、无模型缓存）** | `pytest -v -m "not requires_tokenizer and not requires_runs"` | **无**（纯 CPU） | 协议解析、6 层判分、模拟执行、数据泄漏与碰撞审计、加权损失梯度等价性、公开快照隐私与报告 9 张自动表一致、13 项配对簇 Bootstrap 独立复算、6 张 SVG 确定性重绘、72 组 NatGen 审核包完整性与全库零绝对路径 |
| **1b. 纯公开仓库（全量运行自动识别缺失依赖）** | `pytest -v` | **无**（纯 CPU） | 纯公开用例全部 `PASSED`；`requires_tokenizer` 与 `requires_runs` 用例通过 `tests/conftest.py` 环境检测显式 `SKIPPED`（`0 failed, 0 errors`） |
| **1c. 公开快照表格 + Bootstrap 独立复算** | `python scripts/build_v2_public_artifacts.py --verify-report --verify-bootstraps` | **无**（纯 CPU） | 逐字节校验 `reports/v2_report.md` 9 张自动表，并直接基于 `reports/results_v2_public.json` 中的脱敏逐组 `0/1` 通过矩阵与冻结测试集独立复算 13 项主要配对簇 Bootstrap 95% CI |
| **1d. 矢量图表确定性重绘** | `python scripts/generate_v2_figures.py` | **无**（纯 CPU） | 直接读取 `reports/results_v2_public.json` 确定性重绘全部 6 张 SVG |
| **2. 含本地 Qwen2.5 分词器缓存** | `pytest -v -m "not requires_runs"` | 本地缓存的 `Qwen2.5-1.5B/3B` 分词器 | 额外验证聊天模板掩码、Qwen BPE 动作词边界（`call/clarify/unavailable`）与逐样本监督 token 对齐 |
| **3. 本地完整产物（含 `runs/` 原始预测）** | `python scripts/recompute_all.py --verify`<br>`python scripts/build_v2_public_artifacts.py --verify-from-runs --verify-report --verify-bootstraps`<br>`pytest -v` | 本地完整 `runs/` + 本地 Qwen 分词器 | 从原始模型生成文本 JSONL 完整复算全部 **11 个实验阶段**与 **56 个冻结文件**，并端到端核验原始预测 → 公开快照 → 报告自动表（本地完整环境全部测试 `0 skipped` 通过） |

> **验证边界说明**：公开快照 [reports/results_v2_public.json](reports/results_v2_public.json) 支持外部用户在无 `runs/` 条件下独立验证**报告表格一致性、SVG 重绘与主要配对簇 Bootstrap 置信区间**；从原始模型自由生成文本出发的 6 层严格解析与 11 阶段全量复算需要本地 `runs/` 原始预测 JSONL。

---

## 仓库目录结构

```text
ToolFit/
├── .github/workflows/ci.yml     # 公开仓库纯 CPU 自动化 CI
├── configs/                     # 冻结模型、训练与提示模板配置（1.5B / 3B）
├── data/                        # 不可变冻结数据集与 SHA256 清单（v1 / v2 / v3）
├── docs/                        # 路线图（ROADMAP.md / ROADMAP_V3.md）、M2 验收方案、人工签审记录与审查修复记录
├── reports/                     # v1/v2/v2.1 研究与诊断报告、公开快照 JSON 与 6 张 SVG 图
├── scripts/                     # 训练、评测、复算、公开快照构建与绘图脚本
├── src/toolfit/                 # 核心库（schema/scorer/train/stats/position_study/mech_interp 等）
├── tests/                       # 三层自动化回归与一致性测试（conftest.py + 20 个测试文件）
├── CHANGELOG.md                 # 版本变更记录
├── CITATION.cff                 # 标准学术引用元数据
├── CONTRIBUTING.md              # 贡献与复现规范
└── LICENSE                      # MIT 开源许可证
```

---

## 参与贡献、引用与开源许可

- **贡献指南**：见 [CONTRIBUTING.md](CONTRIBUTING.md)；版本变更记录见 [CHANGELOG.md](CHANGELOG.md)。
- **开源许可**：本项目采用 [MIT License](LICENSE) 开源。
- **引用方式**：请点击 GitHub 右侧 `Cite this repository` 或参考 [CITATION.cff](CITATION.cff)：

```bibtex
@software{toolfit2026,
  title   = {ToolFit: Data Efficiency, Positional Shortcuts, and Decision Robustness in SFT for Chinese Tool Calling},
  author  = {fengqing2333},
  year    = {2026},
  version = {2.1.0},
  url     = {https://github.com/fengqing2333/ToolFit},
  license = {MIT}
}
```
