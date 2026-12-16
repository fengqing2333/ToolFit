# ToolFit (`v2.0.0-p7.1` Pre-Release Candidate)

**面向中文工具调用的监督微调数据效率、位置捷径与决策鲁棒性研究**

ToolFit 研究小参数中文指令模型（`Qwen2.5-1.5B-Instruct` 与 `Qwen2.5-3B-Instruct`）在严格相同的监督预算（`360` 条训练样本 / `6,175` 个监督答案 token）下，如何学会在三种决策之间做出可靠判断：正常调用工具（`call`）、追问缺失参数（`clarify`）或拒绝无匹配工具的请求（`unavailable`）。

## 核心研究交付物

- **最终综合研究报告**：[reports/v2_report.md](reports/v2_report.md)（全部 9 张主结果表由机器可读快照自动渲染并受一致性单测保护，严格区分 A 类事实、B 类受控机制解释与 C 类机制假设）
- **隐私审计后的公开结构化结果快照**：[reports/results_v2_public.json](reports/results_v2_public.json)（无需本地 `runs/` 即可复算主要指标、重绘全部 6 张矢量图并校验报告表格）
- **真实数据矢量图表**：`reports/figures/fig1_bias_strength_curve.svg` – `fig6_multiseed_and_natgen_v2.svg`
- **完整 72 组 `test_natgen_v2` 人工审核材料**：[docs/natgen_v2_full_review_packet.md](docs/natgen_v2_full_review_packet.md)（覆盖全部 3/4/5 工具表定义、请求与标准答案，保留 `automated_audit_only_pending_human_review` 并披露工具数×属性混杂）
- **V1 历史基线报告**：[reports/v1_report.md](reports/v1_report.md)

## 核心发现摘要（全部数字与 `reports/results_v2_public.json` 严格一致）

1. **提示词失败存在“编造调用”与“过度拒绝”两类对立机制**：`1.5B/3B` 基座格式合法率达 `94.00%–100.00%`，但 `test_main` 整组严格通过率仅 `0.00%–9.00%`（`test_natgen_v2` 为 `0.00%–11.11%`）。`1.5B Normal`（编造率 `78.0%`）、`1.5B Strong`（编造率 `68.0%`）和 `3B Normal`（`55.0%`）主要因缺参编造失败；而 **`3B Strong` 将编造率压至 `3.0%`，却转向严重过度拒绝**（`65/100` 缺参题与 `44/100` 可调用题输出 `unavailable`，导致 `callable = 38.0%`、`missing_arg = 22.0%`、`missing_tool = 98.0%`、`natgen_v2 = 8/72 = 11.11%`）。360 条 BF16 LoRA SFT 将 `1.5B S-Mix-Balanced` 提升至 `92.50%`（2 种子 `[17,42]`；5 种子 `91.40 ± 3.65%`），`3B S-Mix-Balanced` 提升至 `96.50 ± 2.12%`（2 种子 `[17,42]`）。
2. **角色轮换修正了 V1 初始排序，极低数据量下 `S2` 显著占优**：跨 3 套 X/Y/Z 角色轮换 × 2 种子（`12` 次训练），`N=360` 时 `S2 - S1 = -0.17 pp [-3.00, +2.67]`（跨域 `-0.83 pp [-5.83, +3.75]`）；但在固定 150 步、`N=120` 极低数据量下，`S2` 以 `+25.0 pp [+18.5, +32.0]` 显著领先 `S1`（`83.5%` vs `58.5%`）。
3. **奇偶耦合导致的位置捷径与探索性内部探针**：`S-Mix-Original` 的 `[0,60,0,60]` 缺参槽位偏差导致 `pos_1` 坍塌至 `4.5%`；固定权重置换、`Bias-0..100` + `Reverse-Bias`（`moved_sample_count = 0..150` / `360` 样本）与 `PosOnly` 最小干预重训（5 种子 `+29.00 pp`）证实了位置偏差的因果作用。探索性 28 层 Logit Lens 在 `L19–L24` 出现读出分化（峰值 `-9.54` logits），完整残差流 Activation Patching 在中后期层呈现高敏感性（`L9–L18` 归一化 margin restoration 已达 `91–95%`，`L22/L24` 达 `100.1%`，跨样本 `pos_2` 补丁达 `102.0%`）；是否存在独立低秩位置方向或仅为通用 `clarify` 动作偏好注入，严格作为待验证机制假设（Class C）保留。
4. **数据修复优于损失加权，捷径坍塌具尺度依赖性**：`PosOnly` 与 `Balanced` 在 5 种子上带来 `+29.00 pp` / `+31.40 pp` 恢复，领先动作加权损失 `17–20 pp`；`3B` 在 `S-Mix-Original` 上抵抗离散坍塌（`95.00 ± 0.00%`），但 Decision Margin 仍暴露 `-2.12` logits 潜伏侵蚀。
5. **独立盲测 `test_natgen_v2`（72 组）**：1.5B 5 种子下 `PosOnly`（`72.22%`, `+35.00 pp`）与 `Balanced`（`70.00%`, `+32.78 pp`）显著修复 `Original`（`37.22%`）；`3B Balanced` 达 `79.86 ± 6.87%`（较匹配 2 种子 `1.5B Balanced 68.06%` 高 `+11.81 pp [+4.17, +19.44]`），主要剩余瓶颈为中英混合编号过度去前缀（`mixed_cn_en_id` 合计 `40/68 = 58.82%`）。

## 公开仓库复现说明（区分 `runs/` 缺失与本地完整产物）

由于模型权重、缓存与原始运行日志（`runs/`、`.cache/`、`.venv/`）不纳入 Git 版本控制，不同环境下可独立运行的命令如下：

| 运行场景 | 命令 | 是否需要 `runs/` 或 GPU | 作用说明 |
|---|---|---|---|
| **公开仓库独立验证（外部用户直接可跑）** | `python scripts/build_v2_public_artifacts.py --verify-report` | **不需要**（纯 CPU） | 校验 `reports/v2_report.md` 全部 9 张主表与 `reports/results_v2_public.json` 逐字节一致 |
| **公开仓库独立重绘图表** | `python scripts/generate_v2_figures.py` | **不需要**（纯 CPU） | 直接从 `reports/results_v2_public.json` 确定性重绘全部 6 张矢量 SVG 图表 |
| **公开仓库自动化测试** | `pytest -v` | **不需要**（纯 CPU） | 运行协议、数据泄漏/碰撞审计、加权损失梯度、报告一致性与隐私检查（依赖 `runs/` 的用例会自动 skip） |
| **本地完整原始预测复算** | `python scripts/recompute_all.py --verify` | **需要本地 `runs/`**（纯 CPU） | 从原始预测 JSONL 复算全部 11 个阶段与 56 个冻结数据文件 |
| **本地快照端到端核验** | `python scripts/build_v2_public_artifacts.py --verify-from-runs --verify-report` | **需要本地 `runs/`**（纯 CPU） | 从原始预测 JSONL 重建公开快照并逐项校验报告一致性 |

## 工程与隐私规范

- 所有历史冻结数据（`data/v1`、`data/v2/*`）与原始预测记录均完整保留，不追改历史数据；
- 虚拟环境、缓存、模型权重、原始运行目录与本地私有笔记（`.venv/`、`.cache/`、`runs/`、`*.local.md`）均通过 `.gitignore` 隔离，不纳入版本控制。
