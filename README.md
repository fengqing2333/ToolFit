# ToolFit (`v2.0.0`)

**面向中文工具调用的监督微调数据效率、位置捷径与决策鲁棒性研究**

ToolFit 研究小参数中文指令模型（`Qwen2.5-1.5B-Instruct` 与 `Qwen2.5-3B-Instruct`）在严格相同的监督预算（`360` 条训练样本 / `6,175` 个监督答案 token）下，如何学会在三种决策之间做出可靠判断：正常调用工具（`call`）、追问缺失参数（`clarify`）或拒绝无匹配工具的请求（`unavailable`）。

## 核心研究报告与图表

- **最终综合研究报告（v2.0.0）**：[reports/v2_report.md](reports/v2_report.md)（严格区分 A 类直接实验事实、B 类受控机制解释与 C 类未验证假设，含完整数学推导与可追溯案例）
- **V1 初始基线报告（历史保留）**：[reports/v1_report.md](reports/v1_report.md)
- **真实数据矢量图表（可完全复算重绘）**：`reports/figures/fig1_bias_strength_curve.svg` – `fig6_multiseed_and_natgen_v2.svg`
- **独立自然语言泛化测试集审核包**：[data/v2/p6/natgen_v2_review_packet.md](data/v2/p6/natgen_v2_review_packet.md)（`automated_audit_only_pending_human_review`）

## 核心发现摘要

1. **提示词瓶颈在于缺参克制而非 JSON 语法**：`1.5B` 与 `3B` 基座在普通/强提示/3-shot/6-shot 下格式合法率达 `95.3%–99.0%`，但严格整组通过率仅 `0.0%–9.0%`；360 条 BF16 LoRA SFT 将 `1.5B` 提升至 `91.40 ± 3.65%`（5 种子均值），`3B` 提升至 `96.50%`（2 种子均值）。
2. **角色轮换修正了 V1 初始排序，极低数据量下对比配方占优**：跨 3 套 X/Y/Z 角色轮换 × 2 种子（`12` 次训练），`N=360` 时 `S2 - S1 = -0.17pp [-3.00, +2.67]`（跨域 `-0.83pp`）；但在固定 150 步、`N=120` 极低数据量下，`S2` 以 `+25.0pp [+18.5, +32.0]` 显著领先 `S1`。
3. **奇偶耦合导致的位置捷径被精确定位至 `L19–L24`**：`S-Mix-Original` 的 `[0,60,0,60]` 缺参槽位偏差导致 `pos_1` 坍塌至 `4.5%`；固定权重置换、`Bias-0..100` + `Reverse-Bias` 曲线、28 层 Logit Lens 与残差流 Activation Patching（跨样本 `pos_2` 补丁恢复率 `102.0%`）共同证明了晚期层中存在样本无关的位置捷径方向。
4. **数据修复显著优于损失加权，捷径坍塌存在尺度依赖性**：`PosOnly` 与 `Balanced` 修复在 5 种子上带来 `+29.0pp` / `+31.4pp` 恢复，领先动作加权损失 `17–20pp`；`3B` 虽能抵抗 `S-Mix-Original` 的离散坍塌（`95.0%`），但 Teacher-Forced Decision Margin 仍暴露 `-2.12` logits 潜伏侵蚀。
5. **独立盲测 `test_natgen_v2`（72 组）验证泛化并暴露真实边界**：数据修复在未见自然中文与 2 个全新领域上带来 `+32.8pp ~ +35.0pp` 提升，`3B Balanced` 达 `79.9%`，主要剩余瓶颈为中英混合编号（如 `临港-YD80`）的过度去前缀错误。

## 一键复算与回归测试

```bash
# 1. 一键校验全部 11 个实验阶段与 56 个冻结数据文件（从原始预测 JSONL 独立复算）
python scripts/recompute_all.py --verify

# 2. 重新生成全部 6 张真实数据矢量图表
python scripts/generate_v2_figures.py

# 3. 运行全量自动化回归测试（协议、数据审计、加权损失梯度、统计复算、交付检查）
pytest -v
```

## 工程与复现规范

- 所有历史冻结数据（`data/v1`、`data/v2/*`）、失败实验记录与原始预测均完整保留，不覆盖历史证据；
- 虚拟环境、模型缓存、权重与原始运行目录保留在本地忽略路径（`.venv/`、`.cache/`、`runs/`、`*.local.md`），不纳入版本控制。
