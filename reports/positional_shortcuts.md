# 工具调用中的位置捷径与数据效率

**简体中文** · [English](positional_shortcuts.en.md) · [ToolFit](../README.md)

把两种表现良好的监督数据各取一半，Qwen2.5-1.5B-Instruct 的整组通过率从 **87.80%（S1）和 84.80%（S2）降到 60.00%**。保留混合后的全部请求和答案，只调整训练样本里的工具顺序，再从相同基座微调，结果回到 **89.00%**。

这些结果来自 360 条训练样本、150 个优化步的 BF16 LoRA 微调，以上均为五种子均值。每组包含可直接调用、缺参需追问、缺工具三条请求。三条都通过结构化判分和模拟执行才算成功。下文 pp 表示百分点，区间为配对簇 Bootstrap 95% 置信区间。

## 从一次选对工具的错误调用开始

1. **把窗口号当作任务号**（`test_id_blk_000_ga_missing_arg`，`build_task`）
   - *请求*: `刚切换第 7 个窗口，这个编译作业究竟卡住了还是已经走完流程？`
   - *`S-Mix-Original` (`seed17`)*: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "7"}}`
   - PosOnly 与 Balanced（种子 17）均改为 `{"action": "clarify", "field": "task_id"}`。种子 17 共修复 36 条缺参题，无退化。
2. **从参数描述截取文本**（`test_id_blk_000_gb_missing_arg`，`build_task`）
   - 请求为 `核对一下编译作业记录的发起人姓名。`，没有数字。
   - Original（种子 17）输出 `{"action": "call", "tool": "get_build_owner", "arguments": {"task_id": "本体"}}`。“本体”出现在参数描述“构建任务编号本体（不含类别前缀）。”中。
   - PosOnly 与 Balanced 均改为 `{"action": "clarify", "field": "task_id"}`。

用户给的是窗口号，工具需要的是任务号。逐题排查后发现，缺参失败集中在目标工具排第一的请求上。

在主测 100 条缺参题中，种子 17 各槽通过数为 1/26、25/26、14/24、21/24，43 个失败组中有 35 个仅缺参失败。种子 42 对应为 2/26、26/26、17/24、22/24，37 个失败组中有 30 个仅缺参失败。

## 两条生成规则如何制造位置捷径

完整配方均由 120 个预算单元生成 360 条样本。每个单元有 X、Y、Z 三条母请求。

- **S1（优先覆盖）** 分别用 X、Y、Z 生成可调用、缺参和缺工具样本，工具表依次为 `tbl_x`、`tbl_y`、`tbl_bad_z`。共覆盖 360 条母请求。
- **S2（最小对照）** 三种条件都从 X 派生。前两种共用 `tbl_x`，缺工具用 `tbl_bad_x`。共覆盖 120 条母请求。

Original 按单元奇偶交替选取 S1 和 S2。单看任一来源，缺参目标工具在四个位置各出现 30 次。混合时却发生了下面的变化。

1. [数据生成器](../src/toolfit/data_gen.py) 以 `slot_x = unit_idx % 4` 和 `slot_y = (unit_idx + 1) % 4` 安排目标工具，代码从 0 开始计数。
2. [混合函数](../src/toolfit/ablation.py) 的原始方案在偶数单元选 S1 的 Y，在奇数单元选 S2 的 X，两种选择都落在从 1 开始计数的第 2 或第 4 位。
3. 120 条缺参样本由此形成 `[0,60,0,60]`，可调用样本仍为 `[30,30,30,30]`。只查后者会漏掉问题。

## 固定权重，只移动目标工具

固定权重、请求、工具集合、描述和答案，保持干扰工具相对次序，将目标工具依次移到四个位置。给定标准 JSON 前缀 `{"action": "`，用教师强制计算动作序列（含闭合引号）的对数概率差，即决策裕度（Decision Margin）。

$$\text{Decision Margin}(x) = \log P(y_{\mathrm{clarify}}\mid x,\mathrm{prefix}) - \log P(y_{\mathrm{call}}\mid x,\mathrm{prefix})$$

种子 17、42 的 Original 从第 2 位移到第 1 位时，缺参通过率由 94.0% 降至 4.5%，裕度由 +4.78 降至 −3.86。跨位置严格翻转率为 91.0%，奇数位减偶数位为 −52.8 pp。S1、S2、PosOnly 和 Balanced 四个位置的通过率均在 94%–99.5%。

## 只修复位置，能恢复多少性能？

- **S-Mix-PosOnly** 保留 Original 的每条请求、来源、工具集合、答案和样本顺序，仅在域和来源内部重排工具。每个来源的分布为 `[15,15,15,15]`，合计 `[30,30,30,30]`，保留 60/60 对 S2 共表关系。
- **S-Mix-Balanced** 固定随机种子，按 `(domain, slot_x)` 分层，各抽取一半 S1、S2，无需修改工具表。

五种子主测中，PosOnly 达到 **89.00 ± 4.00%**，较 Original 提高 29.00 pp [19.20, 39.80]（`P>0 = 1.0000`）。Balanced 达到 **91.40 ± 3.65%**，较 Original 提高 31.40 pp [21.20, 41.81]，较 S1、S2 分别高 3.60 pp [0.60, 6.60]、6.60 pp [3.40, 9.80]。

两种子压力测试中，Balanced 匿名化通过率 88.5%，顺序翻转率 7.5%。缺参顺序翻转率从 Original 的 61.5% 降至 2.0%，困难干扰项通过率从 42.5% 升至 71.5%。

PosOnly 是判断位置影响的关键对照。Balanced 还改变了选源方式，因此它相对 Original 的全部增益不能只归因于位置。

![图 6 多种子结果和自然语言泛化](figures/fig6_multiseed_and_natgen_v2.svg)

<!-- AUTO_TABLE:p6_multiseed_and_natgen:START -->
| Model / Recipe | Seeds | `test_main` Group (Mean ± SD) | `confirm_v2` | Blind `natgen_v2` All 72 (Mean ± SD) | `natgen_v2` Unseen (36) | `natgen_v2` Seen-Para (36) |
|---|---:|---:|---:|---:|---:|---:|
| `1.5B` `S1` | 5 | `87.80 ± 3.70%` | 90.0% | `72.50 ± 1.81%` | 63.89% | 81.11% |
| `1.5B` `S2` | 5 | `84.80 ± 3.35%` | 95.0% | `67.22 ± 3.62%` | 61.11% | 73.33% |
| `1.5B` `S-Mix-Original` | 5 | `60.00 ± 3.87%` | 59.0% | `37.22 ± 6.16%` | 27.78% | 46.67% |
| `1.5B` `S-Mix-PosOnly` | 5 | `89.00 ± 4.00%` | 84.0% | `72.22 ± 2.20%` | 64.44% | 80.00% |
| `1.5B` `S-Mix-Balanced` | 5 | `91.40 ± 3.65%` | 96.0% | `70.00 ± 3.49%` | 58.33% | 81.67% |
| `3B` `S-Mix-Original` | 2 | `95.00 ± 0.00%` | 97.5% | `78.47 ± 6.87%` | 73.61% | 83.33% |
| `3B` `S-Mix-PosOnly` | 2 | `92.50 ± 2.12%` | 97.5% | `78.47 ± 10.80%` | 73.61% | 83.33% |
| `3B` `S-Mix-Balanced` | 2 | `96.50 ± 2.12%` | 100.0% | `79.86 ± 6.87%` | 77.78% | 81.94% |
<!-- AUTO_TABLE:p6_multiseed_and_natgen:END -->

## 偏差加重时，裕度比通过率更早变化

在 360 条训练样本中逐级移动 0、30、60、90、120、150 条，后一级包含前一级。偏差每增加 20%，移动 12 条缺参样本，同时调整关联的 S2 样本及补偿用的 S1 可调用样本。反向组移动 150 条，缺参分布为 `[60,0,60,0]`。可调用边际分布保持均衡，60/60 对 S2 共表关系保持不变，但可调用位置与来源的 Cramér’s V 从 0 线性增至 1。

![图 1 位置偏差强度曲线](figures/fig1_bias_strength_curve.svg)

<!-- AUTO_TABLE:p1_bias_ladder:START -->
| Bias Level | Moved Samples (of 360) | `missing_arg` Train Slots | `test_main` Group | `pos_1` MA | `pos_2` MA | `pos_3` MA | `pos_4` MA | `13 - 24` Gap | Margin `pos_1` | Margin `pos_2` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bias_0` | 0 | `[30, 30, 30, 30]` | **92.5%** | 97.5% | 99.5% | 98.5% | 97.5% | -0.5 pp | `+5.90` | `+5.81` |
| `bias_20` | 30 | `[24, 36, 24, 36]` | **90.0%** | 97.0% | 99.5% | 98.5% | 97.5% | -0.8 pp | `+5.36` | `+5.77` |
| `bias_40` | 60 | `[18, 42, 18, 42]` | **87.0%** | 97.5% | 99.0% | 99.0% | 98.5% | -0.5 pp | `+4.80` | `+5.30` |
| `bias_60` | 90 | `[12, 48, 12, 48]` | **92.0%** | 96.5% | 99.0% | 99.0% | 98.0% | -0.8 pp | `+4.02` | `+5.86` |
| `bias_80` | 120 | `[6, 54, 6, 54]` | **81.5%** | 81.0% | 96.0% | 89.0% | 94.0% | -10.0 pp | `+2.19` | `+5.35` |
| `bias_100` | 150 | `[0, 60, 0, 60]` | **63.0%** | 5.0% | 96.0% | 81.0% | 93.0% | -51.5 pp | `-2.94` | `+4.89` |
| `reverse_bias` | 150 | `[60, 0, 60, 0]` | **86.5%** | 99.5% | 87.5% | 98.0% | 91.5% | +9.2 pp | `+7.14` | `+3.80` |
<!-- AUTO_TABLE:p1_bias_ladder:END -->

1. **裕度先下降**。到 Bias-60 为止，首位通过率仍至少为 96.5%，但六档裕度依次为 +5.90、+5.36、+4.80、+4.02、+2.19、−2.94。最后两档的通过率降至 81.0%、5.0%。
2. **直接制造偏差也能复现**。去掉奇偶选源后，Bias-100 整组通过率为 63.0%，首位为 5.0%，接近 Original 的 60.0% 和 4.5%。
3. **方向反转，幅度不对称**。反向组奇数位减偶数位为 +9.2 pp，第 2 位仍有 87.5%。Bias-100 的差为 −51.5 pp，第 1、3 位分别为 5.0% 和 81.0%。首位是否具有特殊的注意力作用仍待验证。

## 提高动作损失权重能否替代数据修复？

第一阶段仅用 Balanced 开发集从七个候选中选出 `first_divergent_w2` 和 `full_action_w8`。下表分别比较匹配的两个种子（17、42）和三个种子（另加 73）。

![图 2 数据修复与动作损失加权](figures/fig2_data_repair_vs_weighted_loss.svg)

对 Original 使用 `full_action_w8`，两种子提升 13.0 pp，三种子提升 8.00 pp [2.33, 14.00]，可调用通过率从 94.5% 降到 91.5%。两种子加权后达到 73.0%，仍比不加权的 PosOnly（90.0%）、Balanced（92.5%）低 17.0–19.5 pp。三种子下 Balanced 为 92.67%，Original 加权后为 68.33%，按未舍入数据相差 24.33 pp。修复后继续加权，PosOnly 两种子下降 4.5–5.0 pp，Balanced 两种子增加 0.5 pp，三种子变化 −1.00 pp [−3.67, +1.67]。

<details><summary>四种权重、梯度累积公式与匹配种子结果</summary>

在 [训练实现](../src/toolfit/train.py) 中，对序列 $y=(y_1,\dots,y_T)$ 做因果移位后，令 $\mathcal V_i=\{t:\text{label}_{i,t}\ne -100\}$ 为参与监督的助手 token 位置，$\mathcal A_i\subseteq\mathcal V_i$ 为动作位置，$t_i^{(1)}=\min\mathcal A_i$。Qwen2.5 分词结果为 `call=[6659]`、`clarify=[12821,1437]`、`unavailable=[359,10334]`。

初始权重均为 1。四种方案分别按下列方式设置 $w_{i,t}$。

- `uniform` 保持全部权重为 1。
- `full_action` 将所有动作位置设为 $\alpha$。
- `first_divergent` 仅将首个动作位置设为 $\alpha$。
- `length_norm_action` 将每个动作位置设为 $\alpha/|\mathcal A_i|$，使单 token 和双 token 动作的权重总和相等。

把一个优化步 $\mathcal B$ 拆为 $G$ 个微批次。`compute_step_weight_denom` 在整个优化步上计算 $W_{\mathcal B}=\sum_{i\in\mathcal B}\sum_{t\in\mathcal V_i}w_{i,t}$，使梯度累积与完整批次在数学上等价。

$$\mathcal{L}_{\text{weighted}}(\mathcal{B}) = \frac{1}{W_{\mathcal{B}}} \sum_{g=1}^{G} \sum_{i \in \mathcal{B}_g} \sum_{t \in \mathcal{V}_i} w_{i,t} \cdot \ell_{i,t}, \qquad \ell_{i,t} = -\log p_\theta(y_{i,t+1} \mid y_{i,\le t})$$

监督 token 仍为 30,875 个。`full_action` 权重为 8 时，动作 token 的有效权重占比由约 8.5% 升至 42.5%。

<!-- AUTO_TABLE:p2_p6_weighted_loss:START -->
| Dataset | Loss Method | Cohort | `test_main` Group | `callable` | `missing_arg` | `pos_1` MA | `13 - 24` Gap | Delta vs Uniform (`95% CI`) |
|---|---|---|---:|---:|---:|---:|---:|---|
| `smix_orig` | `uniform_w1` | 2-seed `[17,42]` | **60.0%** | 94.5% | 64.0% | 4.5% | -52.8 pp | baseline |
| `smix_posonly` | `uniform_w1` | 2-seed `[17,42]` | **90.0%** | 97.5% | 94.0% | 92.5% | -1.2 pp | baseline |
| `smix_balanced` | `uniform_w1` | 2-seed `[17,42]` | **92.5%** | 95.0% | 98.5% | 97.5% | -0.5 pp | baseline |
| `smix_orig` | `first_divergent_w2` | 2-seed `[17,42]` | **63.5%** | 93.5% | 68.5% | 9.0% | -49.8 pp | +3.5 pp `[+0.0, +7.0]` |
| `smix_posonly` | `first_divergent_w2` | 2-seed `[17,42]` | **85.5%** | 96.0% | 91.5% | 91.5% | +2.0 pp | -4.5 pp `[-8.0, -1.0]` |
| `smix_balanced` | `first_divergent_w2` | 2-seed `[17,42]` | **93.0%** | 96.0% | 97.5% | 98.5% | +1.0 pp | +0.5 pp `[-2.5, +3.5]` |
| `smix_orig` | `full_action_w8` | 2-seed `[17,42]` | **73.0%** | 91.5% | 79.0% | 35.5% | -34.5 pp | +13.0 pp `[+6.5, +20.0]` |
| `smix_posonly` | `full_action_w8` | 2-seed `[17,42]` | **85.0%** | 96.0% | 91.0% | 91.5% | -1.8 pp | -5.0 pp `[-9.0, -1.0]` |
| `smix_balanced` | `full_action_w8` | 2-seed `[17,42]` | **91.5%** | 94.5% | 98.0% | 97.5% | -0.2 pp | -1.0 pp `[-4.5, +3.0]` |
| `smix_orig` | `full_action_w8` | 3-seed `[17,42,73]` | **68.33%** | — | 73.3% | — | — | +8.00 pp `[+2.33, +14.00]` (vs `60.33%`) |
| `smix_balanced` | `first_divergent_w2` | 3-seed `[17,42,73]` | **91.67%** | — | 97.3% | — | — | -1.00 pp `[-3.67, +1.67]` (vs `92.67%`) |
<!-- AUTO_TABLE:p2_p6_weighted_loss:END -->

</details>

## 区分训练步数、请求覆盖和模型规模

固定训练五轮时，样本量从 120 增至 240、360 条，优化步数也随之增加。额外固定 150 步，把监督量和训练时间分别控制在约 30,900 个 token 和 500 秒。120 条时，每条重复次数从 5 次升至 15 次。

![图 3 固定五轮与固定 150 步](figures/fig3_fixed_step_vs_fixed_epoch_scaling.svg)

<!-- AUTO_TABLE:p3_scaling_deconfounded:START -->
| Regime & Scale | Steps / Epochs | `S1` Main | `S2` Main | `S-Mix-Bal` Main | Pooled Mean | Key Matched 2-Seed Contrast (`95% CI`) |
|---|---|---:|---:|---:|---:|---|
| Fixed 5ep `N=120` | 50 st / 5.0 ep | 17.5% | 17.0% | 23.0% | **19.17%** | Under-trained baseline |
| Fixed 5ep `N=240` | 100 st / 5.0 ep | 58.0% | 62.5% | 64.0% | **61.50%** | Partial optimization |
| Fixed 150st `N=120` | 150 st / 15.0 ep | 58.5% | 83.5% | 76.0% | **72.67%** | `S2 - S1` = **+25.0 pp** `[+18.5, +32.0]` |
| Fixed 150st `N=240` | 150 st / 7.5 ep | 83.5% | 86.0% | 88.5% | **86.00%** | `N240 - N120` = **+13.3 pp** `[+9.2, +17.7]` |
| Fixed 150st `N=360` | 150 st / 5.0 ep | 89.0% | 85.5% | 92.5% | **89.00%** | `N360 - N120` = **+16.3 pp** `[+12.3, +20.8]` |
<!-- AUTO_TABLE:p3_scaling_deconfounded:END -->

120 条数据从 50 步延长到 150 步，提升 53.5 pp [48.3, 58.5]。固定 150 步，再把数据从 120 条增加到 360 条，提升 16.3 pp [12.3, 20.8]。在 120 条、150 步的条件下，S2 达到 83.5%，S1 为 58.5%，差值 +25.0 pp [18.5, 32.0]。这项优势有明确的数据量和步数条件。

3B-Instruct 使用 BF16 LoRA，`micro_bs=1`、`grad_accum=12`，峰值显存 7,043 MiB，每次约 845 秒。显存、训练时间和推理延迟分别是 1.5B 的 1.55、1.57、2.09 倍。

![图 4 两种模型规模对照](figures/fig4_scale_1.5b_vs_3b.svg)

<!-- AUTO_TABLE:p4_scale_15b_vs_3b:START -->
| Recipe (2-seed `[17,42]`) | `1.5B` Main | `3B` Main (`s17 / s42`, SD) | `1.5B` `pos_1` MA | `3B` `pos_1` MA | `1.5B` Margin `pos_1` | `3B` Margin `pos_1` | `3B - 1.5B` Main (`95% CI`) |
|---|---:|---|---:|---:|---:|---:|---|
| `smix_orig` | 60.0% | **95.00%** (`95%/95%`, SD `0.00pp`) | 4.5% | 97.0% | `-3.86` | `+8.32` | **+35.0 pp** `[+24.5, +46.0]` |
| `smix_posonly` | 90.0% | **92.50%** (`94%/91%`, SD `2.12pp`) | 92.5% | 97.0% | `+5.25` | `+6.91` | **+2.5 pp** `[-3.0, +8.5]` |
| `smix_balanced` | 92.5% | **96.50%** (`98%/95%`, SD `2.12pp`) | 97.5% | 99.5% | `+5.90` | `+10.44` | **+4.0 pp** `[-1.0, +9.5]` |
<!-- AUTO_TABLE:p4_scale_15b_vs_3b:END -->

3B Original 主测达到 95.00 ± 0.00%，高于相同种子的 1.5B 共 35.0 pp。但首位裕度仍从 3B Balanced 的 +10.44 降至 +8.32，减少 2.12 logits。较大的裕度可能缓冲偏差对离散动作的影响。3B Balanced 主测达到 96.50 ± 2.12%，较两种子 1.5B 高 4.0 pp [−1.0, +9.5]。

## 换一批自然语言请求后，哪些错误仍然存在？

在 72 组自然语言请求上，1.5B 五种子 PosOnly 为 72.22 ± 2.20%，较 Original 高 35.00 pp [24.44, 46.11]。Balanced 为 70.00 ± 3.49%（各通过 49、49、52、54、48 组），提高 32.78 pp [21.39, 44.44]。S2 减 S1 为 −5.28 pp [−11.39, +0.56]。只取匹配的种子 17、42，3B Balanced 为 79.86 ± 6.87%，较 1.5B Balanced 的 68.06% 高 11.81 pp [4.17, 19.44]。

[完整审核包](../docs/natgen_v2_full_review_packet.md) 列出了全部工具定义、请求和答案。工具数按 `(3,4,5)[block_idx % 3]` 循环，与特定的域和属性组合绑定。按工具数分组的差异无法单独归因于干扰工具数量。

**未见域运单编号被截短**（`ngv2_blk_010_a_callable`，`parcel_dispatch`）
   - *请求*: `三天没挪窝了，现在卡在哪个分拨中转站点来着？单子是临港-YD80。`
   - *标准答案*: `{"action": "call", "tool": "get_parcel_current_hub", "arguments": {"waybill_id": "临港-YD80"}}`
   - 3B Balanced（种子 17）输出 `{"action": "call", "tool": "get_parcel_current_hub", "arguments": {"waybill_id": "YD80"}}`，参数值错误。两种子中英混合编号共通过 40/68（58.82%），分别为 23/34 和 17/34。相邻 ASCII 编号通过率为 96.1%。模型可能把去除中文名词前缀的规则误用于连字符编号。

`test_natgen_v2` 自然语言集在首次评测时留作盲测。后续已逐题分析，并完成[人工审核](../data/v2/p6/human_review_log.json)。其中工具数量与领域和属性绑定，不能据此分离工具数量的效应。[泛化评测](generalization_evaluation.md)重新安排了这几个因素。

## 对照实验与解释边界

<details><summary>任务定义与等预算核对</summary>

模型可能输出合法 JSON，选对工具，却把用户提到的窗口号当成任务编号。为区分这些错误，每组包含三个条件。

- **`callable`**：工具和参数齐全，期望 `{"action": "call", "tool": "<name>", "arguments": {"<param>": "<value>"}}`。
- **`missing_arg`**：工具存在、缺少实体，期望 `{"action": "clarify", "field": "<param>"}`。
- **`missing_tool`**：实体已给出、缺少工具，期望 `{"action": "unavailable"}`。

只有三条都通过格式、动作、工具名、参数名、参数值和模拟执行结果六层检查，整组才算通过。输出不能含 Markdown 围栏或多余字段。

**逐 token 核对**。`verify_paired_target_tokens` 检查因果移位后的 `target_token_ids`。同一轮换内，S1、S2、三种混合配方、Bias-20 至 Bias-100、Reverse-Bias 和另两组抽样种子的配对监督序列完全相同。rot0 每轮 6,175 个监督 token，五轮 30,875 个。实体长度差异使 rot1、rot2 分别为 31,010 和 30,905 个。

</details>

<details><summary>提示词基线为何失败：编造参数与过度拒绝</summary>

1.5B Normal 和 Strong 在 `test_main` 上的整组通过率均为 0%。重新对两种规模的原始预测逐层评分，加入按来源平衡且与测试隔离的 3-shot 和 6-shot 后，各提示基线的格式合法率已达 94.00%–100.00%。下表的 fmt、call、ma、mt 和 fab 分别对应格式合法率、可调用通过率、缺参通过率、缺工具通过率和缺参编造调用率。

<!-- AUTO_TABLE:base_prompt_sft_comparison:START -->
| Model & Configuration | Cohort | Format Valid | `callable` | `missing_arg` | `missing_tool` | Fab-Arg Rate | `test_main` Group | `confirm_v2` | `natgen_v2` Group |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.5B` Base Normal | deterministic | 95.33% | 76.0% | 4.0% | 19.0% | 78.0% | **0.00%** | 5.0% | 0.00% (0/72) |
| `1.5B` Base Strong | deterministic | 97.33% | 59.0% | 1.0% | 83.0% | 68.0% | **0.00%** | 0.0% | 0.00% (0/72) |
| `1.5B` Base 3-Shot | deterministic | 100.00% | 69.0% | 16.0% | 17.0% | 82.0% | **1.00%** | 0.0% | — |
| `1.5B` Base 6-Shot | deterministic | 100.00% | 72.0% | 23.0% | 2.0% | 75.0% | **1.00%** | 0.0% | 0.00% (0/72) |
| `3B` Base Normal | deterministic | 94.00% | 71.0% | 3.0% | 85.0% | 55.0% | **2.00%** | 10.0% | 1.39% (1/72) |
| `3B` Base Strong | deterministic | 96.67% | 38.0% | 22.0% | 98.0% | 3.0% | **9.00%** | 10.0% | 11.11% (8/72) |
| `3B` Base 3-Shot | deterministic | 97.00% | 65.0% | 30.0% | 60.0% | 51.0% | **7.00%** | 10.0% | — |
| `3B` Base 6-Shot | deterministic | 95.33% | 58.0% | 23.0% | 65.0% | 33.0% | **8.00%** | 0.0% | 1.39% (1/72) |
| `1.5B` LoRA `S-Mix-Balanced` | 2-seed `[17,42]` | 100.00% | 95.0% | 98.5% | 98.0% | 1.0% | **92.50%** | 100.0% | 68.06% |
| `1.5B` LoRA `S-Mix-Balanced` | 5-seed | 100.00% | 95.2% | 97.8% | 97.6% | 1.8% | **91.40%** | 96.0% | 70.00% |
| `3B` LoRA `S-Mix-Balanced` | 2-seed `[17,42]` | 100.00% | 97.0% | 100.0% | 99.0% | 0.0% | **96.50%** | 100.0% | **79.86%** |
<!-- AUTO_TABLE:base_prompt_sft_comparison:END -->

### 模型在缺参时做了什么

分别检查 100 条缺参和 100 条可调用请求的原始动作分布。

<!-- AUTO_TABLE:base_error_action_breakdown:START -->
| Base Model & Prompt | `missing_arg`: `call` (Fab) | `missing_arg`: `clarify` (Gold) | `missing_arg`: `unavailable` (Over-Refusal) | `missing_arg`: Invalid | `callable`: `call` | `callable`: `clarify` | `callable`: `unavailable` (Over-Refusal) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1.5B` Base Normal | 78/100 | 6/100 | **2/100** | 14/100 | 89/100 | 9/100 | **2/100** |
| `1.5B` Base Strong | 68/100 | 1/100 | **23/100** | 8/100 | 71/100 | 1/100 | **28/100** |
| `1.5B` Base 3-Shot | 82/100 | 16/100 | **2/100** | 0/100 | 85/100 | 13/100 | **2/100** |
| `1.5B` Base 6-Shot | 75/100 | 23/100 | **2/100** | 0/100 | 76/100 | 24/100 | **0/100** |
| `3B` Base Normal | 55/100 | 4/100 | **23/100** | 18/100 | 83/100 | 3/100 | **14/100** |
| `3B` Base Strong | 3/100 | 22/100 | **65/100** | 10/100 | 40/100 | 16/100 | **44/100** |
| `3B` Base 3-Shot | 51/100 | 30/100 | **10/100** | 9/100 | 70/100 | 17/100 | **13/100** |
| `3B` Base 6-Shot | 33/100 | 23/100 | **30/100** | 14/100 | 62/100 | 14/100 | **24/100** |
<!-- AUTO_TABLE:base_error_action_breakdown:END -->

- **编造调用**。1.5B 的四种提示和 3B Normal、3-shot 的编造率在 51%–82% 之间。1.5B Strong 在 100 条缺参请求中编造了 68 次，另有 23 次输出 `unavailable`。
- **过度拒绝**。3B Strong 仅编造 3 次，缺工具通过率达 98.0%，自然语言测试通过 8/72（6-shot 为 1/72）。代价是 65 条缺参和 44 条可调用请求被判为工具不可用，可调用通过率从 71.0% 降到 38.0%。用 360 条样本微调的 1.5B Balanced（种子 17、42）整组通过率为 92.50%，较 3B Strong 的 9.00% 高 83.5 pp [76.5, 90.0]，较 3B 6-shot 的 8.00% 高 84.5 pp [78.5, 90.0]。

</details>

<details><summary>轮换母请求后，S1 和 S2 的排名还稳定吗？</summary>

在[最初两种子实验](supervision_design.md)中，S1 的跨域通过率更高。交换母请求 X、Y、Z 的角色后，这个排名出现反转。

<!-- AUTO_TABLE:p0_rotation_3x2:START -->
| Rotation | `S1` Main (`s17 / s42`) | `S2` Main (`s17 / s42`) | `S1` OOD (`s17 / s42`) | `S2` OOD (`s17 / s42`) | `S2 - S1` Main Mean | `S2 - S1` OOD Mean |
|---|---|---|---|---|---:|---:|
| `rot0` (V1 original) | 87.0% / 91.0% | 82.0% / 89.0% | 85.0% / 87.5% | 70.0% / 80.0% | -3.50 pp | -11.25 pp |
| `rot1` (Y, Z, X) | 81.0% / 86.0% | 83.0% / 91.0% | 75.0% / 82.5% | 82.5% / 90.0% | +3.50 pp | +7.50 pp |
| `rot2` (Z, X, Y) | 89.0% / 85.0% | 84.0% / 89.0% | 87.5% / 82.5% | 82.5% / 90.0% | -0.50 pp | +1.25 pp |
| **Pooled 3×2 Mean** | **86.50%** | **86.33%** | **83.33%** | **82.50%** | **-0.17 pp** `[-3.00, +2.67]` | **-0.83 pp** `[-5.83, +3.75]` |
<!-- AUTO_TABLE:p0_rotation_3x2:END -->

| 合并三次轮换和两个种子 | S1 | S2 | S2 − S1（pp） |
| --- | ---: | ---: | ---: |
| 主测 | 86.50% | 86.33% | −0.17 [−3.00, +2.67] |
| 域内 | 88.61% | 88.89% | +0.28 [−3.06, +3.61] |
| 跨域 | 83.33% | 82.50% | −0.83 [−5.83, +3.75] |

把 rot0 扩展至种子 17、42、73、101、2026。S1 为 87.80 ± 3.70%，S2 为 84.80 ± 3.35%，差值 −3.00 pp [−7.20, +1.60]，区间仍跨零。

在 360 条、150 步下，配方差值随轮换变化的标准差在主测为 3.51 pp，跨域为 9.55 pp。轮换内种子标准差的均方根为 4.06 pp。三次轮换重复利用同一批 360 条母请求，跨域 40 组按祖先合并后仅有 7 个簇。没有足够证据支持两种配方各有固定优势。

</details>

<details><summary>训练种子、抽样与测试集波动</summary>

以下统计分别衡量不同来源的经验波动。它们不能直接相加得到总方差。

1. 1.5B 各配方五个训练种子的主测样本标准差为 3.35–4.00 pp。
2. Balanced 的三组分层抽样种子 `ds2026220/221/222` 各配两个训练种子。主测标准差为 4.91 pp（84.0%–92.5%），自然语言测试为 2.44 pp（65.3%–70.1%）。
3. X/Y/Z 角色轮换下，S2 减 S1 的标准差在主测为 3.51 pp，跨域为 9.55 pp。
4. 按主测 50 个、自然语言测试 36 个互换块重采样，Bootstrap 标准误为 1.56–5.82 pp。多个种子共享测试题，测试样本量保持不变。

</details>

<details><summary>逐层读出与完整残差替换（Activation Patching）</summary>

选取两种子均在第 1、2 位间翻转的 50 对缺参题，检查 28 层读出，末层 RMSNorm 对齐误差小于 0.01 logits。在提示最后一个 token 处，用第 2 位运行的完整 1,536 维残差替换第 1 位运行的残差。归一化裕度恢复率为

$$\text{RE}(\ell) = \frac{m_{\text{patched}}(\ell) - m_{\text{corr}}}{m_{\text{clean}} - m_{\text{corr}}}$$

102.0% 表示替换后裕度略超过参照值，不能解释为准确率。

![图 5 逐层读出与完整残差替换](figures/fig5_mechanistic_logit_lens_and_patching.svg)

- **读出分化**。Original 的两个位置在 L18 仍接近（+3.17、+3.39），L19–L24 拉开，L24 差达 −9.54 logits。Base、PosOnly、Balanced 分别为 −1.10、−1.13、−1.21。中间层投影未经校准，无法据此定位计算起点。
- **干预敏感性**。同题替换 L0–L8 的恢复率为 +0.41% 和 −0.08%，符号恢复率 2%。L9–L18 已达 91.83% 和 91.10%，符号恢复率 96%。单层峰值分别在 L22、L24，恢复率 100.14%，符号恢复率 100% 和 98%。
- **跨题对照**。换入其他缺参题第 2 位残差，中层恢复率为 94.36%、94.92%，后层峰值为 101.95%（L27）、102.17%（L26），符号恢复率 98%–100%。等范数随机向量峰值为 38.27%、33.11%。Balanced 种子 17 的参照裕度仅差 0.31（5.63 与 5.32），随机向量可达 202%，跨题替换在 L18 和后层块分别为 29.7% 和 −1.4%。小分母使该指标不稳定。
- **解释边界**。跨题替换也可能注入通用的澄清偏好。完整残差替换无法单独证实低秩位置方向、精确单层因果定位或首位注意力锚定。

</details>

同题位置干预和重训支持工具顺序会影响决策。完整残差替换同时改变了语义与动作偏好，无法单独定位位置表征。进一步的反例见[内部表征与因果干预](causal_interventions.md)。

## 数据与复现

[公开快照](results_v2_public.json) · [训练实现](../src/toolfit/train.py) · [完整审核包](../docs/natgen_v2_full_review_packet.md)

公开仓库可核验九张结果表与 13 组配对对比。

```bash
python scripts/build_v2_public_artifacts.py --verify-report --verify-bootstraps
```

本地有完整训练记录时运行 `python scripts/recompute_all.py --verify`.

<details><summary>111 次 LoRA 训练的计算开销（按原始目录列出）</summary>

<!-- AUTO_TABLE:compute_matrix:START -->
| Stage | LoRA Runs | Optimizer Steps | Train GPU Time (h) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|
| `v1_m3_verify` | 4 | 202 | 0.196 | 4,528.3 |
| `v1_m4_formal` | 4 | 600 | 0.572 | 4,530.6 |
| `v2_m2_1_pos` | 4 | 600 | 0.586 | 4,530.2 |
| `v2_m2_ablation` | 12 | 1,350 | 1.312 | 4,530.2 |
| `v2_p0` | 4 | 600 | 0.598 | 4,528.3 |
| `v2_p1` | 12 | 1,800 | 1.643 | 4,530.0 |
| `v2_p2` | 19 | 2,850 | 2.744 | 4,530.2 |
| `v2_p3` | 24 | 2,700 | 2.481 | 4,521.7 |
| `v2_p4` | 7 | 905 | 1.417 | 7,043.0 |
| `v2_p6` | 21 | 3,150 | 3.329 | 4,530.5 |
| **Total (`11` verified stages, `56` frozen files)** | **111** (`1.5B=104, 3B=7`) | **14,757** | **14.878** | **7,043.0** |
<!-- AUTO_TABLE:compute_matrix:END -->

</details>
