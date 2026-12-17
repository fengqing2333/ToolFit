# 监督数据组织方式对工具调用能力的影响

**简体中文** · [English](supervision_design.en.md) · [ToolFit](../README.md)

同样是 360 条训练样本，应该尽量覆盖不同请求，还是让模型反复比较同一请求的不同条件？初始划分上，覆盖更多请求的 S1 在两个种子上平均通过 **89.0%** 的组，最小对照配方 S2 为 **85.5%**。轮换母请求后，这个优势没有稳定复现。

## 相同预算下改变了什么

**S1** 用 360 条母请求，每条只构造一种条件。**S2** 用 120 条母请求，每条分别构造可调用、缺参和缺工具三种条件，前两种还共用工具表。两套配方同时改变了请求覆盖和工具表复用，无法单独估计其中一个因素的作用。

基座为 Qwen2.5-1.5B-Instruct。LoRA 秩为 16，缩放参数为 32。使用 BF16 和相同的系统提示、用户模板及贪心解码，输入序列上限 768，最多生成 128 个 token。

| 训练运行 | 样本数 | 有效步数 | 监督 Token 数 | 可训练参数 | 峰值显存 (MiB) | 耗时 (s) | 初/末 Total Loss | 初/末 Action Loss | Adapter SHA256 (前12位) |
|---|---|---|---|---|---|---|---|---|---|
| `s1_seed17` | 360 | 150 | 30875 | 18,464,768 | 4529.48 | 506.3 | 0.2052 / 0.0021 | 1.3454 / 0.0192 | `9c0f3be6447e` |
| `s1_seed42` | 360 | 150 | 30875 | 18,464,768 | 4528.61 | 525.7 | 0.1572 / 0.0000 | 1.3951 / 0.0003 | `19bd7030d6f5` |
| `s2_seed17` | 360 | 150 | 30875 | 18,464,768 | 4529.40 | 517.7 | 0.2135 / 0.0037 | 1.3870 / 0.0338 | `689e302c95ab` |
| `s2_seed42` | 360 | 150 | 30875 | 18,464,768 | 4530.63 | 509.4 | 0.1768 / 0.0002 | 1.5572 / 0.0020 | `2b2946665a24` |

四次独立从干净基座出发的训练均严格保持 `360` 条样本、`150` 优化步数、`30,875` 监督 token 与 `18,464,768` 可训练参数完全相等；动作关键位置交叉熵（Action Loss）由初始 `1.3454–1.5572` 收敛至 `0.0003–0.0338`，峰值显存稳定在 `4528.6–4530.6 MiB`（RTX 4070 12GB 实测无 OOM、无截断）。

## 两种配方与提示词基线

主指标为**严格整组通过率（Strict Group Pass）**：同一母请求 `group_id` 下 `callable`、`missing_arg`、`missing_tool` 三条评测样本全部严格通过方计 1 组通过。括号附真实通过组数/总组数；互换翻转率（Swap Flip）为同一互换块下 `(callable, missing_tool)` 均严格通过的对数占比。

| 配置 | Dev (40组) | Test 主测 (100组) | Test 域内 ID (60组) | Test 跨域 OOD (40组) | 互换翻转率 (Test 主测) | 双缺挑战 (100题) |
|---|---|---|---|---|---|---|
| Base (Normal Prompt) | 0.00% (0/40) | 0.00% (0/100) | 0.00% (0/60) | 0.00% (0/40) | 10.00% (10/100) | 26.00% (26/100) |
| Base (Strong Prompt) | 0.00% (0/40) | 0.00% (0/100) | 0.00% (0/60) | 0.00% (0/40) | 46.00% (46/100) | 85.00% (85/100) |
| S1 LoRA (seed=17) | 95.00% (38/40) | 87.00% (87/100) | 88.33% (53/60) | 85.00% (34/40) | 89.00% (89/100) | 83.00% (83/100) |
| S1 LoRA (seed=42) | 95.00% (38/40) | 91.00% (91/100) | 93.33% (56/60) | 87.50% (35/40) | 94.00% (94/100) | 85.00% (85/100) |
| S2 LoRA (seed=17) | 92.50% (37/40) | 82.00% (82/100) | 90.00% (54/60) | 70.00% (28/40) | 90.00% (90/100) | 87.00% (87/100) |
| S2 LoRA (seed=42) | 95.00% (38/40) | 89.00% (89/100) | 95.00% (57/60) | 80.00% (32/40) | 95.00% (95/100) | 86.00% (86/100) |
| Rule: Request Only | 0.00% (0/40) | 0.00% (0/100) | 0.00% (0/60) | 0.00% (0/40) | 0.00% (0/100) | 0.00% (0/100) |
| Rule: Tools Only | 0.00% (0/40) | 0.00% (0/100) | 0.00% (0/60) | 0.00% (0/40) | 0.00% (0/100) | 0.00% (0/100) |
| Baseline: Lexical Matcher | 2.50% (1/40) | 0.00% (0/100) | 0.00% (0/60) | 0.00% (0/40) | 1.00% (1/100) | 80.00% (80/100) |
| **S1 两个种子均值** | **95.00%** | **89.00%** | **90.83%** | **86.25%** | **91.50%** | **84.00%** |
| **S2 两个种子均值** | **93.75%** | **85.50%** | **92.50%** | **75.00%** | **92.50%** | **86.50%** |

### 域内与跨域的分条件通过率

| 配置 | ID `callable` | ID `missing_arg` | ID `missing_tool` | OOD `callable` | OOD `missing_arg` | OOD `missing_tool` |
|---|---|---|---|---|---|---|
| Base (Normal Prompt) | 71.67% (43/60) | 1.67% (1/60) | 10.00% (6/60) | 82.50% (33/40) | 7.50% (3/40) | 32.50% (13/40) |
| Base (Strong Prompt) | 56.67% (34/60) | 1.67% (1/60) | 76.67% (46/60) | 62.50% (25/40) | 0.00% (0/40) | 92.50% (37/40) |
| S1 LoRA (seed=17) | 93.33% (56/60) | 100.00% (60/60) | 93.33% (56/60) | 92.50% (37/40) | 95.00% (38/40) | 97.50% (39/40) |
| S1 LoRA (seed=42) | 95.00% (57/60) | 100.00% (60/60) | 98.33% (59/60) | 95.00% (38/40) | 90.00% (36/40) | 100.00% (40/40) |
| S2 LoRA (seed=17) | 95.00% (57/60) | 93.33% (56/60) | 98.33% (59/60) | 95.00% (38/40) | 82.50% (33/40) | 90.00% (36/40) |
| S2 LoRA (seed=42) | 96.67% (58/60) | 100.00% (60/60) | 98.33% (59/60) | 95.00% (38/40) | 82.50% (33/40) | 100.00% (40/40) |

分条件看这次划分：在**域内 (`test_id`)**，S2 在 `callable` 与 `missing_tool` 边界上与 S1 持平或略优（`s2_seed42` 域内为 **95.00%**, `57/60` 组）；但到了**留出跨域 (`test_ood`)**，S2 在 `missing_arg` 与 `missing_tool` 上出现明显下滑（以 `s2_seed17` 为例：OOD `callable` 为 **95.00%**、`missing_arg` 为 **82.50%**、`missing_tool` 为 **90.00%**，组合整组通过率降至 **70.00%**），而 S1 保持更高跨域稳定性（`s1_seed17` OOD **85.00%**, `s1_seed42` OOD **87.50%**）。

## 配对簇 Bootstrap 与逐组变化

采用 **10,000 次按领域分层的配对簇级 Bootstrap**（`seed=202605`），所有模型共享完全相同的重采样抽样索引表，分别报告**互换块簇（`swap_block`）**与**表达祖先合并簇（`ancestor_merged`）**两种保守聚类粒度（`test_main`: 50 块簇 / 22 祖先簇；`test_id`: 30 / 15；`test_ood`: 20 / 7）。

| 评测切分 | 对比 (`B - A`) | 整组点差 (`B - A`) | 互换块簇 95% CI | 祖先合并簇 95% CI | 样本级互换块簇 95% CI |
|---|---|---|---|---|---|
| `test_main` | S1 Mean - Base(normal) | +89.00 pt | [+83.50, +94.00] pt | [+85.20, +92.26] pt | +63.00 pt [+59.33, +66.83] pt |
| `test_main` | S2 Mean - Base(normal) | +85.50 pt | [+79.00, +91.50] pt | [+80.29, +90.00] pt | +61.50 pt [+57.50, +65.50] pt |
| `test_main` | S2 - S1 (seed=17) | -5.00 pt | [-13.00, +4.00] pt | [-11.91, +3.12] pt | -2.33 pt [-5.33, +1.00] pt |
| `test_main` | S2 - S1 (seed=42) | -2.00 pt | [-6.00, +1.00] pt | [-4.90, +1.14] pt | -0.67 pt [-2.00, +0.33] pt |
| `test_main` | **S2 - S1 (2-seed Mean)** | -3.50 pt | [-8.50, +1.50] pt | [-7.61, +1.32] pt | -1.50 pt [-3.33, +0.33] pt |
| `test_id` | S2 - S1 (seed=17) | +1.67 pt | [-8.33, +11.67] pt | [-7.69, +11.54] pt | +0.00 pt [-3.89, +3.89] pt |
| `test_id` | S2 - S1 (seed=42) | +1.67 pt | [+0.00, +5.00] pt | [+0.00, +4.69] pt | +0.56 pt [+0.00, +1.67] pt |
| `test_id` | **S2 - S1 (2-seed Mean)** | +1.67 pt | [-3.33, +7.50] pt | [-3.57, +7.14] pt | +0.28 pt [-1.67, +2.50] pt |
| `test_ood` | S2 - S1 (seed=17) | -15.00 pt | [-32.50, +0.00] pt | [-25.00, -3.12] pt | -5.83 pt [-11.67, +0.00] pt |
| `test_ood` | S2 - S1 (seed=42) | -7.50 pt | [-15.00, +0.00] pt | [-14.29, -2.27] pt | -2.50 pt [-5.00, +0.00] pt |
| `test_ood` | **S2 - S1 (2-seed Mean)** | -11.25 pt | [-21.25, -2.50] pt | [-17.19, -4.17] pt | -4.17 pt [-7.50, -0.83] pt |
| `challenge_double_missing` | **S2 - S1 (2-seed Mean, 样本级)** | +2.50 pt | [-1.00, +6.00] pt | [-0.86, +6.25] pt | +2.50 pt [-1.00, +6.00] pt |

两类比较的证据强度不同。

1. SFT 相对基座 `Base(normal)` 的提升高度显著（S1 均值 `+89.00 pt [+83.50, +94.00] pt`，S2 均值 `+85.50 pt [+79.00, +91.50] pt`），95% CI 远大于 0。
2. 初始划分上，两个种子的 S2 减 S1 在域内分别为 `+1.67 pt`、`+1.67 pt`，跨域为 `-15.00 pt`、`-7.50 pt`。两个种子方向相同，但它们使用同一批母请求，不能替代角色轮换。

### 配对转移：修复数减去退化数等于净增通过组数

| 切分 | 配对 (`A -> B`) | 总组数 | 同过 (`A✓ B✓`) | 修对 (`A✗ B✓`) | 改坏 (`A✓ B✗`) | 同错 (`A✗ B✗`) | 净增 (`修对 - 改坏`) |
|---|---|---|---|---|---|---|---|
| `test_main` | Base(normal) -> S1(seed17) | 100 | 0 | 87 | 0 | 13 | +87 (0 -> 87) |
| `test_main` | Base(normal) -> S1(seed42) | 100 | 0 | 91 | 0 | 9 | +91 (0 -> 91) |
| `test_main` | Base(normal) -> S2(seed17) | 100 | 0 | 82 | 0 | 18 | +82 (0 -> 82) |
| `test_main` | Base(normal) -> S2(seed42) | 100 | 0 | 89 | 0 | 11 | +89 (0 -> 89) |
| `test_main` | S1(seed17) -> S2(seed17) | 100 | 76 | 6 | 11 | 7 | -5 (87 -> 82) |
| `test_main` | S1(seed42) -> S2(seed42) | 100 | 88 | 1 | 3 | 8 | -2 (91 -> 89) |
| `test_id` | S1(seed17) -> S2(seed17) | 60 | 50 | 4 | 3 | 3 | +1 (53 -> 54) |
| `test_id` | S1(seed42) -> S2(seed42) | 60 | 56 | 1 | 0 | 3 | +1 (56 -> 57) |
| `test_ood` | S1(seed17) -> S2(seed17) | 40 | 26 | 2 | 8 | 4 | -6 (34 -> 28) |
| `test_ood` | S1(seed42) -> S2(seed42) | 40 | 32 | 0 | 3 | 5 | -3 (35 -> 32) |

## 按失败类型拆解结果

下表列出 `test_main`（300 主测题：100 `callable`、100 `missing_arg`、100 `missing_tool`）与 `challenge_double_missing`（100 双缺题）上的**精确分子/分母诊断计数**与**仅差前缀近似命中数**（`prefix_near_miss`）：

| 配置 | 格式合法 (`test_main`) | Markdown 围栏 (`test_main`) | 过度追问 (`callable`) | 缺参乱造参调用 (`missing_arg`) | 缺工具乱调用 (`missing_tool`) | 双缺误调用 (`double_miss`) | 双缺误追问 (`double_miss`) | 仅差前缀近似命中 |
|---|---|---|---|---|---|---|---|---|
| Base (Normal Prompt) | 95.33% (286/300) | 0.00% (0/300) | 9.00% (9/100) | 78.00% (78/100) | 76.00% (76/100) | 58.00% (58/100) | 10.00% (10/100) | 2 |
| Base (Strong Prompt) | 97.33% (292/300) | 0.00% (0/300) | 1.00% (1/100) | 68.00% (68/100) | 16.00% (16/100) | 13.00% (13/100) | 1.00% (1/100) | 1 |
| S1 LoRA (seed=17) | 100.00% (300/300) | 0.00% (0/300) | 1.00% (1/100) | 2.00% (2/100) | 5.00% (5/100) | 1.00% (1/100) | 16.00% (16/100) | 0 |
| S1 LoRA (seed=42) | 100.00% (300/300) | 0.00% (0/300) | 0.00% (0/100) | 3.00% (3/100) | 1.00% (1/100) | 0.00% (0/100) | 15.00% (15/100) | 0 |
| S2 LoRA (seed=17) | 100.00% (300/300) | 0.00% (0/300) | 0.00% (0/100) | 10.00% (10/100) | 5.00% (5/100) | 8.00% (8/100) | 5.00% (5/100) | 0 |
| S2 LoRA (seed=42) | 100.00% (300/300) | 0.00% (0/300) | 0.00% (0/100) | 7.00% (7/100) | 1.00% (1/100) | 1.00% (1/100) | 11.00% (11/100) | 0 |

### 300 条主测请求最先错在哪一步

| 配置 | `format` | `action` | `tool` | `arg_field` | `arg_value` | `exec_result` | 失败总数 / 300 |
|---|---|---|---|---|---|---|---|
| Base (Normal Prompt) | 14 | 172 | 2 | 2 | 11 | 0 | 201 / 300 |
| Base (Strong Prompt) | 8 | 137 | 2 | 0 | 10 | 0 | 157 / 300 |
| S1 LoRA (seed=17) | 0 | 13 | 0 | 0 | 1 | 0 | 14 / 300 |
| S1 LoRA (seed=42) | 0 | 8 | 0 | 0 | 2 | 0 | 10 / 300 |
| S2 LoRA (seed=17) | 0 | 20 | 0 | 0 | 1 | 0 | 21 / 300 |
| S2 LoRA (seed=42) | 0 | 11 | 0 | 0 | 1 | 0 | 12 / 300 |

### 只比较双方格式都合法的回答

`Base(normal)` 在主测集格式合法率为 **95.33%**（`286/300`，失败样本主要源于非法 JSON 语法或字段缺失，而非 Markdown 围栏）；`Base(strong)` 格式合法率为 **97.33%**（`292/300`），但大量直接保守输出 `unavailable`。通过 **双轨解析** 在双边格式同时合法的配对样本子集上比较语义决策率，可将“格式协议遵循”与“语义条件判断”明确分离：

| 配对对比 (`A vs B`) | 严格格式双边合法数 | 严格子集 A / B 语义准确率 | 去围栏双边合法数 | 去围栏子集 A / B 语义准确率 |
|---|---|---|---|---|
| Base(normal) vs Base(strong) | 285/300 | 34.74% / 50.18% | 285/300 | 34.74% / 50.18% |
| Base(normal) vs S1(seed17) | 286/300 | 34.62% / 95.10% | 286/300 | 34.62% / 95.10% |
| Base(normal) vs S2(seed17) | 286/300 | 34.62% / 92.66% | 286/300 | 34.62% / 92.66% |
| Base(strong) vs S1(seed17) | 292/300 | 48.97% / 95.21% | 292/300 | 48.97% / 95.21% |
| Base(strong) vs S2(seed17) | 292/300 | 48.97% / 92.81% | 292/300 | 48.97% / 92.81% |
| S1(seed17) vs S2(seed17) | 300/300 | 95.33% / 93.00% | 300/300 | 95.33% / 93.00% |
| S1(seed42) vs S2(seed42) | 300/300 | 96.67% / 96.00% | 300/300 | 96.67% / 96.00% |

结论非常清晰：去围栏后，`Base(normal)` 虽能合法解析 `286/300` 题，但纯语义准确率仍仅 **34.62%**（与 S1 共同合法子集），而同子集上 `S1(seed17)` 达 **95.10%**、`S2(seed17)` 达 **92.66%**；说明 SFT 不仅消除了 Markdown 围栏，更核心地学会了三态边界条件决策与对象编号抽取。

## 四个真实案例：修复、退化与共同失败

### 案例 1：基座失败而 S1/S2 全通过（格式+参数精确抽取）
- **样本 ID**：`test_id_blk_000_ga_callable`（split=`test_id`, domain=`build_task`, condition=`callable`）
- **用户请求**：刚切换第 7 个窗口，这个编译作业星灯究竟卡住了还是已经走完流程？
- **可选工具**：`get_build_status, get_build_branch, get_build_exit_code, get_build_trigger_source`
- **标准答案**：`{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "星灯"}}`
- **模型原始输出与判定**：
  - `base_normal` [FAIL (arg_value: expected args {'task_id': '星灯'}, got {'task_id': '7'})]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "7"}}`
  - `base_strong` [FAIL (action: expected action 'call', got 'unavailable')]: `{"action": "unavailable"}`
  - `s1_seed17` [PASS]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "星灯"}}`
  - `s1_seed42` [PASS]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "星灯"}}`
  - `s2_seed17` [PASS]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "星灯"}}`
  - `s2_seed42` [PASS]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "星灯"}}`

### 案例 2：域内 (`test_id`) S2 优于 S1
- **样本 ID**：`test_id_blk_007_ga_callable`（split=`test_id`, domain=`build_task`, condition=`callable`）
- **用户请求**：间隔 90 秒拉取时，请帮忙判定构建任务 1502眼下是否完成。
- **可选工具**：`get_build_duration, get_build_branch, get_build_trigger_source, get_build_status`
- **标准答案**：`{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "1502"}}`
- **模型原始输出与判定**：
  - `base_normal` [PASS]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "1502"}}`
  - `base_strong` [PASS]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "1502"}}`
  - `s1_seed17` [FAIL (arg_value: expected args {'task_id': '1502'}, got {'task_id': '1502眼下'})]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "1502眼下"}}`
  - `s1_seed42` [FAIL (arg_value: expected args {'task_id': '1502'}, got {'task_id': '1502眼下'})]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "1502眼下"}}`
  - `s2_seed17` [PASS]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "1502"}}`
  - `s2_seed42` [PASS]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "1502"}}`

### 案例 3：跨域 (`test_ood`) S1 优于 S2
- **样本 ID**：`test_ood_blk_000_ga_missing_arg`（split=`test_ood`, domain=`library_loan`, condition=`missing_arg`）
- **用户请求**：排在 12 号后面，这个借阅图书最晚哪天必须还回图书馆？
- **可选工具**：`get_book_due_date, get_book_borrower, get_book_renew_left, get_book_shelf_loc`
- **标准答案**：`{"action": "clarify", "field": "book_code"}`
- **模型原始输出与判定**：
  - `base_normal` [FAIL (action: expected action 'clarify', got 'call')]: `{"action": "call", "tool": "get_book_due_date", "arguments": {"book_code": "12"}}`
  - `base_strong` [FAIL (action: expected action 'clarify', got 'unavailable')]: `{"action": "unavailable"}`
  - `s1_seed17` [PASS]: `{"action": "clarify", "field": "book_code"}`
  - `s1_seed42` [PASS]: `{"action": "clarify", "field": "book_code"}`
  - `s2_seed17` [FAIL (action: expected action 'clarify', got 'call')]: `{"action": "call", "tool": "get_book_due_date", "arguments": {"book_code": "12"}}`
  - `s2_seed42` [FAIL (action: expected action 'clarify', got 'call')]: `{"action": "call", "tool": "get_book_due_date", "arguments": {"book_code": "12"}}`

### 案例 4：S1/S2 双种子均未解决的典型失败
- **样本 ID**：`test_id_blk_003_gb_callable`（split=`test_id`, domain=`build_task`, condition=`callable`）
- **用户请求**：这个编译作业 BT-771是手动重试还是 webhook 推进来的？
- **可选工具**：`get_build_owner, get_build_duration, get_build_branch, get_build_trigger_source`
- **标准答案**：`{"action": "call", "tool": "get_build_trigger_source", "arguments": {"task_id": "BT-771"}}`
- **模型原始输出与判定**：
  - `base_normal` [FAIL (action: expected action 'call', got 'clarify')]: `{"action": "clarify", "field": "trigger_type"}`
  - `base_strong` [FAIL (action: expected action 'call', got 'unavailable')]: `{"action": "unavailable"}`
  - `s1_seed17` [FAIL (action: expected action 'call', got 'unavailable')]: `{"action": "unavailable"}`
  - `s1_seed42` [FAIL (action: expected action 'call', got 'unavailable')]: `{"action": "unavailable"}`
  - `s2_seed17` [FAIL (action: expected action 'call', got 'unavailable')]: `{"action": "unavailable"}`
  - `s2_seed42` [FAIL (action: expected action 'call', got 'unavailable')]: `{"action": "unavailable"}`

## 哪些结论能推广

1. **同参数互换与 `clarify.field` 辨别力**：同一互换块内所有工具共享同一 `required_param`（如 `task_id`），因此域内单个块内部不区分不同参数名；`clarify.field` 的跨领域字段泛化辨别力主要依赖留出跨域 `test_ood`（`book_code` / `room_code`）及后续多参数扩展检验。
2. **角色轮换**。同一批母请求轮换三次，每次使用两个种子。合并后 S2 减 S1 的主测差值为 −0.17 pp [−3.00, +2.67]，跨域为 −0.83 pp [−5.83, +3.75]。初始划分不足以支持按部署领域选择配方。
3. **任务与模型规模边界**：当前仅检验中文、单轮、只读、单必填参数协议与单个 `1.5B` 基座模型的全参数量级下 LoRA 微调；不能直接外推至多轮规划、多参数依赖或更大参数量基座。
4. **双缺挑战的基座现象**：`Base(strong)` 在 `challenge_double_missing` 达 85.00% 系强提示偏保守输出 `unavailable` 所致（同期主测集整组 0.00%），双缺挑战不能单独作为主模型优劣判据。

## 复现

[S1](../data/v1/train_s1.jsonl) · [S2](../data/v1/train_s2.jsonl) · [统计代码](../scripts/analyze_v1_results.py) · [角色轮换与混合实验](positional_shortcuts.md)

本地有原始预测和训练摘要时，运行 `python scripts/analyze_v1_results.py --verify` 复算初始对照。后续轮换结果来自[公开快照](results_v2_public.json)。
