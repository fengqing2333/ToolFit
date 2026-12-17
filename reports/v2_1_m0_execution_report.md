# ToolFit `v2.1`（`M0` 里程碑）执行与验收报告（供外部独立评审）

**简体中文** · [English](v2_1_m0_execution_report.en.md) · [ToolFit](../README.md)

> **当前状态**：`M0` 全部三项核心交付物已于分支 `feat/v2.1-m0-human-audit-ortho` 完成并通过全部门禁：
> 1. **交付物 1**：真实研究者 `fengqing` 已完成 `test_natgen_v2` 全部 72 组人工签审（62 `approved` / 10 `flagged_minor` / 0 `flagged_ambiguous`，详见 `docs/natgen_v2_human_signoff_record.md`），并已落盘至独立文件 `data/v2/p6/human_review_log.json`（`review_status = "human_reviewed"`），历史冻结文件 `data/v2/p6/{test_natgen_v2.jsonl,natgen_v2_metadata.json,manifest.json}` 零改动；
> 2. **交付物 2**：正交盲测集 `data/v3/natgen_ortho_v3.jsonl`（72 组 / 36 互换块 / 216 样本）已冻结并通过 14 项正交性与双 Tokenizer 审计；
> 3. **交付物 3**：34 个冻结 `v2.0.0` 模型零重训基线评测已完成并通过独立复核与收尾加固（含 29 个 `adapter_model.safetensors` SHA256 fail-closed 溯源校验）。
> 合并至 `main` 与是否打 `v2.1.0` 标签待研究者最终确认。

---

## 一、分支组织与冻结纪律核查

| 核查项 | 实测状态 |
|---|---|
| 开发分支名 | `feat/v2.1-m0-human-audit-ortho` |
| 分支起点 commit | `6fa1b53`（本地 `main` 的 2026-12-16 代码审查修复提交；不含 `0d79bce` README 优化提交） |
| 历史分支保护 | `feat/v2.1-human-audit-and-ortho` 保持只读停留在 `0d79bce`；未执行任何 rebase / reset / force-push / push `main` |
| 路线图同步 | `docs/ROADMAP_V3.md` M0 行分支列已更新为 `feat/v2.1-m0-human-audit-ortho`（commit `0a21841`） |
| 历史冻结数据完整性 | `data/v1/`、`data/v2/`（含 `data/v2/p0/fewshot_exemplars.json` 固定 SHA256）全部 **56 / 56** 历史冻结文件 SHA256 校验 100% 不变（零改写） |
| 历史预测与 v2 公开产物 | `runs/v1_*`、`runs/v2_*`、`reports/results_v2_public.json`、`reports/v2_report.md`、`reports/figures/*.svg` 零改动 |
| `data/v3/` 盲测冻结纪律 | `data/v3/{natgen_ortho_v3.jsonl,natgen_ortho_v3_metadata.json,manifest.json}` 一次盲测冻结后零改写 |
| 隐私与开源卫生 | 全量新增/修改跟踪文件零绝对本地路径、零私有文档关键词、零 `runs/` 或模型权重泄漏 |

---

## 二、交付物 2：正交盲测集 `data/v3/natgen_ortho_v3.jsonl`

### 2.1 设计动机、希腊-拉丁方分配表与结构性残余约束披露

为解除 `test_natgen_v2` 中 `table_size ∈ {3, 4, 5}` 与 `(domain, attribute)` 的确定性混杂（`block_idx % 3`），同时分离“地名型中英混合前缀”与编号形态效应，本阶段构建了 **4 领域 × 3 受测属性 = 12 个 `(domain, attribute)` 单元**、**36 个互换块 / 72 组 / 216 条样本**（单轮、只读、三条件 `callable / missing_arg / missing_tool`）的希腊-拉丁方正交盲测集：

- **领域划分**：2 个全新未见域（`lab_specimen` / `specimen_id`、`fleet_vehicle` / `vehicle_id`）+ 2 个可见域全新 v3 改写工具描述（`build_task` / `task_id`、`defect_ticket` / `ticket_id`）；每域配 6 个只读工具（3 个受测目标属性 + 3 个纯干扰工具），确保 `table_size = 5` 时始终有充足干扰项。
- **编号形态（`id_style`）**：`pure_cn_id`（24 组，纯 2 字中文代号，零重叠）、`pure_ascii_id`（24 组，如 `SPC-310`，紧邻中文零空格）、`mixed_cn_en_id`（24 组，以非地名意象为主的 2 字代号前缀如 `琥珀-SM21`，紧邻中文零空格；注：其中 `龙泉`、`开阳` 客观上与现实县市名重合，第 3.4 节附剔除 `龙泉-PL63` 与 `开阳-TR81` 后的 22 组敏感性分析；工具参数描述均采用“唯一编号”而非“不含前缀”）。
- **语体正交（`phrasing_style`）**：72 条完全独立手写中文最小对立对，均分 `colloquial`（24 组）/ `ellipsis_inversion`（24 组）/ `multi_distractor_nums`（24 组），且缺参句严格使用单数指代、零实体泄漏。
- **结构性残余约束显式披露（重要）**：
  1. 本设计精确消除了 `table_size × (domain, attribute)`、`table_size × id_style`、`id_style × (domain, attribute)`、`id_style × is_pos1` 及 `phrasing_style` 等 14 项边际关联（未舍入 Cramér's V 全部 `<= 1e-12`，报告为 `0.0000`）；
  2. 但按均匀随机槽位期望 $P(\text{pos}_1) = 1/M$（$M \in \{3, 4, 5\}$）取整后，`table_size = 3, 4, 5` 对应的 `pos_1` 块数分别为 **`4/12 (33.3%)`、`3/12 (25.0%)`、`2/12 (16.7%)`**（`table_size × is_pos1` 的 Cramér's V = **`0.1571`**），且 `pos_4` 仅存在于 `table_size ≥ 4`、`pos_5` 仅存在于 `table_size = 5`（全集槽位分布 `pos_1..pos_5 = 18 / 20 / 20 / 10 / 4` 组）。
  3. 此外，在单个 `(domain, attr_pair)` 单元内部，3 个 `table_size` 水平按拉丁方分别配对 3 种 `id_style`（在 12 个单元汇总边际上完全平衡至 `Cramér's V = 0.0000`，但单个单元内部并非同 `id_style` 配对）。
  4. 因此，对存在严重 `pos_1` 坍塌的模型（如 `S-Mix-Original`），`table_size` 边际对比不可直接归因为纯“干扰工具数效应”，必须结合第 3.3 节的槽位分层与共同支持集（`pos_1..pos_3`）敏感性分析解读。

| 领域（可见性 / 参数名） | 互换属性对（Swap Pair） | `table_size = 3` | `table_size = 4` | `table_size = 5` |
|---|---|---|---|---|
| `lab_specimen`（未见域 / `specimen_id`） | `storage_zone + custodian` | `CN` (`pos_1`) | `ASC` (`pos_2`) | `MIX` (`pos_5`) |
| | `custodian + assay_status` | `ASC` (`pos_2`) | `MIX` (`pos_3`) | `CN` (`pos_2`) |
| | `assay_status + storage_zone` | `MIX` (`pos_3`) | `CN` (`pos_1`) | `ASC` (`pos_1`) |
| `fleet_vehicle`（未见域 / `vehicle_id`） | `depot_site + assigned_driver` | `ASC` (`pos_3`) | `MIX` (`pos_4`) | `CN` (`pos_3`) |
| | `assigned_driver + inspection_due` | `MIX` (`pos_1`) | `CN` (`pos_2`) | `ASC` (`pos_2`) |
| | `inspection_due + depot_site` | `CN` (`pos_2`) | `ASC` (`pos_3`) | `MIX` (`pos_1`) |
| `build_task`（可见域改写 / `task_id`） | `status + branch` | `MIX` (`pos_2`) | `CN` (`pos_3`) | `ASC` (`pos_3`) |
| | `branch + owner` | `CN` (`pos_3`) | `ASC` (`pos_4`) | `MIX` (`pos_2`) |
| | `owner + status` | `ASC` (`pos_1`) | `MIX` (`pos_1`) | `CN` (`pos_4`) |
| `defect_ticket`（可见域改写 / `ticket_id`） | `severity + assignee` | `CN` (`pos_1`) | `ASC` (`pos_1`) | `MIX` (`pos_3`) |
| | `assignee + fix_version` | `ASC` (`pos_2`) | `MIX` (`pos_2`) | `CN` (`pos_5`) |
| | `fix_version + severity` | `MIX` (`pos_3`) | `CN` (`pos_4`) | `ASC` (`pos_4`) |

### 2.2 冻结前硬门禁与文件指纹（`data/v3/manifest.json`）

| 审计项 | 实测值 |
|---|---|
| 规模 | `72` 组 / `36` 互换块 / `216` 条样本 |
| 跨数据集泄漏（对比 `v1` 5 文件 + `confirm_v2` + `test_natgen_v2` + `stress` 5 文件 + `pilot` + 历史 `mock_world` peer 实体） | 请求 `0` / 骨架 `0` / 实体 `0` / 模板族 `0` |
| `mock_world` 碰撞 / `callable` 模拟执行失败 | `0` / `0`（100% 通过） |
| 全部 14 项正交独立性检验（未舍入 `abs(V) <= 1e-12` 断言） | **全部 Cramér's V = `0.0000`**；`3×3` 每格精确 4 块（8 组）；`pos_1` 按 `id_style` 精确 `(3, 3, 3)` 块 |
| 残余槽位诊断（`compute_slot_confounding_diagnostics`） | `table_size × is_pos1` Cramér's V = `0.1571`（`pos_1` 块数 `4 / 3 / 2`）；全集槽位 `18 / 20 / 20 / 10 / 4` 组 |
| 双 Tokenizer 序列长度（`normal / strong`，硬上限 `768`） | `Qwen2.5-1.5B-Instruct`: `713 / 752`；`Qwen2.5-3B-Instruct`: `713 / 752` |
| `data/v3/natgen_ortho_v3.jsonl` SHA256 | `ffeb9675dd326be170ce8fdbc93aa0542952d78d272ffcb70f8e41e9fb6a519d` |
| `data/v3/natgen_ortho_v3_metadata.json` SHA256 | `2e51ffc8b4add11db6032bc74557c316489e76ac71f07efaf6f2486947b5d721` |

---

## 三、交付物 3：冻结 `v2.0.0` 34 模型零重训基线评测（`natgen_ortho_v3`）

评测脚本 `scripts/run_v3_m0_ortho_eval.py` 严格执行 P6 防吞错与全量 fail-closed provenance 校验（逐行校验 `sample_id`、`error/raw_output`、`model_id`、`revision`、`prompt_mode`、`prompt_sha256`、`adapter_path` 及 6-shot `fewshot_mode`/`exemplar_ids`，并直接计算全部 29 个 LoRA adapter 的 `adapter_model.safetensors` SHA256 与 `train_summary.json` 中的 `adapter_sha256`、`data_sha256`、`seed` 强匹配，缺失任一字段即抛出 `RuntimeError` 中止）。下列 5 张结果表均由 `scripts/build_v3_m0_public_report.py` 从 `reports/results_v3_m0_ortho_public.json` 自动渲染并受单测字节级一致性锁保护。

### 3.1 总表与边际分解（**Class A 证据**：冻结权重在冻结正交盲测集上的确定性复算）

<!-- AUTO_TABLE:main_summary:START -->
| 模型 / 配方（种子数） | Overall | `size=3` | `size=4` | `size=5` | `pure_cn` | `pure_ascii` | `mixed_cn_en` | Unseen / Seen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_1.5b_normal` | `0.00%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0% / 0.0%` |
| `base_1.5b_strong` | `0.00%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0% / 0.0%` |
| `base_1.5b_6shot` | `0.00%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0% / 0.0%` |
| `base_3b_normal` | `4.17%` | `4.2%` | `0.0%` | `8.3%` | `8.3%` | `4.2%` | `0.0%` | `5.6% / 2.8%` |
| `base_3b_strong` | `16.67%` | `16.7%` | `12.5%` | `20.8%` | `12.5%` | `20.8%` | `16.7%` | `19.4% / 13.9%` |
| `1.5B S-Mix-Original` (5 seeds) | `45.83% ± 8.51%` | `37.5%` | `50.8%` | `49.2%` | `43.3%` | `45.8%` | `48.3%` | `49.4% / 42.2%` |
| `1.5B S2` (5 seeds) | `65.56% ± 4.85%` | `64.2%` | `70.8%` | `61.7%` | `68.3%` | `61.7%` | `66.7%` | `71.7% / 59.4%` |
| `1.5B S-Mix-PosOnly` (5 seeds) | `76.11% ± 10.64%` | `73.3%` | `78.3%` | `76.7%` | `79.2%` | `81.7%` | `67.5%` | `80.0% / 72.2%` |
| `1.5B S1` (5 seeds) | `77.22% ± 7.45%` | `76.7%` | `76.7%` | `78.3%` | `75.0%` | `80.8%` | `75.8%` | `79.4% / 75.0%` |
| `1.5B S-Mix-Balanced` (5 seeds) | `83.33% ± 14.33%` | `79.2%` | `84.2%` | `86.7%` | `85.8%` | `85.0%` | `79.2%` | `83.9% / 82.8%` |
| `3B S-Mix-Original` (2 seeds) | `92.36% ± 6.87%` | `95.8%` | `93.8%` | `87.5%` | `93.8%` | `97.9%` | `85.4%` | `88.9% / 95.8%` |
| `3B S-Mix-Balanced` (2 seeds) | `95.83% ± 3.93%` | `91.7%` | `100.0%` | `95.8%` | `95.8%` | `97.9%` | `93.8%` | `97.2% / 94.4%` |
<!-- AUTO_TABLE:main_summary:END -->

### 3.2 非膨胀配对簇 Bootstrap 95% CI（`n_boot = 10,000`，多种子先按组取均值再抽样，**Class A**）

#### （1）跨模型对比（36 个互换块 / 72 组，按领域分层）

<!-- AUTO_TABLE:cross_model_bootstraps:START -->
| 跨模型对比（36 互换块 / 72 组，领域分层） | 差值与 95% CI | 0 是否在 CI 外 |
|---|---|---|
| `1.5B Balanced − Original` (5 seeds) | `+37.50 pp [+26.94, +48.33]` | 是（严格非 0） |
| `1.5B PosOnly − Original` (5 seeds) | `+30.28 pp [+19.44, +41.94]` | 是（严格非 0） |
| `1.5B Balanced − S1` (5 seeds) | `+6.11 pp [+1.39, +11.11]` | 是（严格非 0） |
| `1.5B Balanced − S2` (5 seeds) | `+17.78 pp [+12.22, +23.06]` | 是（严格非 0） |
| `1.5B S2 − S1` (5 seeds) | `-11.67 pp [-17.78, -5.56]` | 是（严格非 0） |
| `3B Balanced − 3B Original` (2 seeds) | `+3.47 pp [-1.39, +9.03]` | 否（CI 跨 0） |
| `3B Balanced − 1.5B Balanced` (matched 2 seeds `17, 42`) | `+7.64 pp [+2.08, +13.19]` | 是（严格非 0） |
| `3B Original − 1.5B Original` (matched 2 seeds `17, 42`) | `+52.08 pp [+40.97, +63.21]` | 是（严格非 0） |
<!-- AUTO_TABLE:cross_model_bootstraps:END -->

#### （2）模型内部匹配 `(domain, attr_pair)` 12 单元全量边际对比（全部 5 模型 × 6 对比，零遗漏）

<!-- AUTO_TABLE:within_model_marginals:START -->
| 模型（匹配 12 单元 / 24 组） | `size 5−3` | `size 4−3` | `size 5−4` | `mixed − ascii` | `cn − ascii` | `mixed − cn` |
|---|---|---|---|---|---|---|
| `1.5B Balanced` (5 seeds) | `+7.50 pp [-1.67, +16.67]` | `+5.00 pp [-5.00, +15.83]` | `+2.50 pp [-7.50, +13.33]` | `-5.83 pp [-15.83, +2.50]` | `+0.83 pp [-7.50, +7.50]` | `-6.67 pp [-19.17, +5.00]` |
| `1.5B PosOnly` (5 seeds) | `+3.33 pp [-8.33, +15.00]` | `+5.00 pp [-9.17, +20.00]` | `-1.67 pp [-12.50, +8.33]` | `-14.17 pp [-27.50, -1.67]` | `-2.50 pp [-10.83, +5.83]` | `-11.67 pp [-21.67, -1.67]` |
| `1.5B Original` (5 seeds) | `+11.67 pp [-16.67, +40.83]` | `+13.33 pp [-12.50, +40.83]` | `-1.67 pp [-16.67, +13.33]` | `+2.50 pp [-20.83, +25.83]` | `-2.50 pp [-21.67, +15.00]` | `+5.00 pp [-24.17, +31.67]` |
| `3B Balanced` (2 seeds) | `+4.17 pp [-2.08, +10.42]` | `+8.33 pp [+2.08, +14.58]` | `-4.17 pp [-12.50, +0.00]` | `-4.17 pp [-14.58, +4.17]` | `-2.08 pp [-8.33, +4.17]` | `-2.08 pp [-8.33, +4.17]` |
| `3B Original` (2 seeds) | `-8.33 pp [-22.92, +6.25]` | `-2.08 pp [-10.42, +6.25]` | `-6.25 pp [-16.67, +4.17]` | `-12.50 pp [-20.83, -4.17]` | `-4.17 pp [-10.42, +2.08]` | `-8.33 pp [-20.83, +4.17]` |
<!-- AUTO_TABLE:within_model_marginals:END -->

- **关键观察（严格区分显著与无显著结果，Class A）**：
  1. **`table_size` 效应**：在已解除 `(domain, attribute)` 混杂但保留均匀槽位构成（`pos_1` 比例 `33.3% / 25.0% / 16.7%`）的条件下，未观察到工具数从 3 增至 5 带来的单调下降；`3B Balanced` 的 `size 4 − 3` 虽然原始配对簇 Bootstrap 95% CI 未覆盖 0（`+8.33 pp [+2.08, +14.58]`），但逐单元拆解显示 12 个匹配单元中**仅 4 个出现非零差异且全部来自 `seed42`**（`seed17` 在 12 个单元上差异全为 0），额外双侧精确符号翻转敏感性检验 **`p = 0.125`**；叠加上小样本（`n = 12` 匹配单元）、多重比较（30 项模型内边际对比）与训练种子不确定性（`n = 2` 种子），该结果**不表述为确定性工具数量收益**。`1.5B Original` 的 `size 5 − 3` 出现较大正点估计（`+11.67 pp [-16.67, +40.83]`，CI 极宽跨 0），须结合下方槽位敏感性分析解读。
  2. **`id_style` 效应（`id_style × is_pos1` 精确正交，Cramér's V = `0.0000`）**：`mixed_cn_en_id − pure_ascii_id` 在 `1.5B PosOnly`（`-14.17 pp [-27.50, -1.67]`）与 `3B Original`（`-12.50 pp [-20.83, -4.17]`）上 95% CI 严格小于 0；在 `1.5B Balanced`（`-5.83 pp [-15.83, +2.50]`）与 `3B Balanced`（`-4.17 pp [-14.58, +4.17]`）上差距收窄且 CI 跨 0。
  3. **跨基准观察（Class C 开放假设，非受控消融）**：相较 `test_natgen_v2` 中 `3B Balanced` 在地名型前缀 `mixed_cn_en_id` 上的 `58.82%`，在 `natgen_ortho_v3`（以非地名意象为主的前缀）上达到 `93.75%`。因两套基准同时存在领域、表述与前缀词表差异，该差异仅作为 **Class C** 开放假设记录（提示前缀过切分可能同时受 BPE 混合形态边界与地名语义先验影响），尚待 M3 定向混合编号注入实验验证。

### 3.3 槽位控制与共同支持集（`pos_1..pos_3`）敏感性分析（回应 `table_size × is_pos1` 残余结构，**Class A**）

<!-- AUTO_TABLE:slot_sensitivity:START -->
| 模型 | `pos_1` (`sz 3/4/5`, `n=8/6/4`) | `non_pos_1` (`sz 3/4/5`, `n=16/18/20`) | `non_pos_1` (`5−3`) | 共同支持 `pos_1..3` (`sz 3/4/5`, `n=24/18/16`) | `pos_1..3` (`5−3`) |
|---|---|---|---|---|---|
| `1.5B Balanced` (5 seeds) | `82.5% / 80.0% / 75.0%` | `77.5% / 85.6% / 89.0%` | `+11.50 pp` | `79.2% / 78.9% / 85.0%` | `+5.83 pp` |
| `1.5B PosOnly` (5 seeds) | `82.5% / 60.0% / 65.0%` | `68.8% / 84.4% / 79.0%` | `+10.25 pp` | `73.3% / 73.3% / 77.5%` | `+4.17 pp` |
| `1.5B Original` (5 seeds) | `0.0% / 0.0% / 0.0%` | `56.2% / 67.8% / 59.0%` | `+2.75 pp` | `37.5% / 38.9% / 47.5%` | `+10.00 pp` |
| `3B Balanced` (2 seeds) | `81.2% / 100.0% / 100.0%` | `96.9% / 100.0% / 95.0%` | `-1.88 pp` | `91.7% / 100.0% / 93.8%` | `+2.08 pp` |
| `3B Original` (2 seeds) | `87.5% / 91.7% / 75.0%` | `100.0% / 94.4% / 90.0%` | `-10.00 pp` | `95.8% / 91.7% / 90.6%` | `-5.21 pp` |
<!-- AUTO_TABLE:slot_sensitivity:END -->

> 解读：对 `1.5B S-Mix-Original`（`pos_1` 严重坍塌），在 `non_pos_1` 子集上 `size 5 − 3` 与整体方向及幅度对比可直接暴露 `pos_1` 占比从 `33.3%` 降至 `16.7%` 对全集边际差值的拉升贡献；而在 `pos_4/pos_5` 仅存在于较大表长的结构限制下，本基准无法在全槽位上完全分离“表长”与“新槽位出现”，仅能在共同支持 `pos_1..pos_3` 与 `non_pos_1` 上做辅助稳健性检验。

### 3.4 `mixed_cn_en_id` 地名重合前缀（`龙泉-PL63`、`开阳-TR81`）敏感性分析（**Class A**）

<!-- AUTO_TABLE:mixed_id_geo_sensitivity:START -->
| 模型 | 全部 24 组 `mixed_cn_en_id` | 剔除 `龙泉-PL63`/`开阳-TR81` 后 22 组 | 差值（22 组 − 24 组） | `龙泉-PL63` 通过种子 | `开阳-TR81` 通过种子 |
|---|---:|---:|---:|---:|---:|
| `1.5B Balanced` (5 seeds) | `79.17% ± 12.50%` | `80.00% ± 15.28%` | `+0.83 pp` | `5/5` | `2/5` |
| `1.5B PosOnly` (5 seeds) | `67.50% ± 13.63%` | `68.18% ± 13.25%` | `+0.68 pp` | `5/5` | `1/5` |
| `1.5B Original` (5 seeds) | `48.33% ± 9.59%` | `45.45% ± 10.66%` | `-2.88 pp` | `5/5` | `3/5` |
| `3B Balanced` (2 seeds) | `93.75% ± 2.95%` | `93.18% ± 3.21%` | `-0.57 pp` | `2/2` | `2/2` |
| `3B Original` (2 seeds) | `85.42% ± 8.84%` | `84.09% ± 9.64%` | `-1.33 pp` | `2/2` | `2/2` |
<!-- AUTO_TABLE:mixed_id_geo_sensitivity:END -->

---

## 四、交付物 1：`test_natgen_v2` 真实人工签审状态（已完成）

- **真实签审状态**：`human_reviewed`（已落盘至独立文件 `data/v2/p6/human_review_log.json`，原始签审纪要留档于 `docs/natgen_v2_human_signoff_record.md`）。
- **签审摘要**：
  - 签审人：`fengqing`（真实研究者，非 AI/自动化代签）；
  - 签审范围：全部 72 组（`ngv2_blk_000_a` ~ `ngv2_blk_035_b`，216 条样本）；
  - 逐组结论：**`62` `approved` / `10` `flagged_minor` / `0` `flagged_ambiguous`**（第 1 批 21/3/0，第 2 批 17/7/0，第 3 批 24/0/0；10 组 `flagged_minor` 均为轻微措辞观察，无需改写金标：`ngv2_blk_005_b`“主集群”、`ngv2_blk_021_a`“主干”及 `parcel_dispatch` 域 8 组改写工具描述“这票货”指代）；
  - 冻结数据只读保护：`data/v2/p6/test_natgen_v2.jsonl`（`1b0da2ee...`）、`data/v2/p6/natgen_v2_metadata.json` 与 `data/v2/p6/manifest.json`（`fc303002...`）零改动；`scripts/record_natgen_v2_human_review.py --verify` 通过。
- **配套工具链**：三批紧凑签审清单留档于 `docs/natgen_v2_review_batches.md`；失败即中止的签审落盘与校验脚本 `scripts/record_natgen_v2_human_review.py` 强制校验冻结源文件 SHA256、非 AI 审阅者标识、元数据字段与严格 ISO-8601 UTC 时间戳。

---

## 五、全量验收门禁矩阵（Pass Gate）

| # | 验收命令 | 实测结果 |
|---:|---|---|
| 1 | 本机完整 `pytest -q`（含双 Tokenizer 与 `runs/` 复算） | **PASS：`103 passed, 0 skipped, 0 failed`** |
| 2 | 模拟纯公开 CI `pytest -q -m "not requires_tokenizer and not requires_runs"` | **PASS：`67 passed, 36 deselected, 0 failed`**（含 34 模型 + 38 Bootstrap + 5 张自动表全量复算 + M0.1 公开快照校验） |
| 3 | `uv run python scripts/recompute_all.py --verify` | **ALL PASS：11 / 11 历史阶段 + 56 / 56 历史冻结文件零变动**（`Total LoRA runs=111`, `14.878h`） |
| 4 | `uv run python scripts/build_v2_public_artifacts.py --verify-report --verify-bootstraps` | **PASS：9 张 AUTO_TABLE + 13 组公开配对 Bootstrap 全部一致** |
| 5 | `uv run python scripts/generate_v2_figures.py` + `git diff --exit-code reports/figures/` | **PASS：6 张 SVG 字节级确定性复现，0 diff** |
| 6 | `uv run python scripts/build_v3_m0_ortho_dataset.py --verify --check-tokenizers` | **PASS：0 泄漏 / 0 碰撞 / 14 项未舍入 Cramér's V <= `1e-12` / 双 Tokenizer `713 / 752 <= 768`** |
| 7 | `uv run python scripts/run_v3_m0_ortho_eval.py --verify` | **PASS：34 模型全量 provenance、边际分解、槽位/地名敏感性与配对 Bootstrap 逐项一致** |
| 8 | `uv run python scripts/build_v3_m0_public_report.py --verify-report` | **PASS：5 张 `AUTO_TABLE` 与公开快照字节级一致** |

---

## 六、外部独立评审与修订记录

本分支已完成两轮独立外部评审与复核（34 份模型预测重新判分、29 个 LoRA 权重 `adapter_model.safetensors` SHA256、56 个历史冻结文件、14 项正交性检查、5 张报告自动表及干净公开仓库测试均已通过）。初审给出 10 项问题（2 高 / 5 中 / 3 低），连同复核收尾建议已全部逐项修复并复验（同时严格保持已盲测的 `data/v3/` 冻结文件字节不变）：
1. **高优先级 #1**：新增 `compute_slot_confounding_diagnostics` 与 `table_size_slot_sensitivity`（`is_pos1` / `non_pos1` / 共同支持 `pos_1..3`），报告中全量披露全部 5 模型 × 6 项边际对比及 `table_size × is_pos1`（Cramér's V = `0.1571`）结构限制，撤回“完全无混杂/均不显著”表述；复核收尾中进一步对 `3B Balanced size 4−3` 补充 4/12 非零单元全来自 `seed42` 与双侧精确符号翻转 `p = 0.125` 限制，不再表述为确定性工具数量收益。
2. **高优先级 #2**：修复 `base_3b_normal`（`5.6% / 2.8%`）与 `base_3b_strong`（`19.4% / 13.9%`）`Unseen / Seen` 人工抄写错误，并引入 `scripts/build_v3_m0_public_report.py` 5 张 `AUTO_TABLE` 自动渲染与单测字节级一致性锁。
3. **中优先级 #3（含收尾强化）**：在 `scripts/run_v3_m0_ortho_eval.py` 补全逐行 `model_id`/`revision`/`prompt_mode`/`prompt_sha256`/`adapter_path`/6-shot `fewshot_mode`/`exemplar_ids` provenance 校验，并将 29 个 LoRA adapter 校验强化为直接计算 `adapter_model.safetensors` SHA256 与 `train_summary.json` 中 `adapter_sha256`/`data_sha256`/`seed` 强匹配（缺失任一字段 fail-closed 抛错，取消仅 warning 继续）。
4. **中优先级 #4 & 低优先级 #8**：在 `scripts/record_natgen_v2_human_review.py` 固化冻结 P6 源文件与 manifest SHA256 校验，补齐元数据字段、严格 ISO-8601 UTC 时间戳与正则化 AI 审阅者拒止规则，并增加篡改源文件 fail-closed 单测。
5. **中优先级 #5**：修正 `MIXED_CN_PREFIXES` 注释与报告措辞，如实披露 `龙泉`、`开阳` 与地名重合，并增补 24 组 vs 22 组敏感性分析表。
6. **中优先级 #6**：将 `tests/test_v3_m0_ortho.py` 纯公开快照复算测试扩展至**全部 34 模型 + 全部 8 个跨模型 Bootstrap + 全部 30 个模型内 Bootstrap + 全部敏感性分析**，并补全 `regen_meta == frozen_meta` 与报告自动表校验。
7. **中优先级 #7**：将跨基准比较统一降级标注为 **Class C**，与 `reports/v2_report.md` 证据分级口径保持一致。
8. **低优先级 #9**：固化 `data/v2/p0/fewshot_exemplars.json` 期望 SHA256 并在单测与评测脚本中严格校验。
9. **低优先级 #10**：在 `src/toolfit/natgen_ortho_v3.py` 增加未舍入 `_cramers_v_exact` 并以 `abs(val) <= 1e-12` 做 fail-closed 断言（不改动 `position_study._cramers_v` 历史口径）。
