# ToolFit `v2.1 → v3.0` 研究与工程规划方案

> **定位**：以已冻结并发布的 `v2.0.0`（纯 SFT 完整受控基线）为底座，采用**里程碑与 Pass Gate 驱动、不卡死日历工期**的推进方式（支持单卡 RTX 4070 12GB 24 小时连续自主运行；下文标注的 GPU 小时数仅为粗略算力参考，优先保证实验深度、对照严谨性与全量复验完整性）：
> - **`v2.1`（第一阶段，立即可执行）**：公开工程收口（GitHub Actions CI）、`test_natgen_v2` 真实人工签审记录、解除工具数 × 属性混杂的正交泛化集 `natgen_ortho_v3`。
> - **`v3.0`（后续阶段，待独立 Agent 审阅后启动）**：升级为 **“从 SFT 到可验证奖励后训练（RLVR/DPO）：中文工具调用中的位置捷径因果机制与鲁棒对齐研究”**，完整闭环 `v2.0.0` 遗留的 Class C 因果假设并引入现代后训练算法对照。

---

## 一、不可违背的冻结与复现纪律

1. **严禁覆盖历史数据与预测**：`data/v1/`、`data/v2/`（含 `data/v2/p6/test_natgen_v2.jsonl` 与全部 `manifest.json`）及全部历史 `runs/v1_*`、`runs/v2_*` 保持只读不动；所有新数据写入 `data/v3/`，新运行写入 `runs/v3_*`。
2. **严格区分三类证据（A / B / C）**：所有报告表格必须由机器可读快照自动渲染并受一致性单测保护；保留负向或无提升结果，严禁挑选种子或根据测试集反调超参。
3. **测试样本量不膨胀**：跨种子对照必须先按测试组取多种子均值，再在原始互换块（`50` / `36` swap blocks）上做配对簇 Bootstrap。
4. **隐私与开源卫生**：所有跟踪文件零绝对本地路径、零私有文档、零模型权重与缓存；每次合并前必须通过本地全量测试 + 独立无 `runs/` 导出归档测试。

---

## 二、分阶段里程碑与粗略算力估算

| 阶段 | 推进顺序 | 分支名 | 核心研究 / 工程目标 | 粗略 GPU 估算 | 核心交付物 |
|---|---|---|---|---:|---|
| **M0 (`v2.1`)** | 阶段 1 | `feat/v2.1-human-audit-and-ortho` | 补齐真实人工签审 + 正交无混杂新盲测 + CI 绿灯 | ~0.5 h | `data/v2/p6/human_review_log.json`、`data/v3/natgen_ortho_v3.jsonl`、冻结 `v2.0.0` 模型正交集基线 |
| **M1 (`v3.0-M1`)** | 阶段 2 | `feat/v3-m1-causal-subspace` | **P5 子空间与组件级因果机制闭环**（零重训） | ~2.5–3 h | 动作 vs 位置解耦对照、Dev→Test 低秩/1D 方向干预曲线、Head/MLP Path Patching 热力图 |
| **M2 (`v3.0-M2`)** | 阶段 3 | `feat/v3-m2-rlvr-grpo-dpo` | **可验证奖励后训练（GRPO & On-Policy DPO vs. SFT）** | ~12–16 h | 自研零冗余显存 GRPO/DPO 训练器、干净数据对齐对照、**有偏数据下 RL 是否放大/消除位置捷径** |
| **M3 (`v3.0-M3`)** | 阶段 4 | `feat/v3-m3-cross-family-and-mixedid` | **跨模型家族复验 + 混合编号定向修复** | ~5–6 h | 第二模型家族 4 配方位置捷径对照 + 10% 混合编号注入闭环 |
| **M4 (`v3.0-M4`)** | 阶段 5 | `feat/v3-m4-report-and-release` | 全量复算、`v3_report.md`、独立复核修订与发布 | ~0 h | 升级版公开快照、自动表、4 张新 SVG、`v3.0.0` 正式发布 |

> **算力与节奏说明**：上述 GPU 时长（合计约 20–26 小时）仅为单卡参考估算，不设硬性截止时间。支持 24 小时连续自主跑实验；若某阶段出现反常现象、负向结果或需要补跑稳健性对照，优先按科学需要扩展或复验，而非为赶工期跳过 Pass Gate。

---

## 三、各阶段详细设计、控制变量与 Pass Gate

### 阶段 M0（`v2.1`）：人工签审与正交泛化集

- **研究与工程问题**：
  1. 关闭 `v2.0.0` 中 `test_natgen_v2` 处于 `automated_audit_only_pending_human_review` 的审计缺口；
  2. 解除 `test_natgen_v2` 中 `table_size ∈ {3,4,5}` 与 `(domain, attribute)` 的确定性混杂（`block_idx % 3`），并单独隔离 `pure_cn_id / pure_ascii_id / mixed_cn_en_id` 三类编号边界。
- **具体实施**：
  1. **人工逐组签审**：由研究者逐组审阅 [docs/natgen_v2_full_review_packet.md](natgen_v2_full_review_packet.md) 全部 72 组，写入独立审计日志 `data/v2/p6/human_review_log.json`（含审阅结论、发现的歧义或瑕疵样本标注；**绝不修改已冻结的 `test_natgen_v2.jsonl`**）。
  2. **正交盲测集 `data/v3/natgen_ortho_v3.jsonl`（72 组 / 36 互换块 / 216 条）**：
     - 采用拉丁方/平衡正交分配，使每个领域内每个属性均等覆盖 `table_size = 3, 4, 5`；
     - 严格等分三种实体编号形态（纯中文、纯 ASCII 邻接中文、连字符中英混合），检验 `table_size` 效应与编号形态效应的独立贡献；
     - 冻结 `data/v3/manifest.json` 后，对现有 `v2.0.0` 核心冻结权重（`1.5B` 5 种子 + `3B` 2 种子 + 基座）做一次基线推理评测（约 0.5h GPU）。
- **Pass Gate**：
  - GitHub Actions CI 在纯公开环境下 100% 绿灯；
  - `natgen_ortho_v3` 通过 0 泄漏、0 碰撞、100% 模拟执行、`max_seq_len <= 768`，且 `table_size × attribute` 独立性检验（Cramér's V ≈ 0）通过；
  - `scripts/recompute_all.py --verify` 与 `v2.0.0` 全部 56 个历史冻结文件哈希保持 100% 一致。

---

### 阶段 M1（`v3.0-M1`）：因果子空间与组件级机制定位

- **研究问题**：直接检验 `v2.0.0` 第 8.3 节降级为 **Class C** 的三条未验证机制假设——(a) 跨样本补丁恢复 `102%` 究竟源于独立位置表征还是通用 `clarify` 动作偏好？(b) 捷径表征是否为低秩方向？(c) 是否存在少数关键 Attention Head / MLP 介导 `pos_1` 坍塌？
- **自变量 / 控制变量 / 对照组**：
  - 全部复用已冻结权重（`1.5B` `S-Mix-Original`、`PosOnly`、`Balanced`、`Reverse-Bias`，`seed17/42`；以及 `3B` `S-Mix-Original`、`Balanced`），**零重训**；
  - 严格实行 **Dev 拟合、Test 盲测**：所有均值差方向与 PCA 子空间只在 `dev_pos_1/2` 上估计，只在冻结 `test_main` 翻转样本上评测。
- **四组受控因果实验**：
  1. **Exp 1A（位置 vs. 动作偏好反向控制）**：将 **`callable` 的 `pos_2` 残差**（工具在 `pos_2`，但正确动作是 `call` 而非 `clarify`）补丁到 `missing_arg pos_1`：
     - 若显著推高 `clarify` margin → 支持存在独立于目标动作的位置信号；
     - 若推向 `call` → 证明先前 `102%` 主要由通用 `clarify` 动作偏好方向贡献。
  2. **Exp 1B（1D Steering Vector 与 Rank-$k$ 子空间干预）**：
     - 在 Dev 上计算 $v_\ell = \mathbb{E}[h_\ell(\text{pos}_2) - h_\ell(\text{pos}_1)]$ 及残差差矩阵的前 $k \in \{1, 2, 4, 8, 16\}$ 主成分正交基 $U_{\ell,k} \in \mathbb{R}^{d \times k}$；
     - 在 Test 上仅替换子空间投影：$h'_\ell = h_\ell(\text{pos}_1) + U_{\ell,k} U_{\ell,k}^\top (h_\ell(\text{pos}_2) - h_\ell(\text{pos}_1))$，绘制 **Rank-$k$ vs. Normalized Margin Restoration** 与 **Sign-Flip Recovery** 曲线，对照随机正交 Rank-$k$ 基线。
  3. **Exp 1C（Attention Head & MLP Path Patching，`L18–L26`）**：
     - 逐头补丁（`12 heads × 9 layers = 108 heads`）与逐层 MLP 输出补丁，绘制 `Layer × Head` 因果恢复热力图。
  4. **Exp 1D（跨尺度与反向偏差复验）**：
     - 在 `Reverse-Bias` 与 `3B S-Mix-Original` 上复跑 1D 方向探针，检验 `3B` 的 `-2.12` logits 潜伏侵蚀是否集中在相同相对深度（`70%–85%` 层）。
- **Pass Gate**：
  - 单元测试验证数学恒等性：当 $k = d_{\text{model}}$ 时，子空间补丁与完整残差替换误差 $< 10^{-5}$；
  - Dev 拟合与 Test 评测零样本重叠；
  - 无论低秩假设被证实还是证伪，均如实报告并生成可复算 SVG 图表。

---

### 阶段 M2（`v3.0-M2`）：可验证奖励后训练（GRPO & On-Policy DPO vs. SFT）

- **研究动机**：ToolFit 的 6 层严格判分器 + 确定性 `mock_runtime` 天然构成**零噪声、可验证的确定性 Reward Oracle（RLVR）**，非常适合在单卡 12GB 上开展严谨的后训练算法对照。
- **核心数学目标与零冗余显存实现（`src/toolfit/rlvr.py`）**：
  - **显存控制（RTX 4070 12GB `< 7.5 GiB`）**：在 `Qwen2.5-1.5B-Instruct` BF16 LoRA 上，通过 PEFT `model.disable_adapter()` 复用同一份基座权重前向计算参考策略 $\pi_{\text{ref}}$ logits（无需加载第二份基座模型），组采样大小 $G=8$、`max_new_tokens=64`、开启 Gradient Checkpointing。
  - **GRPO 目标函数**（对每个 prompt $x$ 采样一组输出 $\{o_1,\dots,o_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)$）：
    $$\hat{A}_i = \frac{r_i - \text{mean}(\{r_j\})}{\text{std}(\{r_j\}) + \varepsilon} \quad (\text{若组内全相等则 } \hat{A}_i = 0)$$
    $$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \min\left(\rho_{i,t}\hat{A}_i, \text{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i\right) - \beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})\right]$$
  - **两种可验证奖励对照（严防 Reward Hacking）**：
    - `R_binary`：6 层严格全过为 `1.0`，否则 `0.0`；
    - `R_shaped`：格式不合法直接 `0.0`；格式合法 `+0.1`、动作正确 `+0.3`、工具/字段正确 `+0.3`、参数值与模拟执行全对 `+0.3`（满分 `1.0`）。
  - **On-Policy DPO 对照**：从初始 SFT 策略在训练 prompt 上采样真实错误输出作为 `rejected`（覆盖真实编造与过度拒绝），与标准金标 `chosen` 配对训练标准 DPO 损失。
- **三组受控实验**：
  1. **Exp 2A — 干净 SFT 起点上的 GRPO vs. DPO vs. 继续 SFT（`1.5B`）**：
     - 起点：`S-Mix-Balanced` SFT；先在 Dev 上筛选极少量超参（$\beta \in \{0.02, 0.05\}$、LR），冻结后在 3 种子 `[17, 42, 73]` 正式评测 `test_main`、`hard_distractor`、`test_natgen_v2`、`natgen_ortho_v3`。
  2. **Exp 2B — 核心算法研究问题：RLVR 面对位置捷径会放大还是消除偏差？**
     - 起点：坍塌的 `S-Mix-Original` SFT（`60%`），在相同优化步数下对比两套策略：
       - **路线 1 (`Orig-SFT + GRPO on biased prompts [0,60,0,60]`)**：检验在有偏提示分布上仅给 outcome reward，RL 是强化还是缓解捷径；
       - **路线 2 (`Orig-SFT + GRPO on online-shuffled tool tables`)**：**无需任何新人工答案标注**，仅对训练 prompt 的工具顺序做在线随机置乱 + 可验证奖励，检验纯 RLVR 能否把坍塌模型从 `60%` 救回 `~90%`！
  3. **Exp 2C — Base 1.5B Cold-Start RLVR 探索（单种子，~1.5h）**：
     - 直接从 `Base 1.5B`（`0%`）跑短程 GRPO，检验无 SFT 仅靠可验证奖励能否自行涌现 `clarify` 决策克制。
- **潜在混杂与监控指标**：
  - 逐步记录 `reward_mean / kl / entropy / clip_frac / format_valid / avg_resp_len / grad_norm`；
  - 区分“SFT 固定答案 token 监督”与“RL 在线探索采样算力”，绝不混淆训练预算口径。
- **Pass Gate**：
  - 单元测试验证 GRPO 优势归一化（含零方差安全分支）、PPO-clip、无偏 KL 估计、DPO 损失及梯度累积等价性；
  - 严格保留负向或无增益结果（若 RL 在干净数据上无显著提升或损害格式稳定性，如实报告）。

---

### 阶段 M3（`v3.0-M3`）：跨模型家族复验 + 混合编号定向修复

1. **Exp 3A — 跨模型家族位置捷径复验（~4–5h GPU）**：
   - 选用非 Qwen 家族的 1.5B–3B 开源指令模型（候选：`Llama-3.2-3B-Instruct` 或 `InternLM2.5-1.8B-Chat`，先做 5 步 BF16 显存与中文分词校验）；
   - 运行核心 4 配方（`S-Mix-Original`、`S-Mix-PosOnly`、`S-Mix-Balanced`、`Reverse-Bias`，2 种子共 8 次训练），直接检验 **`pos_1` 强烈坍塌而 `pos_3` 相对稳健** 是否跨架构普适。
2. **Exp 3B — `mixed_cn_en_id` 前缀过切分最小干预验证（~1h GPU）**：
   - 构造 `data/v3/train_smix_balanced_mixedid10.jsonl`（保持 `360` 样本与 `[30,30,30,30]` 槽位不变，仅将 10% 训练实体替换为连字符中英混合编号），训练 2 种子，检验能否显著提升 `mixed_cn_en_id`（`v2.0.0` 中 `3B Balanced` 为 `58.82%`）且不回退 `test_main` 原有表现。

---

### 阶段 M4（`v3.0-M4`）：全量复算、报告整合与独立复核

- 扩展 `scripts/recompute_all.py` 与公开快照/自动表生成器（新增 4 张可确定性重绘矢量图：Rank-$k$ 曲线、Head Path Patching 热力图、GRPO/DPO vs SFT 曲线、跨家族对比）；
- 撰写 `reports/v3_report.md`（继续严格执行 **A / B / C 分层**、匹配种子口径与全自动表生成）；
- 完成后预留独立外部 Agent 复核与发布前修订环节，通过全部 5 项验收门禁（本地全测、干净导出归档测试、全阶段复算、自动表与 Bootstrap 校验、Git 历史隐私审计）后发布 `v3.0.0`。

---

## 四、启动前待确认的 3 个决策开关

1. **范围取舍**：执行完整 `M0 + M1 + M2 + M3 + M4`（全量 `v3.0`），还是先聚焦 `M0 + M1（因果机制）+ M2（GRPO/DPO）`？
2. **M3 第二模型家族**：偏好 `Llama-3.2-3B-Instruct`（国际主流架构对照）还是 `InternLM2.5-1.8B-Chat` / `Qwen3-1.7B`？
3. **M2 奖励优先级**：同时对照 `R_binary` 与 `R_shaped`，还是优先聚焦 `R_binary`（最纯粹的 RLVR）+ `R_shaped` 小规模消融？
