# ToolFit `v2.1 → v3.0` 研究与工程规划方案（修订版）

> **定位与执行节奏**：以已冻结并发布的 `v2.0.0`（纯 SFT 完整受控基线）与 `v2.1-M0`（真实人工签审 + 正交集 + 34 模型基线）为底座，实施完整 `v3.0` 路线，并**以 M2 可验证奖励后训练算法对照为研究重点**。推进顺序为：**M0 收尾 + M0.1 异常诊断 + 规划修订 → M1（因果机制）与 M2-Pilot（训练侧信号审计）→ 正式 GRPO/DPO 长时间训练前安排独立算法代码复核 → M2 正式主实验 → M3（真非 Qwen 跨家族复验）→ M4（全量复算与 `v3.0.0` 发布）**。
>
> 全程保留负向与无差异结果，**不预设强化学习优于 SFT，也不预设低秩因果方向必然存在**。

---

## 一、不可违背的冻结、证据分级与复现纪律

1. **严禁覆盖历史数据与预测**：`data/v1/`、`data/v2/`（含 `data/v2/p6/test_natgen_v2.jsonl` 与全部 56 个历史冻结文件）及全部历史 `runs/v1_*`、`runs/v2_*`、`runs/v3_m0_ortho/`、`data/v3/natgen_ortho_v3*` 保持只读不动；所有新运行按阶段写入独立目录（`runs/v3_m0_1_diag/`、`runs/v3_m1_*`、`runs/v3_m2_*`、`runs/v3_m3_*`）。
2. **严格区分三类证据（A / B / C）与盲测污染披露**：
   - **Class A**：冻结数据 + 冻结权重 + 确定性复算 + 事先预注册的非膨胀配对簇统计；
   - **Class B**：受控消融与训练过程诊断；
   - **Class C**：探索性诊断、事后拆解与跨基准开放假设。
   - **盲测诚实声明**：一旦在某测试集上开展探索性异常分析（如 M0.1 对 `natgen_ortho_v3`、`test_main`、`test_natgen_v2` 的逐题错因排查），后续文档严禁再将这些已被观察的测试集声称为“未观察的独立盲测集”。
3. **不删异常种子、不膨胀测试样本量**：
   - 保留全部预注册种子（严禁删除异常种子或事后挑最好模型）；
   - 跨种子对照必须先按测试组取多种子均值，再在原始互换块（`50` / `36` swap blocks）上做配对簇 Bootstrap；对小样本单元对照补充精确符号翻转检验与多重比较说明。
4. **隐私与开源卫生**：所有跟踪文件零绝对本地路径、零私有文档、零内部评审模型标识、零模型权重与缓存；每次合并前必须通过本地全量测试 + 模拟纯公开 CI 测试 + `recompute_all.py --verify`。

---

## 二、分阶段里程碑与粗略算力估算

| 阶段 | 状态 / 顺序 | 分支名 | 核心研究 / 工程目标 | 粗略 GPU 估算 | 核心交付物 |
|---|---|---|---|---:|---|
| **M0 (`v2.1`)** | **已完成**（待合并确认） | `feat/v2.1-m0-human-audit-ortho` | `test_natgen_v2` 真实人工签审 + 正交集 `natgen_ortho_v3` + 34 模型零重训基线 + fail-closed provenance | ~0.5 h | `data/v2/p6/human_review_log.json`、`data/v3/natgen_ortho_v3.jsonl`、`reports/v2_1_m0_execution_report.md` |
| **M0.1 (`v2.1-diag`)** | **立即执行**（零重训） | `feat/v2.1-m0-human-audit-ortho` | **`1.5B S-Mix-Balanced` 五种子（含 `seed2026` 58.33%）探索性异常诊断** | ~0.25 h | `scripts/run_v3_m0_1_seed_anomaly_diag.py`、`reports/v3_m0_1_anomaly_diagnosis.md`、`reports/results_v3_m0_1_diag_public.json` |
| **M1 (`v3.0-M1`)** | 阶段 2（零重训） | `feat/v3-m1-causal-subspace` | **位置捷径因果机制闭环**：全集/翻转/稳定正确分层、2×2 残差干预、子空间 vs 随机基线、组件替换 vs Path Patching | ~3–4 h | `src/toolfit/causal_subspace.py`、双向干预与退化率曲线、Path Patching 热力图 |
| **M2-Pilot (`v3.0-M2`)** | 阶段 3A（先验审计） | `feat/v3-m2-rlvr-grpo-dpo` | **训练侧 RLVR/DPO 信号审计 + 双适配器 `KL≈0` 合约验证 + 独立算法代码复核** | ~0.5–1 h | `src/toolfit/rlvr.py`、`tests/test_v3_m2_rlvr.py`、`docs/M2_ALGORITHM_ACCEPTANCE_PLAN.md`、M2-Pilot 诊断报告 |
| **M2 (`v3.0-M2`)** | 阶段 3B（**v3.0 重点**） | `feat/v3-m2-rlvr-grpo-dpo` | **`Original-SFT` 起点 `4×2=8` 完整对照矩阵 + `Balanced-SFT` 起点对照 + `seed2026` 后训练鲁棒性探索** | ~14–18 h | `{Continue-SFT, Offline DPO, GRPO-Binary, GRPO-Shaped} × {Original, Online-Balanced}` 完整算力与评测报告 |
| **M3 (`v3.0-M3`)** | 阶段 4 | `feat/v3-m3-cross-family-and-mixedid` | **真非 Qwen 模型家族跨架构复验 + `mixed_cn_en_id` 定向修复** | ~5–6 h | 非 Qwen 家族 4 配方位置捷径对照 + 10% 混合编号注入闭环 |
| **M4 (`v3.0-M4`)** | 阶段 5 | `feat/v3-m4-report-and-release` | 全量复算、`v3_report.md`、独立复核修订与 `v3.0.0` 发布 | ~0 h | 升级版公开快照、全自动表、矢量图集、`v3.0.0` 正式发布 |

---

## 三、各阶段详细设计、控制变量与 Pass Gate

### 阶段 M0（`v2.1`）：人工签审与正交集（已完成收尾）

- **已落地交付物**：
  1. **真实人工签审**：研究者 `fengqing` 完成 `test_natgen_v2` 全部 72 组人工签审（`62 approved / 10 flagged_minor / 0 flagged_ambiguous`，详见 `docs/natgen_v2_human_signoff_record.md`），落盘至独立文件 `data/v2/p6/human_review_log.json`（`review_status = "human_reviewed"`），冻结 `data/v2/p6/*` 零改动。
  2. **正交集 `data/v3/natgen_ortho_v3.jsonl`**：72 组 / 36 互换块 / 216 样本，14 项 Cramér's V <= `1e-12`（报告为 `0.0000`），0 泄漏 / 0 碰撞 / 100% 模拟执行，双 Tokenizer `713 / 752 <= 768`，并显式披露 `table_size × is_pos1` 残余结构（`V = 0.1571`）。
  3. **34 模型零重训基线与收尾加固**：全部 29 个 LoRA adapter 强校验 `adapter_model.safetensors` 实时 SHA256 与 `train_summary.json` 中 `adapter_sha256 / data_sha256 / seed`（缺失即 fail-closed 报错）；`3B Balanced size 4−3` 保留原始 Bootstrap（`+8.33 pp [+2.08, +14.58]`）并补充 4/12 非零单元全来自 `seed42`、双侧精确符号翻转 `p = 0.125` 与小样本/多重比较限制。

---

### 阶段 M0.1（`v2.1-diag`）：`1.5B S-Mix-Balanced` 五种子异常探索性诊断（零重训，**Class C**）

- **触发事实**：独立复核发现 `1.5B S-Mix-Balanced` 五种子（`17, 42, 73, 101, 2026`）在 `natgen_ortho_v3` 的整组通过数分别为 **`62, 65, 68, 63, 42 / 72`**。其中 `seed2026` 在 `dev` 为 `100%`、`test_main` 为 `85%`，在 `natgen_ortho_v3` 骤降至 `58.33%`（72 条缺参题：正确 `clarify` 44 条、编造调用 24 条且全部命中目标工具、格式非法 3 条、错误 `unavailable` 1 条；按目标工具位置通过率 `6/18, 15/20, 11/20, 9/10, 3/4`）。
- **七项强制诊断内容**（实现于 `scripts/run_v3_m0_1_seed_anomaly_diag.py`，**不启动任何新的正式模型训练**）：
  1. 五种子逐动作（`call / clarify / unavailable`）与逐位置（`pos_1..pos_5`）错误分解；
  2. 因子分解：位置槽位、语体（`phrasing_style`）、干扰数字（`has_distractor_nums`）、编号形态（`id_style`）与领域（`domain` / `seen vs unseen`）；
  3. **固定权重同题位置干预**：在 `table_size ∈ {3, 4, 5}` 工具表内部移动目标工具至全部可能槽位（共 `288` 组槽位 × 2 条件 = `576` 条），严格保持其余干扰工具相对顺序、用户请求与金标答案不变；
  4. 比较五种子的动作决策 margin（`seq / len_norm / first_tok_logit`）、同题位置翻转率（`always_pass / pos_flip / always_fail`）及 24 条编造调用的参数来源归类；
  5. 检查全部可追溯训练差异：`train_summary.json`、`train_steps.jsonl`（总 loss、action_loss、grad_norm 轨迹）、数据顺序/配置及 `adapter_model.safetensors` 权重范数与跨种子余弦相似度；
  6. **保留全部 5 个种子**，严禁删除 `seed2026` 或挑选最好模型；
  7. 显式定性为 **Class C 探索性诊断**，并声明 `natgen_ortho_v3`（及被一并回看的 `test_main` / `test_natgen_v2`）此后不再作为未观察的独立盲测集声称。

---

### 阶段 M1（`v3.0-M1`）：因果子空间与组件级机制定位（修订版，零重训）

- **研究问题**：严格检验 `v2.0.0` 第 8.3 节降级为 **Class C** 的机制假设，**绝不预设低秩因果方向必然存在**。
- **六项强制修订规范**：
  1. **完整样本集合分层报告**：所有干预与探针指标必须分别报告：
     - **全体测试样本（All Test）**；
     - **位置翻转样本（Position-Flip）**（同题在 `pos_1` 失败但在 `pos_2` 正确）；
     - **稳定正确样本（Stably-Correct）**（同题在 `pos_1` 与 `pos_2` 均正确）；
     - **全位置失败样本（Always-Fail）**（必要时补充，确保样本划分完备无遗漏）。
     - 同步报告**恢复率（Recovery Rate）**、**退化率（Degradation Rate）**、**净收益（Net Gain）**与**决策 Margin**，避免仅在脆弱样本上评测造成选择偏差。
  2. **固定 Recipient 的完整 `2 × 2` 二因素残差干预对照**：
     - 统一固定 recipient 为 **`missing_arg(pos_1)`**，分别使用以下四种 donor：
       - **A**：`callable(pos_1)`；
       - **B**：`callable(pos_2)`；
       - **C**：`missing_arg(pos_1)`（同题模式下为恒等对照，跨样本模式下控制非位置/同条件残差替换）；
       - **D**：`missing_arg(pos_2)`。
     - 显式分解并报告**位置主效应**（$\frac{1}{2}[(m_B - m_A) + (m_D - m_C)]$）、**动作相关主效应**（$\frac{1}{2}[(m_C - m_A) + (m_D - m_B)]$）与**交互效应**（$(m_D - m_C) - (m_B - m_A)$）；
     - **同题干预（Paired）**与**跨样本干预（Cross-Sample，控制语义信息、工具集合与实体信息差异）**分别报告；
     - 另行开展**反向干预**（`missing_arg(pos_2) ← missing_arg(pos_1)`）与 **`callable` 副作用检查**（`callable(pos_1) ← {missing_arg(pos_1), missing_arg(pos_2), callable(pos_2)}`）。
  3. **四类子空间与方向严格区分**：全部仅在 `dev` 拟合、在 `test_main` 评测（严禁根据测试集结果反复调整方向与层选择），严格区分并排对比：
     - **均值差方向（Mean-Diff 1D）**：$\hat{v}_\ell = \bar{d}_\ell / \|\bar{d}_\ell\|_2$；
     - **中心化 PCA 第一主成分（Centered PCA PC1）**：对去均值后的差向量矩阵 $D_\ell - \mathbf{1}\bar{d}_\ell^\top$ 做 SVD，分离“偏移均值”与“方差主轴”；
     - **Rank-$k$ 子空间（$k \in \{1, 2, 4, 8, 16, 32\}$）**：分别报告未中心化与中心化子空间投影替换恢复曲线；
     - **同维度随机正交子空间基线**（多种子重复采样均值、标准差与区间）及 Dev 折半稳定性检验。
  4. **反向干预与正确样本退化率**：除正向恢复外，必须同步报告反向干预诱导的翻转率，以及正向/子空间/1D 方向干预施加到**稳定正确样本**和 **`callable` 样本**上引发的**误伤退化率（Degradation Rate）**与**净收益**。
  5. **严格区分“组件激活替换”与“真正的 Path Patching”**：
     - **组件激活替换（Component Activation Replacement）**：直接替换某层单个 Head（`o_proj` 前按头切片）或 MLP 的输出激活并让后续全网络自由传播（度量总因果效应 Total Effect）；
     - **真正 Path Patching（路径补丁）**：按 Wang et al. (2022) / Goldowsky-Dill et al. (2023) 规范，固定其余全部旁路为原始 clean 激活，分别度量 **Direct-to-Logits（`sender_l → Unembed`）** 与 **Sender → Receiver 1-hop（`sender_l → receiver_r → Unembed`）** 的直接路径效应。两类结果分表、分图报告，绝不混称。
  6. **异常种子补充探索与无预设假设**：
     - 将 M0.1 发现的 `1.5B S-Mix-Balanced seed2026` 作为独立探索对象，与其余 4 个 `Balanced` 种子完整对比层间决策 Margin 演化特征（不删异常种子、不事后挑种子、零新训练）；
     - 若低秩方向无法显著超越随机正交基线，或恢复主要源于通用动作偏好而非独立位置子空间，或单个 Head/MLP 路径效应高度分散，均作为有效科学结论如实记录。
- **Pass Gate**：
  - 单元测试验证 $k = d_{\text{model}}$ 时子空间补丁与完整残差替换数值误差 $< 10^{-5}$、2×2 分解恒等性以及 Path Patching 旁路冻结恒等性；
  - Dev 拟合与 Test 评测零样本重叠；
  - 产出机器可读公开快照 `reports/results_v3_m1_public.json`、自动渲染报告 `reports/v3_m1_report.md` 及确定性矢量图，复用冻结权重零重训。

---

### 阶段 M2（`v3.0-M2`，**当前暂缓，待明确指令后再启动**）：可验证奖励后训练（GRPO & Offline DPO vs. Continue-SFT）

> 详细数学定义、单元测试矩阵、M2-Pilot Go/No-Go 阈值与代码复核门禁见独立文档 **[docs/M2_ALGORITHM_ACCEPTANCE_PLAN.md](M2_ALGORITHM_ACCEPTANCE_PLAN.md)**。

- **七项强制算法与实验规范**：
  1. **Reference Policy 合约（双适配器共享冻结基座）**：
     - 主实验的参考策略 $\pi_{\text{ref}}$ **必须为冻结的初始 SFT 模型**，**严禁未经验证直接使用 `model.disable_adapter()` 将原始 Base 模型当作 SFT 后训练的参考策略**；
     - 采用**共享同一份冻结基座权重 + 冻结 Reference Adapter（`ref`，`requires_grad=False`）+ 可训练 Policy Adapter（`policy`，从初始 SFT 权重深拷贝初始化）**的零冗余显存架构；
     - 训练启动前强制断言：初始 `policy` 与 `ref` 在同批输入上 logits 绝对最大差 `< 1e-5` 且初始token级 `KL ≈ 0`（`< 1e-6`）。
  2. **三策略分离与核心数学核验**：
     - 严格区分**当前策略 $\pi_\theta$**、**rollout 旧策略 $\pi_{\theta_{\text{old}}}$** 与**参考策略 $\pi_{\text{ref}}$**；
     - 单测逐项验证：GRPO 重要性比率 $\rho_{i,t} = \exp(\log \pi_\theta - \log \pi_{\theta_{\text{old}}})$、PPO-clip 截断、非负低方差 KL 估计（Schulman `k3`：$\exp(\log \pi_{\text{ref}} - \log \pi_\theta) - (\log \pi_{\text{ref}} - \log \pi_\theta) - 1$）、严格生成区 token 掩码（prompt/padding 掩码全 0）、梯度累积等价性及**零奖励方差组安全分支**（$\text{std}(r) = 0 \Rightarrow \hat{A}_i = 0$，不产生 NaN/Inf）。
  3. **正式训练前强制执行 M2-Pilot（训练侧信号与吞吐审计）**：
     - 在训练侧冻结 prompt 池上运行轻量 rollout 采样与奖励审计，测量并报告：
       - `Reward Mean`、`Reward Std`；
       - `Non-zero Advantage Group Rate`（有效梯度组占比）；
       - `All-Correct Group Rate` 与 `All-Wrong Group Rate`；
       - `Unique Completion Rate`（去重率，监测解码坍塌）；
       - `Offline DPO` 有效偏好对比例（至少采出一条严格错解可与金标配对的 prompt 占比）；
       - 实测吞吐（generated tokens/s、step 时间）与峰值显存（RTX 4070 12GB）。
     - 依据实测有效梯度组比例与吞吐评估正式训练可行性，并在启动长程训练前完成**独立算法代码复核**。
  4. **DPO 命名严格性**：
     - 从初始 SFT 策略一次性采样负样本、构造固定偏好集后离线训练，统一命名为 **Offline DPO**；
     - 仅当训练过程中周期性使用更新后策略重新采样构造新偏好对时，才允许称为迭代或在线偏好优化（Iterative / Online DPO）。
  5. **`Original-SFT` 起点完整 `4 × 2 = 8` 受控对照矩阵**（核心目标：严格分离**算法贡献**、**数据排列增强贡献**与**交互作用**）：

     | 后训练算法 \ 工具表排列策略 | 原始有偏排列（`Original`，保持 `[0,60,0,60]`） | 在线均衡排列（`Online-Balanced`，同请求池在线随机均匀置乱工具槽位） |
     |---|---|---|
     | **Continue-SFT**（继续标准监督微调） | `Continue-SFT × Original` | `Continue-SFT × Online-Balanced` |
     | **Offline DPO**（一次性采样固定负样本） | `Offline-DPO × Original` | `Offline-DPO × Online-Balanced` |
     | **GRPO-Binary**（主奖励：6 层全过 = 1，否则 = 0） | `GRPO-Binary × Original` | `GRPO-Binary × Online-Balanced` |
     | **GRPO-Shaped**（分动作稠密奖励消融） | `GRPO-Shaped × Original` | `GRPO-Shaped × Online-Balanced` |

     - 全部 8 个单元严格匹配训练起点（冻结 `Original-SFT` 同种子权重）、训练请求池与排列策略；
     - 全程分别记录并公开对照 6 项预算与信号指标：**生成 token 数（`generated_tokens`）**、**参与反向传播的训练 token 数（`trained_tokens`）**、**参数更新步数（`update_steps`）**、**有效奖励组数（`nonzero_adv_groups`）**、**GPU 实际耗时（`gpu_seconds`）** 与 **峰值显存（`peak_vram_mb`）**。
     - 同步保留 `Balanced-SFT` 起点对照（验证干净起点上 RL/DPO vs Continue-SFT 是否带来额外收益或损害格式稳定性）。
  6. **奖励函数设计纪律（`R_binary` 主实验 + 分动作 `R_shaped`）**：
     - **`R_binary` 作为主实验奖励**：6 层严格判分 + `mock_runtime` 全过得 `1.0`，否则 `0.0`；
     - **`R_shaped` 必须按动作类型分别定义**（详见 `docs/M2_ALGORITHM_ACCEPTANCE_PLAN.md`），数学上严格保证：`call`、`clarify`、`unavailable` 三类动作严格正确时均可获得 `1.0`，且**任何错误答案（含格式非法、错动作、错工具/字段、错参数值、编造调用或执行失败）严格 `< 1.0`**（最高封顶 `0.70`），彻底杜绝通过错误答案拿满分的 Reward Hacking。
  7. **预冻结主实验种子 + `seed2026` 独立后训练鲁棒性探索**：
     - 正式主实验种子在开跑前冻结（如匹配 `[17, 42, 73]`）并全程保持匹配，严禁事后挑选种子；
     - 将 M0.1 发现的异常种子 **`seed2026`**（`1.5B S-Mix-Balanced`）纳入**独立的后训练鲁棒性探索实验**，检验 Offline DPO / GRPO 能否修复其缺参编造脆弱性，并单独汇报结果、绝不混入主实验均值或替换主实验种子。

---

### 阶段 M3（`v3.0-M3`）：真非 Qwen 跨模型家族复验 + 混合编号定向修复

1. **Exp 3A — 真非 Qwen 模型家族位置捷径复验（~4–5h GPU）**：
   - 优先选择**真正的非 Qwen 架构家族**开源指令模型（如 `InternLM2.5-1.8B-Chat`、`Llama-3.2-3B-Instruct` 或 `Gemma-2-2B-it`，不选用同属 Qwen 家族的衍生模型）；
   - 具体选型依据三项客观工程门禁确定：① 12GB 显存 BF16 LoRA 5 步压测通过；② 中文指令与 JSON 协议基础分词/模板可用性核验；③ 权重获取与本地离线复现条件。
   - 运行核心 4 配方（`S-Mix-Original`、`S-Mix-PosOnly`、`S-Mix-Balanced`、`Reverse-Bias`，2 种子共 8 次训练），检验 `pos_1` 坍塌机制是否跨架构普适。
2. **Exp 3B — `mixed_cn_en_id` 前缀过切分最小干预验证（~1h GPU）**：
   - 构造 `data/v3/train_smix_balanced_mixedid10.jsonl`（保持 `360` 样本与 `[30,30,30,30]` 槽位不变，仅将 10% 训练实体替换为连字符中英混合编号），训练 2 种子，检验能否提升 `mixed_cn_en_id` 表现且不回退原有测试集。

---

### 阶段 M4（`v3.0-M4`）：全量复算、报告整合与独立复核

- 扩展 `scripts/recompute_all.py` 与公开快照/自动表生成器，输出可确定性重绘的矢量图集（M1 双向/子空间与 Path Patching 图、M2 `4×2` 矩阵与训练信号曲线、M3 跨家族对比）；
- 撰写 `reports/v3_report.md`（继续严格执行 **A / B / C 分层**、盲测污染诚实标注、全自动表与保留负向结果原则）；
- 完成后安排独立复核并逐项修订，通过本地全测、纯公开 CI 测试、全阶段复算、自动表与 Bootstrap 校验及 Git 隐私审计后发布 `v3.0.0`。
