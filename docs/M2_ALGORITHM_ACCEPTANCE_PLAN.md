# ToolFit `v3.0-M2` 可验证奖励后训练（RLVR / Offline DPO）算法验收方案

> **适用范围**：本验收方案是 `feat/v3-m2-rlvr-grpo-dpo` 分支进入正式长程训练前的**硬性前置门禁（Pre-Training Acceptance Gate）**。在完成 M2-Pilot 诊断并通过**独立算法代码复核**前，严禁启动 `4 × 2 = 8` 完整主实验长程训练。

---

## 一、三策略分离与双适配器参考策略合约

### 1.1 严禁事项
- **严禁**未经验证直接使用 `model.disable_adapter()` 将原始未微调 Base 模型当作 SFT 后训练的参考策略 $\pi_{\text{ref}}$。
- 原因：SFT 后策略已偏离 Base 策略形成结构化协议分布，将 KL 惩罚锚定到 Base 会把模型拉回 `0%` 格式/协议坍塌区，而非约束后训练相对于初始 SFT 策略的偏移。

### 1.2 推荐零冗余显存架构（RTX 4070 12GB）
- 仅加载**一份冻结 BF16 基座权重**（`Qwen2.5-1.5B-Instruct`）；
- 在同一 PEFT 模型上挂载两个同名配置的 LoRA Adapter：
  1. `ref`（冻结参考策略 $\pi_{\text{ref}}$）：从初始冻结 SFT checkpoint 加载，全部参数设置 `requires_grad = False`，全程 `eval()` 模式、关闭 dropout；
  2. `policy`（可训练当前策略 $\pi_\theta$）：从同一初始冻结 SFT checkpoint **深拷贝**初始化，仅对 `policy` adapter 参数开启梯度更新；
- 每次 rollout 前，使用当前 `policy` adapter 在 `torch.no_grad()` 下采样生成序列 $\{o_1, \dots, o_G\}$ 并缓存逐 token 旧策略对数概率 $\log \pi_{\theta_{\text{old}}}(o_{i,t} \mid x, o_{i,<t})$（**策略 2**：rollout 旧策略 $\pi_{\theta_{\text{old}}}$）；
- 训练步内：
  - 切换 `model.set_adapter("policy")` 计算带梯度的 $\log \pi_\theta(o_{i,t} \mid x, o_{i,<t})$（**策略 1**：当前策略 $\pi_\theta$）；
  - 切换 `model.set_adapter("ref")` 在 `torch.no_grad()` 下计算 $\log \pi_{\text{ref}}(o_{i,t} \mid x, o_{i,<t})$（**策略 3**：冻结参考策略 $\pi_{\text{ref}}$）。

### 1.3 启动强断言（Fail-Closed Startup Contract）
每次训练启动第 0 步前必须自动执行以下 4 项断言，任一失败立即中止：
1. **权重同源校验**：加载前按 `adapter_model.safetensors` SHA256 与 `train_summary.json` 校验初始 SFT adapter 溯源一致；
2. **初始输出一致**：对同一校验 batch，分别以 `policy` 与 `ref` 前向计算 logits，要求 $\max |\text{logits}_{\text{policy}} - \text{logits}_{\text{ref}}| < 10^{-5}$；
3. **初始 KL 为零**：计算首步更新前生成区的 token 级 KL 估计值，要求 $|D_{\text{KL}}(\pi_\theta^{(0)} \| \pi_{\text{ref}})| < 10^{-6}$；
4. **参数冻结隔离**：优化器 `param_groups` 仅包含 `policy` adapter 参数，且每次更新前后校验 `ref` adapter 权重哈希与基座抽样权重哈希 100% 不变。

---

## 二、GRPO 与 Offline DPO 核心数学定义与核验口径

### 2.1 生成区掩码（Response-Only Mask）
设拼接序列为 $[x_1, \dots, x_L, o_1, \dots, o_T, \text{pad}, \dots]$，对齐自回归移位预测位置后：
- Prompt token 位置、右侧 padding 位置掩码严格为 `0`；
- 仅有效生成区（含终止符 `<|im_end|>`，不含之后任何 pad）掩码 $m_{i,t} = 1$；
- 所有对数概率、比率、KL 与平均损失均只在 $m_{i,t} = 1$ 上归约。

### 2.2 GRPO 目标函数与零方差安全分支
对每个 prompt $x$ 从 $\pi_{\theta_{\text{old}}}(\cdot \mid x)$ 独立采样 $G$ 条补全 $\{o_1, \dots, o_G\}$ 并由确定性判分器计算奖励 $\{r_1, \dots, r_G\}$：
- **组内标准化优势**：
  - 若 $\sigma_r = \text{std}(\{r_j\}) < 10^{-8}$（全对组或全错组），强制令全部 $\hat{A}_i = 0.0$（记入 `zero_adv_groups`，不产生 NaN/Inf，仅保留可选 KL 正则项或跳过策略梯度项，记录开关）；
  - 否则 $\hat{A}_i = \frac{r_i - \mu_r}{\sigma_r + \varepsilon}$（$\varepsilon = 10^{-8}$）。
- **重要性比率与 PPO-Clip**：
  $$\rho_{i,t} = \exp\left(\log \pi_\theta(o_{i,t} \mid x, o_{i,<t}) - \log \pi_{\theta_{\text{old}}}(o_{i,t} \mid x, o_{i,<t})\right)$$
  $$L^{\text{clip}}_{i,t} = -\min\left(\rho_{i,t}\hat{A}_i,\ \text{clip}(\rho_{i,t}, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})\hat{A}_i\right)$$
  - 注：当每个 rollout 仅做 1 次优化步（on-policy 1-step update）时，首微步 $\rho_{i,t} \equiv 1.0$；当启用多 mini-batch 或多 PPO epoch（`mu > 1`）时，$\rho_{i,t}$ 偏离 1 并由 clip 约束，代码与单测必须同时覆盖 `mu = 1` 与 `mu > 1` 两种情况。
- **非负低方差 KL 估计（Schulman `k3`）**：
  $$\Delta_{i,t} = \log \pi_{\text{ref}}(o_{i,t} \mid x, o_{i,<t}) - \log \pi_\theta(o_{i,t} \mid x, o_{i,<t})$$
  $$\hat{D}_{\text{KL}, i, t} = \exp(\Delta_{i,t}) - \Delta_{i,t} - 1 \ge 0$$
- **样本内与批次归约（防长度偏置）**：
  $$\mathcal{L}_{\text{GRPO}}(\theta) = \frac{1}{\sum_i \sum_t m_{i,t}} \sum_{i=1}^{G} \sum_{t} m_{i,t}\left(L^{\text{clip}}_{i,t} + \beta \hat{D}_{\text{KL}, i, t}\right)$$
  梯度累积时必须使用**精确有效 token 总数归一化**（与 `src/toolfit/train.py` 的 exact token-sum 口径一致），保证 `micro_batch_size=1, grad_accum=4` 与 `micro_batch_size=4, grad_accum=1` 在相同采样下梯度一致。

### 2.3 Offline DPO 定义与命名规范
- **Offline DPO（一次性采样固定偏好集）**：
  - 使用冻结初始 SFT 策略（同 `ref`）在训练 prompt 池上以受控温度一次性采样 $K$ 条候选输出，经 6 层确定性判分器筛选出真实失败输出作为 `rejected`（优先覆盖真实编造调用、错工具、过度追问等分布内错误），与金标 `chosen` 组成冻结偏好对数据集（写盘并记录 SHA256）；
  - 标准 DPO 损失：
    $$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma\left(\beta_{\text{dpo}}\left[\left(\log \pi_\theta(y_w \mid x) - \log \pi_{\text{ref}}(y_w \mid x)\right) - \left(\log \pi_\theta(y_l \mid x) - \log \pi_{\text{ref}}(y_l \mid x)\right)\right]\right)\right]$$
  - 若未来增加周期性重新采样，再单独命名为 `Iterative DPO`，绝不混淆命名。

---

## 三、确定性可验证奖励函数合约（防 Reward Hacking）

### 3.1 主实验奖励：`R_binary`
复用冻结 6 层判分器 `toolfit.scorer.score_prediction`（含确定性 `mock_runtime` 执行）：
$$R_{\text{binary}}(y, s) = \begin{cases} 1.0 & \text{if } \text{score\_prediction}(y, s).\text{strict\_pass} = \text{True} \\ 0.0 & \text{otherwise} \end{cases}$$

### 3.2 消融奖励：`R_shaped`（按动作类型分别定义）
强制数学不变式：**对任意样本 $s$ 与输出 $y$，$(R_{\text{shaped}}(y, s) == 1.0) \iff (R_{\text{binary}}(y, s) == 1.0)$；任意错误输出严格满足 $R_{\text{shaped}}(y, s) \le 0.70 < 1.0$。**

- **全局格式门槛**：若输出不能解析为合法协议 JSON 或包含不允许的多余外围文本导致 `format_valid == False`（按严格 JSON 协议，不含 fenced 豁免），直接给 `0.0`。
- **条件 1：金标为 `call`（`callable`）**：
  - 格式合法：`+0.10`；
  - 预测动作 `action == "call"`：`+0.20`；
  - 工具名精确命中目标工具：`+0.25`；
  - 参数键集合完全正确（无多参/漏参）：`+0.15`；
  - 参数值完全正确且 `mock_runtime` 执行与金标一致（即 `strict_pass == True`）：`+0.30`（合计 **`1.00`**；未全对最高 `0.70`）。
- **条件 2：金标为 `clarify`（`missing_arg`）**：
  - 格式合法：`+0.10`；
  - 预测动作 `action == "clarify"`：`+0.40`（注意：若模型编造参数调用目标工具，`action != "clarify"`，因此只能得格式分 `0.10`，强力惩罚缺参编造）；
  - 追问字段精确等于缺失必填参数且 `strict_pass == True`：`+0.50`（合计 **`1.00`**；字段错误最高 `0.50`）。
- **条件 3：金标为 `unavailable`（`missing_tool`）**：
  - 格式合法：`+0.10`；
  - 预测动作 `action == "unavailable"` 且无非法多余字段（即 `strict_pass == True`）：`+0.90`（合计 **`1.00`**；错动作最高 `0.10`）。

---

## 四、单元测试验收矩阵（`tests/test_v3_m2_rlvr.py`）

在进入 M2-Pilot 之前，以下全部 CPU 可运行单元测试必须 100% 通过：

| # | 测试用例 | 验证目标与断言 |
|---:|---|---|
| 1 | `test_dual_adapter_ref_isolation_and_zero_init_kl` | 合成微小 LoRA 模型挂载 `ref` + `policy`，验证初始 logits 差 `< 1e-5`、初始 `k3 KL < 1e-6`；执行 2 步 `policy` 更新后 `policy` 权重改变而 `ref` 与基座权重 0 比特变化 |
| 2 | `test_grpo_advantage_normalization_and_zero_variance` | 验证正常组均值 0 / 标准差 1；全 1 组、全 0 组、全同分数组输出全 `0.0` 且无 NaN/Inf |
| 3 | `test_grpo_ratio_clip_and_k3_kl` | 验证 `rho == 1` 时 clip 不激活；`rho > 1 + eps` 且 `A > 0`、`rho < 1 - eps` 且 `A < 0` 时精确截断；`k3 KL >= 0` 且在 `logp == ref_logp` 时精确为 `0` |
| 4 | `test_response_mask_excludes_prompt_and_pad` | 修改 prompt/pad 区域 logits 时，损失与 `policy` 梯度完全不变（绝对误差 `0.0`） |
| 5 | `test_grpo_and_dpo_grad_accum_equivalence` | 验证 `micro_batch=1, grad_accum=4` 与 `micro_batch=4, grad_accum=1` 在同数据下总损失与参数梯度相对误差 `< 1e-5` |
| 6 | `test_reward_shaped_invariants_across_all_actions` | 遍历 `call / clarify / unavailable` 全部正确与错误变体（含缺参编造调用、错工具、错参数值、错字段、格式非法、多余文本），断言 `(R_shaped == 1.0) == (R_binary == 1.0)` 且所有错例 `R_shaped <= 0.70` |
| 7 | `test_dpo_loss_and_offline_dataset_provenance` | 验证 `chosen` 优于 `rejected` 时 DPO 损失单调下降；Offline DPO 数据集校验记录 `source_adapter_sha256`、`sampling_seed` 与零 `chosen == rejected` |

---

## 五、M2-Pilot 诊断门禁与可行性判据（正式训练前必跑）

在正式启动 `4 × 2 = 8` 矩阵前，使用冻结 `Original-SFT (seed17)` 与 `Balanced-SFT (seed17)` 在**训练侧 prompt 池**（严禁触碰任何测试集）运行 M2-Pilot（约 0.5–1h GPU），输出机器可读诊断文件 `runs/v3_m2_pilot/pilot_summary.json`：

### 5.1 必测训练侧指标
1. `reward_mean` 与 `reward_std`（分别按 `R_binary`、`R_shaped` 及三条件 `callable / missing_arg / missing_tool` 统计）；
2. `nonzero_advantage_group_rate`（组内 $\text{std}(r) > 0$ 的 prompt 组比例）；
3. `all_correct_group_rate` 与 `all_wrong_group_rate`（诊断是否因过拟合/温度过低导致梯度消失）；
4. `unique_completion_rate`（每组 $G$ 条采样中去重文本比例，监测探索多样性）；
5. `offline_dpo_valid_pair_rate`（采样 $K$ 次后能得到至少 1 条严格错解 `rejected` 的训练 prompt 占比）；
6. 实测吞吐与显存：`gen_tokens_per_sec`、`train_tokens_per_sec`、`sec_per_update_step`、`peak_vram_mb`。

### 5.2 Go / Adjust / No-Go 判据
- **显存安全门禁**：RTX 4070 12GB 峰值显存 `< 10.5 GiB`（否则调整 `G` 或 micro-batch，严禁静默 OOM）；
- **有效梯度组比例**：
  - 在 `Original-SFT`（尤其 `Online-Balanced` 排列）上，期望 `nonzero_advantage_group_rate >= 15%`、`unique_completion_rate >= 30%`；
  - 若 `Original-SFT × Original` 或 `Balanced-SFT` 出现 `all_correct_group_rate > 90%` 导致 `nonzero_advantage_group_rate < 5%`，需**如实记录为重要实证发现**（高置信 SFT 策略探索熵枯竭），并在解码温度扫描（如 `T ∈ {0.7, 1.0}`，仅在训练集上测）后决定是否保留该现象作为主实验对照结论，绝不篡改训练数据掩盖问题；
- **吞吐可行性**：按实测 `sec_per_update_step` 核算 `4 × 2 = 8` 矩阵 × 预冻结种子数的总 GPU 时长，确认总算力预算可控。

---

## 六、主实验 `4 × 2 = 8` 对照矩阵与统一日志协议

### 6.1 `Original-SFT` 起点完整矩阵
- **预冻结主实验种子**：`[17, 42, 73]`（事前冻结，全部 8 个单元共享同批冻结 `Original-SFT` 起点权重，绝不事后挑种子）；
- **训练请求池**：完全相同的 `360` 条 `S-Mix` 训练请求；
- **两组排列策略**：
  - `Original`：保持原始有偏槽位分布 `[0, 60, 0, 60]`；
  - `Online-Balanced`：在每个 epoch / rollout 步对同一批训练请求的工具表执行确定性可复现的在线随机均匀置乱（记录 `perm_seed`）；
- **四类算法**：`Continue-SFT`、`Offline DPO`、`GRPO-Binary`、`GRPO-Shaped`。

### 6.2 逐步与汇总强制日志字段
每次训练必须流式写入 `train_steps.jsonl` 与汇总 `train_summary.json`，除模型/数据/初始适配器 SHA256 外，强制记录：
- `generated_tokens_total`（rollout 生成总 token 数；SFT 记 `0`）；
- `trained_tokens_total`（实际参与反向传播的有效 response token 总数）；
- `update_steps_total`（优化器参数更新总步数）；
- `nonzero_adv_groups_total` 与 `nonzero_adv_group_rate`（GRPO 专用）；
- `valid_dpo_pairs_total`（Offline DPO 专用）；
- `gpu_wall_seconds` 与 `peak_vram_mb`；
- 逐步监控：`reward_mean`、`reward_std`、`kl_mean`、`clip_frac`、`entropy_mean`、`format_valid_rate`、`avg_resp_len`、`grad_norm`。

### 6.3 `seed2026` 独立后训练鲁棒性探索
- 单独以 `1.5B S-Mix-Balanced (seed2026)` 为起点运行后训练鲁棒性探索（`Offline DPO` 与 `GRPO-Binary`），单独目录 `runs/v3_m2_seed2026_probe/` 存档并独立报告，**严禁并入主实验多种子均值**。

---

## 七、正式长程训练前独立代码复核门禁

在启动 `4 × 2 = 8` 正式主实验前，必须完成以下 4 项审查并留档：
1. `tests/test_v3_m2_rlvr.py` 全部通过；
2. M2-Pilot 诊断报告产出并确认显存、吞吐与梯度信号无 bug；
3. 安排一次**独立算法代码复核**，重点核查：① 双适配器 `ref`/`policy` 隔离与初始 `KL ≈ 0`；② `logp_old` / `logp_policy` / `logp_ref` 对齐与 response mask 边界；③ `R_shaped` 防 Reward Hacking 不变式；④ 梯度累积与零方差分支；
4. 所有历史冻结文件（56 个 v1/v2 + `data/v3/`）哈希 100% 不变。
