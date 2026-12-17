# 代码审查修复记录（2026-12-16）

> **致后续协作者（含其他 AI agent）**：本文件记录 2026-12-16 全项目代码审查后实施的全部修复及二次复核修订。
> 所有修复均已通过测试套件（离线/无本地 HF 缓存环境 `pytest`：76 passed / 15 skipped / 0 failed；完整本机缓存环境 91 passed / 0 skipped）、
> 公开快照校验（`build_v2_public_artifacts.py --verify-report --verify-bootstraps`）与
> 图表确定性再生成校验。**已核实：全部修复对现有冻结数据与已发布数字零影响**
> （v1/v2 所有预测文件中不存在围栏输出与非空 error 行，故评分口径修复不改变任何历史评分结果；
> `reports/results_v2_public.json` 未被改动）。修改代码前请先阅读本文件与"有意保留"一节。

---

## 一、已修复问题清单

### 🔴 高优先级

#### 1. P6 阶段静默吞掉推理失败（`scripts/run_v2_p6_multiseed_and_natgen.py`）
- **问题**：`run_inference` 对 batch 异常只写 `{"raw_output": null, "error": ...}` 行且不抛出；P6 全脚本
  0 处检查 `error` 字段；重跑时仅查文件存在即跳过。一旦某次评估中途 OOM，失败 batch 会被静默计为
  "模型答错"且永远无法通过重跑修复，一致性测试因从同一份文件复算而照样通过。
- **修复**：
  - 新增 `_find_error_rows` / `_validate_pred_file`：预测文件含 error 行或与样本集不对齐时抛出明确异常；
  - `_load_and_score` 读文件前先检查 error 行，有则拒绝评分；
  - `_run_eval_splits` / `_run_6shot_natgen` 的"文件已存在即跳过"路径改为先校验完整性，坏文件自动进入
    重跑队列（自愈 + 打印 `[RE-RUN]` 警告）；
  - 新增 `_run_inference_validated`：推理后检查 error 行，失败先以 `batch_size=4` 重试一次（对齐 P3 的
    `_infer_with_oom_fallback`），仍失败则抛出非零退出异常；6-shot 路径推理后同样强制检查。

#### 2. 图 5(B) 曲线画出图框（`scripts/generate_v2_figures.py`）
- **问题**：panel (B) y 轴硬编码 `-10..115%`，但快照中 `random_norm_matched_control` 最低 `-31.99%`；
  `_map_y` 无 clamp、SVG 无 clip-path，曲线穿过刻度标签与轴标题。
- **修复**：y 轴下界改为数据驱动（`y_min_b = min(-10, 向下取整到 5 的倍数再减 5)`），当前数据下为 `-40%`，并动态补齐负半轴 25% 步长刻度（`-25%`）。
  已重新生成全部 6 张 SVG，**仅 `fig5_mechanistic_logit_lens_and_patching.svg` 发生变化**，其余 5 张字节不变。

### 🟠 中优先级

#### 3. 行为诊断标志漏计围栏输出（`src/toolfit/scorer.py`）
- **问题**：`over_clarify` / `fabricated_arg_call` / `wrong_tool_call` 全部要求 `strict_parsed.ok`，
  而 strict 模式对任何 ``` 围栏输出判格式失败，导致语义上成立的诊断被系统性漏计。
- **修复**：三个诊断标志改用围栏剥离解析结果 `diag_parsed`（与 `fence_stripped_pass` 口径一致）。
  对无围栏输出 `diag_parsed == strict_parsed`，**已核实全部历史预测无围栏输出，历史数字不变**。

#### 4. 不完整记录静默缩小分母（`src/toolfit/scorer.py` + `src/toolfit/stats.py`）
- **问题**：`summarize_scores` 对缺条件的组静默排除出分母、重复 (group, condition) 记录静默覆盖；
  `group_pass_map` 静默丢弃不完整组后让 bootstrap 抛 KeyError。两处失败模式不一致且前者无声。
- **修复**：两处均改为 fail-closed——重复记录与不完整组一律抛出带明细的 `ValueError`。
  **输出 schema 刻意保持不变**（曾考虑新增 `complete_groups`/`incomplete_groups` 字段，但这会破坏
  全部冻结 run summary 的字节级复算一致性，已回退）。

#### 5. P6 训练复用只查文件存在（`scripts/run_v2_p6_multiseed_and_natgen.py`）
- **问题**：`adapter_dir.exists() and summary_path.exists()` 即 SKIP-TRAIN，不核对数据/种子，
  残留的错误 adapter 可静默进入公开快照（对比 P3 的 `_is_complete_train` 四项全查）。
- **修复**：复用前校验 `train_summary.json` 的 `data_sha256` 与 `seed` 是否与本次期望一致，不一致抛出
  `[PROVENANCE]` 异常拒绝复用；adapter 缺 `adapter_config.json` 同样拒绝；旧 summary 缺 provenance
  字段时打印 `[WARN]` 后放行（兼容历史产物）。

#### 6. 训练无中间 checkpoint / 崩溃即全丢（`src/toolfit/train.py`）
- **问题**：`train_lora_run` 只在全部 epoch 结束后保存 adapter，`train_steps.jsonl` 也最后才写；
  多种子扫描中途 OOM/断电全部丢失，连崩溃前 grad_norm 诊断都没有。
- **修复**：
  - `train_steps.jsonl` 改为通过 `with` 上下文管理器**每步即时写入并 flush**（中途 OOM/异常也能干净关闭句柄，文件内容与旧的末尾批量写完全一致）；
  - 非末轮 epoch 结束保存一次中间 adapter 到 `adapter/`，并将 `global_step`/`epoch_idx`/optimizer/scheduler
    状态存入 `last_checkpoint.pt` 供近似手动恢复（不含 RNG 状态；末轮由循环后最终保存统一落盘）；
  - 不影响 RNG 消耗与训练数值，历史复现性不变。

#### 7. `set_all_seeds` 未处理 BF16 非确定性（`src/toolfit/train.py`）
- **修复**：新增 `strict_determinism: bool = False` 参数（开启 cuDNN deterministic 算法）。
  默认关闭以保持与全部历史 run 完全一致的数值路径；需要更strict可复现时显式开启。

### 🟡 低优先级

#### 8. `<|im_end|>` 有效性检查补强（`src/toolfit/prompts.py`）
`convert_tokens_to_ids` 对未知 token 在部分 tokenizer 下返回 `unk_token_id`（非负数）。现同时保留 `< 0` 守卫并与 `unk_token_id` 比较，兼顾 `unk_token=None`（如 Qwen2.5）与返回 `-1`/unk 的 tokenizer。

#### 9. 泄漏审计只记录、从不报错（`src/toolfit/data_gen.py`）
`audit_v1_dataset` 的跨 split 重叠、pilot 实体重叠、OOD 域检查只写入返回字典。现与
`tests/test_dataset_audit.py` 断言同口径 fail-closed：任何非零重叠 / Jaccard ≥ 0.80 / pilot 重叠 /
OOD 泄漏直接 `RuntimeError`。当前冻结数据全部通过。

#### 10. 键序敏感比较（`src/toolfit/scorer.py`）
`list(pred_args.keys()) == list(gold_args.keys())` 改为排序后比较。当前单键约束下行为完全等价，
消除未来放宽多参数时的误判隐患。

#### 11. `boot_se` 在 `n_boot=1` 时产生 NaN（`src/toolfit/stats.py`）
`ddof=1` 单次抽样无定义。现 `n_boot < 2` 时返回 `None`（NaN 不是合法标准 JSON）。

#### 12. 案例研究第 4 类未过滤 split（`src/toolfit/stats.py`）
`both_fail_unresolved` 现在与第 2/3 类一致，只在 `test*` split 中选取，训练集样本不再可能被标为
"未解决测试失败案例"。

#### 13. 死条件：指示词捷径探针分支永不生效（`src/toolfit/baselines.py`）
`if entity is None or _DEMO_RE.search(...) and entity is None:` 因运算符优先级恒等于 `entity is None`。
已化简为 `if entity is None:` 并注释说明（行为零变化；指示词分支本就无实体可提取）。

#### 14. `_cramers_v` 长度校验与列集一致性（`src/toolfit/position_study.py`）
补充 `len(xs) != len(ys)` 显式校验，并将 `cols` 改为仅从配对后的 `table` 中提取，保留 `np.where(exp > 0, exp, 1.0)` 安全除零保护，避免不等长输入导致空列 `0/0=NaN`。

#### 14b. `_recipe_stats` 消除冗余 strong 编码（`src/toolfit/data_gen.py`）
`_recipe_stats` 原对每条样本同时编码 `normal` 与 `strong` 两种模式但丢弃 `strong` 结果；现仅编码 `normal`（确定性无 RNG，输出不变，耗时减半）。

#### 15. S1/S2 配对防御缺口（`src/toolfit/position_study.py` + `src/toolfit/natgen_v2.py`）
- `build_smix_balanced_dataset` 的 `zip(train_s1, bal_samples)` 逐位配对现校验 `budget_unit_id`
  一致（对齐 `ablation.py` 已有断言）；
- `build_and_freeze_p6_datasets` 的 zip 配对新增长度相等 + (unit, condition) 逐位一致断言。

#### 16. `infer_smix_unit_sources` 防御性（`src/toolfit/position_study.py`）
缺条件时抛带明细的 `ValueError`（原为裸 KeyError）；unit id 格式非法时报清晰错误。

#### 17. `python -O` 下金标执行校验失效（`src/toolfit/mock_runtime.py`）
裸 `assert` 改为写入 `violations` 列表（与函数其余违规路径一致），`-O` 下不再被跳过。

#### 18. pilot mock_world 跨样本别名（`src/toolfit/pilot_data.py`）
同 block 的 4 个样本原共享同一 dict 对象。现每样本经 `fresh_mock_world()` 获得独立副本，
就地修改不再串染。

#### 19. `recompute_all --verify` 首跑自我比对恒过（`scripts/recompute_all.py`）
现先读取已存 audit 再写入新值；`--verify` 时无历史文件则打印 `[WARN]` 说明首次运行无比对基准，
有则严格比对并打印 `[OK]`。

#### 20. Windows 换行不一致（`scripts/analyze_v1_results.py` + `reports/supervision_design.md` + `.gitattributes`）
`v1_analysis.json` / `supervision_design.md` 写入补上 `newline="\n"`（全仓约定）；`.gitattributes` 补充 `reports/*.md text eol=lf`，已存在的 `reports/supervision_design.md` 规范化为 LF（内容零变化，已确认不在冻结清单内）。

#### 21. 快照构建器三处修复（`scripts/build_v2_public_artifacts.py`）
- `_score_raw_pred` 现拒绝含 error 行的预测文件（与 P6 修复同口径）；
- `moved_by_level` 对同一 level 多文件从 last-write-wins 改为抛出歧义异常；
- `m2_1_position_intervention_ref` 从 `interaction_table[0]` 下标取值改为按
  `(dataset=smix_orig, method=uniform_w1)` 显式键查找（新助手函数 `_p2_smix_orig_uniform_ref`）；
- compute_matrix 总行 Peak VRAM 从"3B 峰值"改为 `max(1.5B, 3B)` 全局峰值（当前数值恰好不变，
  3B 7043.0 > 1.5B 4530.6，但列义与实现现在一致）。

#### 22. v1 结果分析拒绝 error 行（`scripts/analyze_v1_results.py`）
`_load_predictions` 现对含 error 行 / `raw_output=null` 的预测文件抛出明确异常。

#### 23. 离线测试环境跳过逻辑（`tests/test_v2_m2_1_position_study.py`）
`test_v2_m2_1_runs_and_reproducibility` 补加 `requires_tokenizer` 标记：该测试同时加载模型权重，
此前在"有 runs/ 但无模型缓存 + 离线"的机器上会因网络错误 fail 而非 skip。

---

## 二、有意保留未改（附原因）

| 项 | 位置 | 原因 |
|---|---|---|
| 参数多给/少给归入 format 层 | `schema.py` 解析器 + `scorer.py` 分层 | 属**口径设计**而非 bug：strict 规范要求恰好 1 键，多键即违规。改变归因会变动已发布错误分层数字。已在 `schema.py` 添加 CALIBER NOTE 注释，报告解读时须知"format 层混合了 JSON 崩溃与参数幻觉" |
| `all_pairs` 死代码 | `data_gen.py:227` | **不可删除**：两次 `rng` 调用消耗共享 RNG 流，全部冻结数据集是在该调用序列下生成的，删除会静默改变数据集。已加显著注释 |
| `train.py` 的 `compute_microbatch_loss` / `_compute_step_denom` | — | `compute_microbatch_loss` 实际被 `verify_m3_trainer.py` 与 `test_trainer_verify.py` 使用（交叉校验用途），**不是死代码**，保留 |
| 算力口径含 4 次验证跑 | `recompute_all.py` | README "111 次 / 14.88h" 采用包含 `v1_m3_verify` 的口径；改计数会使 README 与快照不一致。已在 `collect_compute_telemetry` 添加 CALIBER NOTE，`by_stage` 可单独查看验证跑 |
| 硬编码 `"cuda"`（6 处） | `position_study.py` / `mech_interp.py` / `bias_curve.py` | 项目定位为单卡 RTX 4070 CUDA-only，改动收益低、回归风险高 |
| `verify_public_bootstraps` 点差硬编码常数 | `build_v2_public_artifacts.py` | 属回归锁设计，可接受 |
| rotation 与 demo/num 分布混杂 | `data_gen.py:245-273` | 研究设计属性（轮换必然改变各 parent 的指示词/数字子句出现率），非代码错误；跨 rotation 归因时须知悉 |
| S1/S2 callable 逐字节重复 | `data_gen.py:281-300` | S1/S2 双视图设计的直接后果，非 bug |
| decision margin 候选长度偏置 | `mech_interp.py` | 已有 `decision_margin_len_norm` 对照缓解；引用 raw margin 结论时须知悉 |

## 三、已核实关闭的遗留问题

1. **P6 `smix_balanced_first_divergent_w2_seed17` 的 adapter provenance（已核实一致）**：
   - `runs/v2_p2/formal/preds/smix_balanced_first_divergent_w2_seed17/test_main.jsonl` 与
     `runs/v2_p6/natgen_preds/smix_balanced_first_divergent_w2_seed17/test_natgen_v2.jsonl`
     首行记录的 `adapter_path` 均为 `runs/v2_p2/screen/train_first_divergent_w2_seed17/adapter`（`adapter_sha256=3e38ec1f...`）；
   - 其 `train_summary.json` 与 `formal/train_smix_balanced_first_divergent_w2_seed42` 拥有完全一致的 `data_sha256`（`smix_balanced`）、`steps_completed=150` 与 `train_config`（仅 `seed` 不同）。
   - 结论：P2 formal 复用了 screen 的完整 150 步权重，`test_main` 与 `test_natgen_v2` 来自同一模型，无混用。
2. **README 算力口径（已加括号注）**：保持 `111 runs / 14.88 h` 总算力口径与快照一致，并在中英文 README 补注“含 4 次 `v1_m3_verify` 基础设施验证跑，正式研究训练 107 次 / 14.68 h”。

## 四、验证记录

- `uv run python -m pytest tests/`：**76 passed / 15 skipped / 0 failed**（离线/无本地 HF 缓存环境跳过 15 项 `requires_tokenizer` 测试；完整本机 HF 缓存环境为 91 passed / 0 skipped）
- `uv run python scripts/build_v2_public_artifacts.py --verify-report --verify-bootstraps`：
  9 张 AUTO_TABLE 与 13 组配对 bootstrap 全部通过，`reports/results_v2_public.json` 无任何变化
- `uv run python scripts/generate_v2_figures.py`：6 张图确定性再生成，仅 fig5 变化（预期内修复），
  满足 CI 的 `git diff --exit-code reports/figures/` 检查
- 历史数据零影响核实：全部 `runs/**` 预测文件扫描确认 0 个围栏输出行、0 个非空 error 行，
  故第 3/4/22 项修复不改变任何历史评分与汇总数字