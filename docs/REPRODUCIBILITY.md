# ToolFit 实验复现指南 · Reproducibility

[简体中文首页](../README.md) · [English overview](../README.en.md)

## 环境 · Environment

安装 [uv](https://docs.astral.sh/uv/)，使用 Python 3.11 与仓库锁定的依赖。以下命令均从项目根目录运行。
Install uv and run the commands below from the repository root. The lockfile targets Python 3.11.

```bash
git clone https://github.com/fengqing2333/ToolFit.git
cd ToolFit
uv python install 3.11
uv sync --locked --dev
```

## 公开快照 · Public snapshots

无需 GPU、模型缓存或原始预测。第一条命令只运行公开测试。默认测试套件会根据环境跳过缺少依赖的用例。
No GPU, model cache, or original predictions are required. The first command selects public tests. The default suite skips unavailable local dependencies.

```bash
uv run pytest -q -m "not requires_tokenizer and not requires_runs"
uv run pytest -q
```

| 公开材料 · Artifacts | 可验证内容 · Coverage |
|---|---|
| [SFT](../reports/results_v2_public.json) | 9 张表、13 项配对簇 Bootstrap、6 张图 · 9 tables, 13 paired cluster bootstraps, 6 figures |
| [Ortho V3](../reports/results_v3_m0_ortho_public.json) | 5 张表，公开测试复算 34 份评测和 38 项对比 · 5 tables, 34 evaluations and 38 contrasts checked by public tests |
| [种子诊断 · Seed analysis](../reports/results_v3_m0_1_diag_public.json) | 分组统计与位置干预摘要 · Group and position summaries |
| [机制实验 · Mechanistic study](../reports/results_v3_m1_public.json) | 报告表格与 4 张图 · Report tables and 4 figures |

```bash
uv run python scripts/build_v2_public_artifacts.py --verify-report --verify-bootstraps
uv run python scripts/build_v3_m0_public_report.py --verify-report
uv run python scripts/build_v3_m1_public_report.py --verify-report
```

以下命令会重新写入图表文件。最后一条命令可检查与 Git 记录的差异。
These commands overwrite the generated figures. The final command shows any differences from the Git index.

```bash
uv run python scripts/generate_v2_figures.py
uv run python scripts/generate_v3_m1_figures.py
git diff --exit-code -- reports/figures/
```

## 本地依赖 · Local dependencies

### 分词器 · Tokenizers

使用本地缓存的 Qwen2.5-1.5B 和 3B 分词器验证聊天模板、动作边界、掩码和监督 token。Windows PowerShell 可先执行 `. ./scripts/use_local_env.ps1` 设置缓存路径。
With both pinned Qwen tokenizers cached locally, check chat templates, action boundaries, masks, and supervised tokens. The PowerShell helper sets cache paths.

```bash
uv run pytest -q -m "not requires_runs"
uv run python scripts/build_v3_m0_ortho_dataset.py --verify --check-tokenizers
```

### 原始运行记录 · Original runs

公开快照能验证已发布的统计量。从生成文本重新严格判分还需要原始预测。下列命令供持有完整 `runs/`、适配器、分词器和机制实验缓存的环境使用。历史总复算脚本覆盖 v1/v2 的 11 个阶段及 56 个冻结文件，后续实验另行验证。
Public summaries support statistical checks. Rescoring generated text requires the original predictions. The commands below assume the full local runs, adapters, tokenizers, and cached probes. The historical verifier covers 11 v1/v2 stages and 56 frozen files. Later experiments have separate checks.

```bash
uv run python scripts/recompute_all.py --verify
uv run python scripts/build_v2_public_artifacts.py --verify-from-runs --verify-report --verify-bootstraps
uv run python scripts/run_v3_m0_ortho_eval.py --verify
uv run python scripts/run_v3_m0_1_seed_anomaly_diag.py --verify
uv run pytest -q
```

### AB 轮：独立反捷径评测与 BFCL 迁移 · AB round

结果见[双语报告](../reports/ab_validation.md)。数据由代码重建（无需下载），推理需要 GPU 与本地适配器缓存，判分与统计只需原始预测。外部 BFCL 数据需按脚本头部说明从官方 gorilla 仓库（Apache-2.0）获取。
See the [bilingual report](../reports/ab_validation.en.md). Datasets are rebuilt from code; inference needs a GPU and the local adapter cache; scoring and statistics only need the raw predictions. The external BFCL data is fetched from the official gorilla repository (Apache-2.0) as described in the script header.

```bash
# 方向 A：构建 → 审计 → 冻结 → 推理 → 判分 → 统计
uv run python scripts/run_ab_anti_shortcut.py build
uv run python scripts/run_ab_anti_shortcut.py audit
uv run python scripts/run_ab_anti_shortcut.py freeze
uv run python scripts/run_ab_anti_shortcut.py infer
uv run python scripts/run_ab_anti_shortcut.py score
uv run python scripts/run_ab_anti_shortcut.py stats --n-boot 10000

# 方向 B：同上（build 前需外部 BFCL 检出）
uv run python scripts/run_ab_bfcl_transfer.py build
uv run python scripts/run_ab_bfcl_transfer.py freeze
uv run python scripts/run_ab_bfcl_transfer.py infer
uv run python scripts/run_ab_bfcl_transfer.py score
uv run python scripts/run_ab_bfcl_transfer.py stats --n-boot 10000

# 方向 B2：ToolACE 缺参迁移（build 前需外部 ToolACE data.json，见脚本头部）
uv run python scripts/run_ab_toolace_clarify.py build
uv run python scripts/run_ab_toolace_clarify.py freeze
uv run python scripts/run_ab_toolace_clarify.py infer
uv run python scripts/run_ab_toolace_clarify.py score
uv run python scripts/run_ab_toolace_clarify.py stats --n-boot 10000
```

无 GPU 的公开验证覆盖 A 轮数据不变量与 B 轮映射边界（`tests/test_ab_anti_shortcut_data.py`、`tests/test_ab_bfcl_mapping.py`）；两者在缺少本地数据时自动跳过需要 `runs/` 的用例。

### AB 复核修正轮：公开快照复算 · AB review-fix round

上述三个脚本会读取 `runs/` 下的原始预测并写出结果，属于等级 2/3。等级 1 的公开复算不依赖它们：

```bash
# 从脱敏公开快照重算 A/B/B2 全部主结果、区间与转移计数
uv run python scripts/recompute_ab_public.py

# 快照对应的回归测试（在没有 runs/ 的公开检出中同样运行）
uv run pytest -q tests/test_ab_public_snapshot.py
```

方向 A 的默认输出即原始冻结主口径（24→61、99→119、39→83 与对应区间）；调用尝试率作为**辅助敏感性指标**单独列出，两者分母相同但分子定义不同，不得混用。

跨层一致性检查（需要本地 `runs/`，用于核对原始预测重判层、冻结统计层与公开快照层）：

```bash
uv run python scripts/check_ab_consistency.py            # 全部四层；结果写入 runs/ab_release_fix/results/
uv run python scripts/check_ab_consistency.py --no-raw   # 只核对快照与文档
uv run python scripts/check_ab_consistency.py --repo /path/to/public/copy   # 检查另一份检出
```

发现任何真实数字冲突时以**非零退出码**结束，避免被自动化流程误判为通过。每个指标在每个文档层的状态取值为 `match` / `mismatch` / `not_displayed` / `not_checked`；未对照的项一律记为 `not_checked`，不计入通过。

快照为 `reports/results_ab_validation_public.json`（约 180 KB），只保存逐题结果标志、配对/分块结构、类别、配方与种子标识、评分协议版本、**观测顺序摘要**以及统计参数；**不含**原始生成文本、本机路径或模型权重。

> **快照中的条目顺序不是排序后的顺序，而是冻结数据集的文件顺序。** 冻结统计按该顺序迭代 UID，而分层 Bootstrap 的层插入顺序与层内抽样顺序都由它决定；即使随机种子不变，重新排序也会改变有限次 Bootstrap 的区间端点。快照因此记录 `observation_order`（UID 序列摘要 + 层顺序），`scripts/recompute_ab_public.py` 在检测到条目被重新排序时会**直接报错退出**，而不是给出一个看似合理的区间。

三种复现口径必须区分，请勿在无意识中覆盖已冻结产物：

| 口径 | 命令 | 需要 | 能验证什么 | 会写什么 |
|---|---|---|---|---|
| 公开统计复算 | `scripts/recompute_ab_public.py` | 仅快照文件 | 从逐题标志重建全部聚合、区间与转移矩阵 | 只读；`--out` 才写文件 |
| 原始预测重判 | `run_ab_*.py score` + `stats` | 本地 `runs/` 原始预测 | 从生成文本重新判分 | 覆盖 `runs/**/results/` 下的派生结果 |
| 模型推理复现 | `run_ab_*.py infer` | GPU、模型缓存、适配器 | 重新生成预测 | 覆盖 `runs/**/preds/`；已有完整预测默认跳过，`--force` 才重跑 |

`build` / `freeze` 属于重建类命令：`build` 会重写冻结数据集，`freeze` 默认拒绝覆盖已存在的 manifest。已在本地跑通正式实验的复现者**不应**执行这两条命令。

公开快照不含原始输出，因此**不能**据其独立复核文本语义或重新判分生成结果；那两项必须回到冻结预测。

### 完整性保护 · Run-integrity guards

`src/toolfit/runintegrity.py` 提供预测缓存与冻结绑定检查，三个 `run_ab_*.py` 脚本均已接入：

- 预测缓存按 **UID 集合相等**校验，而不是行数——同样基数的不同样本集不再被误判为有效缓存；
- 推理前重新核对冻结 manifest 中的数据 / Prompt / 模型配置 SHA256；
- 推理前逐个核对**本次将要加载的适配器**与 manifest 记录的 SHA256（`adapter_dir_sha256`，对 `adapter_config.json` + `adapter_model.safetensors` 取摘要）。该检查排在缓存跳过之前，因此全部命中缓存的运行同样会校验适配器。四种结果分别报告：已记录且匹配、已记录但不匹配（**硬失败**）、已记录但文件缺失（**硬失败**）、历史协议确实未记录（进入 `unverified` 并打印提示，不补造）；
- `freeze` 默认拒绝覆盖已存在的 manifest（`--allow-overwrite` 才允许）；
- `stats` 在 (配方, 训练种子) 运行矩阵不完整时**拒绝**输出主结果，避免用部分种子生成看似完整的数字。

负面测试见 `tests/test_runintegrity.py`（重复 UID、缺行、换 UID、错误哈希、缺种子、截断文件、旧版本读取）与 `tests/test_ab_release_fix.py`（三份真实 manifest 的数据校验、README 冒充数据集、错误适配器哈希、适配器文件缺失、未记录字段进入 `unverified`、runner 是否真正调用该校验）。
