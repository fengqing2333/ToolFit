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
