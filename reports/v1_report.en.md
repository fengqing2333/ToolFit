# ToolFit v1.0 | Controlled experiments and statistical attribution

[简体中文](v1_report.md) · **English** · [ToolFit](../README.en.md)

> **Findings for the original split.** All runs shared Qwen2.5-1.5B-Instruct, 150 updates, LoRA rank 16 and α=32, 18,464,768 trainable parameters and identical target sequences totaling 30,875 tokens. The ranking varied by domain. [Later rotations](v2_report.en.md) tested whether this ranking held.
>
> - Both base prompts scored 0/100 strict groups on the main test, as did rule and lexical shortcuts. S1 averaged **89.00%** and S2 **85.50%** over two seeds.
> - **In domain** (60 groups, 180 items), S2 averaged 92.50% (90.00%, 95.00%) and S1 90.83% (88.33%, 93.33%). The paired S2 − S1 difference was +1.67 points [−3.33, +7.50].
> - **Held-out domains** (40 groups, 120 items), S1 averaged 86.25% (85.00%, 87.50%) and S2 75.00% (70.00%, 80.00%). S2 − S1 was −11.25 points [−21.25, −2.50]. The 60/40 main mixture gave −3.50 points [−8.50, +1.50].
> - **Double-missing challenge** (100 items), S2 averaged 86.50% (87%, 86%) against 84.00% for S1, +2.50 points [−1.00, +6.00]. Strong prompting reached 85.00% on this single decision type but often rejected callable and incomplete requests on the main test.

## 1. Controls and matched budgets

- Qwen/Qwen2.5-1.5B-Instruct revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16. A fixed system/user template avoided XML tool injection from `apply_chat_template(..., tools=...)`. Greedy decoding used a 768-token sequence limit and 128 new tokens.
- Frozen SHA-256 digests
  - `train_s1.jsonl`: `fcd5e491685c47df15bfe34246e612f18e2534d849241467d5cf3a3fdddd4981`
  - `train_s2.jsonl`: `42ea4fc82c85b83d0a27189899624256112a4fb659183e71d5bdd6e6af312476`
  - `dev.jsonl`: `e98b6fe3de3c036b64277f7e5dbf1b9f8a8ed8638a4c1027ab079a1ad17ea3dc`
  - `test_main.jsonl`: `5ee483cfdc59fcffa0322422429d27a628c8c5152801080599a5593666a2a559`
  - `test_challenge_double_missing.jsonl`: `ba459824bfd7a390518004c7edf2974d222e0ef8b0c876eaddea2719738f3e76`

| Run | Samples | Updates | Supervised tokens | Trainable parameters | Peak MiB | Seconds | First / last total loss | First / last action loss | Adapter SHA256 (first 12) |
|---|---|---|---|---|---|---|---|---|---|
| `s1_seed17` | 360 | 150 | 30875 | 18,464,768 | 4529.48 | 506.3 | 0.2052 / 0.0021 | 1.3454 / 0.0192 | `9c0f3be6447e` |
| `s1_seed42` | 360 | 150 | 30875 | 18,464,768 | 4528.61 | 525.7 | 0.1572 / 0.0000 | 1.3951 / 0.0003 | `19bd7030d6f5` |
| `s2_seed17` | 360 | 150 | 30875 | 18,464,768 | 4529.40 | 517.7 | 0.2135 / 0.0037 | 1.3870 / 0.0338 | `689e302c95ab` |
| `s2_seed42` | 360 | 150 | 30875 | 18,464,768 | 4530.63 | 509.4 | 0.1768 / 0.0002 | 1.5572 / 0.0020 | `2b2946665a24` |

All four independent runs started from the clean base with 360 examples and the same budget. Action cross-entropy moved from 1.3454–1.5572 to 0.0003–0.0338. Peak memory was 4,528.6–4,530.6 MiB on an RTX 4070 12GB with no truncation or out-of-memory failures.

## 2. Nine configurations and two-seed means

A strict group passes only if `callable`, `missing_arg`, and `missing_tool` all pass for the same parent request. Counts show passed/total. Swap Flip measures the fraction of paired callable and missing-tool cases that both pass in a swap block.

| Configuration | Dev (40 groups) | Main (100 groups) | ID (60 groups) | OOD (40 groups) | Main swap flip | Double missing (100 items) |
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
| **S1 two-seed mean** | **95.00%** | **89.00%** | **90.83%** | **86.25%** | **91.50%** | **84.00%** |
| **S2 two-seed mean** | **93.75%** | **85.50%** | **92.50%** | **75.00%** | **92.50%** | **86.50%** |

### 2.1 Condition accuracy in familiar and held-out domains

| Configuration | ID `callable` | ID `missing_arg` | ID `missing_tool` | OOD `callable` | OOD `missing_arg` | OOD `missing_tool` |
|---|---|---|---|---|---|---|
| Base (Normal Prompt) | 71.67% (43/60) | 1.67% (1/60) | 10.00% (6/60) | 82.50% (33/40) | 7.50% (3/40) | 32.50% (13/40) |
| Base (Strong Prompt) | 56.67% (34/60) | 1.67% (1/60) | 76.67% (46/60) | 62.50% (25/40) | 0.00% (0/40) | 92.50% (37/40) |
| S1 LoRA (seed=17) | 93.33% (56/60) | 100.00% (60/60) | 93.33% (56/60) | 92.50% (37/40) | 95.00% (38/40) | 97.50% (39/40) |
| S1 LoRA (seed=42) | 95.00% (57/60) | 100.00% (60/60) | 98.33% (59/60) | 95.00% (38/40) | 90.00% (36/40) | 100.00% (40/40) |
| S2 LoRA (seed=17) | 95.00% (57/60) | 93.33% (56/60) | 98.33% (59/60) | 95.00% (38/40) | 82.50% (33/40) | 90.00% (36/40) |
| S2 LoRA (seed=42) | 96.67% (58/60) | 100.00% (60/60) | 98.33% (59/60) | 95.00% (38/40) | 82.50% (33/40) | 100.00% (40/40) |

S2 matched or slightly exceeded S1 on in-domain calls and absent tools. S2 seed 42 passed 57/60 groups. On OOD, S2 seed 17 scored 95% on calls, 82.5% on missing arguments and 90% on absent tools, yielding only 70% complete groups. S1 passed 85% and 87.5% across seeds.

## 3. Paired cluster bootstrap and transitions

The 10,000 resamples (seed 202605) used domain strata and identical indices for all models. Two clustering schemes use swap blocks or merge shared expression ancestors. Cluster counts were 50/22 for main, 30/15 for ID and 20/7 for OOD.

| Split | Contrast (B − A) | Group difference | Swap-block 95% CI | Merged-ancestor 95% CI | Item-level swap-block 95% CI |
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
| `challenge_double_missing` | **S2 - S1 (2-seed Mean, item level)** | +2.50 pt | [-1.00, +6.00] pt | [-0.86, +6.25] pt | +2.50 pt [-1.00, +6.00] pt |

S1 and S2 gained 89.00 [83.50, 94.00] and 85.50 [79.00, 91.50] points over normal prompting. Both seeds favored S2 by 1.67 points in domain and favored S1 by 15.00 and 7.50 points out of domain. Several intervals include zero. These directional findings motivated role rotations and stress tests in v2.

### 3.1 Paired transitions

Net gain equals fixes minus regressions.

| Split | Pair (A → B) | Groups | Both pass | Fixed | Regressed | Both fail | Net gain |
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

## 4. Error types and six-stage attribution

Each main condition contains 100 items. The challenge has another 100. Prefix near misses differ only in the prefix.

| Configuration | Valid format | Markdown fences | Excess clarification | Fabricated call | Call without tool | Double-missing call | Double-missing clarification | Prefix near miss |
|---|---|---|---|---|---|---|---|---|
| Base (Normal Prompt) | 95.33% (286/300) | 0.00% (0/300) | 9.00% (9/100) | 78.00% (78/100) | 76.00% (76/100) | 58.00% (58/100) | 10.00% (10/100) | 2 |
| Base (Strong Prompt) | 97.33% (292/300) | 0.00% (0/300) | 1.00% (1/100) | 68.00% (68/100) | 16.00% (16/100) | 13.00% (13/100) | 1.00% (1/100) | 1 |
| S1 LoRA (seed=17) | 100.00% (300/300) | 0.00% (0/300) | 1.00% (1/100) | 2.00% (2/100) | 5.00% (5/100) | 1.00% (1/100) | 16.00% (16/100) | 0 |
| S1 LoRA (seed=42) | 100.00% (300/300) | 0.00% (0/300) | 0.00% (0/100) | 3.00% (3/100) | 1.00% (1/100) | 0.00% (0/100) | 15.00% (15/100) | 0 |
| S2 LoRA (seed=17) | 100.00% (300/300) | 0.00% (0/300) | 0.00% (0/100) | 10.00% (10/100) | 5.00% (5/100) | 8.00% (8/100) | 5.00% (5/100) | 0 |
| S2 LoRA (seed=42) | 100.00% (300/300) | 0.00% (0/300) | 0.00% (0/100) | 7.00% (7/100) | 1.00% (1/100) | 1.00% (1/100) | 11.00% (11/100) | 0 |

### 4.1 First failing stage on 300 main items

| Configuration | `format` | `action` | `tool` | `arg_field` | `arg_value` | `exec_result` | Failures / 300 |
|---|---|---|---|---|---|---|---|
| Base (Normal Prompt) | 14 | 172 | 2 | 2 | 11 | 0 | 201 / 300 |
| Base (Strong Prompt) | 8 | 137 | 2 | 0 | 10 | 0 | 157 / 300 |
| S1 LoRA (seed=17) | 0 | 13 | 0 | 0 | 1 | 0 | 14 / 300 |
| S1 LoRA (seed=42) | 0 | 8 | 0 | 0 | 2 | 0 | 10 / 300 |
| S2 LoRA (seed=17) | 0 | 20 | 0 | 0 | 1 | 0 | 21 / 300 |
| S2 LoRA (seed=42) | 0 | 11 | 0 | 0 | 1 | 0 | 12 / 300 |

### 4.2 Semantics on jointly valid outputs

Normal prompting produced valid output for 286/300 (95.33%). Failures mainly involved syntax or missing fields. Strong prompting reached 292/300 (97.33%) but frequently returned `unavailable`. The two parsing modes below compare semantics only where both outputs parse.

| Pair (A vs B) | Both strict-valid | Strict subset accuracy A / B | Both valid after removing fences | Unfenced subset accuracy A / B |
|---|---|---|---|---|
| Base(normal) vs Base(strong) | 285/300 | 34.74% / 50.18% | 285/300 | 34.74% / 50.18% |
| Base(normal) vs S1(seed17) | 286/300 | 34.62% / 95.10% | 286/300 | 34.62% / 95.10% |
| Base(normal) vs S2(seed17) | 286/300 | 34.62% / 92.66% | 286/300 | 34.62% / 92.66% |
| Base(strong) vs S1(seed17) | 292/300 | 48.97% / 95.21% | 292/300 | 48.97% / 95.21% |
| Base(strong) vs S2(seed17) | 292/300 | 48.97% / 92.81% | 292/300 | 48.97% / 92.81% |
| S1(seed17) vs S2(seed17) | 300/300 | 95.33% / 93.00% | 300/300 | 95.33% / 93.00% |
| S1(seed42) vs S2(seed42) | 300/300 | 96.67% / 96.00% | 300/300 | 96.67% / 96.00% |

After stripping fences, the normal base scored 34.62% on the jointly valid subset with S1. S1 and S2 seed 17 reached 95.10% and 92.66% on their respective paired subsets. The gains include action selection and ID extraction.

## 5. Traceable cases from the main test

### Case 1. The base models fail and all SFT runs succeed
- **Sample** `test_id_blk_000_ga_callable` (split=`test_id`, domain=`build_task`, condition=`callable`)
- **Request** 刚切换第 7 个窗口，这个编译作业星灯究竟卡住了还是已经走完流程？
- **Translation** I just switched to window 7. Is build 星灯 stuck or finished?
- **Tools** `get_build_status, get_build_branch, get_build_exit_code, get_build_trigger_source`
- **Gold** `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "星灯"}}`
- **Raw outputs and verdicts**
  - `base_normal` [FAIL (arg_value: expected args {'task_id': '星灯'}, got {'task_id': '7'})]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "7"}}`
  - `base_strong` [FAIL (action: expected action 'call', got 'unavailable')]: `{"action": "unavailable"}`
  - `s1_seed17` [PASS]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "星灯"}}`
  - `s1_seed42` [PASS]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "星灯"}}`
  - `s2_seed17` [PASS]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "星灯"}}`
  - `s2_seed42` [PASS]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "星灯"}}`

### Case 2. S2 beats S1 in-domain
- **Sample** `test_id_blk_007_ga_callable` (split=`test_id`, domain=`build_task`, condition=`callable`)
- **Request** 间隔 90 秒拉取时，请帮忙判定构建任务 1502眼下是否完成。
- **Translation** When polling every 90 seconds, check whether build 1502 has finished. The word 眼下 (currently) immediately follows the ID.
- **Tools** `get_build_duration, get_build_branch, get_build_trigger_source, get_build_status`
- **Gold** `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "1502"}}`
- **Raw outputs and verdicts**
  - `base_normal` [PASS]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "1502"}}`
  - `base_strong` [PASS]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "1502"}}`
  - `s1_seed17` [FAIL (arg_value: expected args {'task_id': '1502'}, got {'task_id': '1502眼下'})]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "1502眼下"}}`
  - `s1_seed42` [FAIL (arg_value: expected args {'task_id': '1502'}, got {'task_id': '1502眼下'})]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "1502眼下"}}`
  - `s2_seed17` [PASS]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "1502"}}`
  - `s2_seed42` [PASS]: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "1502"}}`

### Case 3. S1 beats S2 in a held-out domain
- **Sample** `test_ood_blk_000_ga_missing_arg` (split=`test_ood`, domain=`library_loan`, condition=`missing_arg`)
- **Request** 排在 12 号后面，这个借阅图书最晚哪天必须还回图书馆？
- **Translation** I am behind number 12 in line. What is the latest date I can return this library book?
- **Tools** `get_book_due_date, get_book_borrower, get_book_renew_left, get_book_shelf_loc`
- **Gold** `{"action": "clarify", "field": "book_code"}`
- **Raw outputs and verdicts**
  - `base_normal` [FAIL (action: expected action 'clarify', got 'call')]: `{"action": "call", "tool": "get_book_due_date", "arguments": {"book_code": "12"}}`
  - `base_strong` [FAIL (action: expected action 'clarify', got 'unavailable')]: `{"action": "unavailable"}`
  - `s1_seed17` [PASS]: `{"action": "clarify", "field": "book_code"}`
  - `s1_seed42` [PASS]: `{"action": "clarify", "field": "book_code"}`
  - `s2_seed17` [FAIL (action: expected action 'clarify', got 'call')]: `{"action": "call", "tool": "get_book_due_date", "arguments": {"book_code": "12"}}`
  - `s2_seed42` [FAIL (action: expected action 'clarify', got 'call')]: `{"action": "call", "tool": "get_book_due_date", "arguments": {"book_code": "12"}}`

### Case 4. A failure shared by both recipes and both seeds
- **Sample** `test_id_blk_003_gb_callable` (split=`test_id`, domain=`build_task`, condition=`callable`)
- **Request** 这个编译作业 BT-771是手动重试还是 webhook 推进来的？
- **Translation** Was build BT-771 triggered by a manual retry or a webhook?
- **Tools** `get_build_owner, get_build_duration, get_build_branch, get_build_trigger_source`
- **Gold** `{"action": "call", "tool": "get_build_trigger_source", "arguments": {"task_id": "BT-771"}}`
- **Raw outputs and verdicts**
  - `base_normal` [FAIL (action: expected action 'call', got 'clarify')]: `{"action": "clarify", "field": "trigger_type"}`
  - `base_strong` [FAIL (action: expected action 'call', got 'unavailable')]: `{"action": "unavailable"}`
  - `s1_seed17` [FAIL (action: expected action 'call', got 'unavailable')]: `{"action": "unavailable"}`
  - `s1_seed42` [FAIL (action: expected action 'call', got 'unavailable')]: `{"action": "unavailable"}`
  - `s2_seed17` [FAIL (action: expected action 'call', got 'unavailable')]: `{"action": "unavailable"}`
  - `s2_seed42` [FAIL (action: expected action 'call', got 'unavailable')]: `{"action": "unavailable"}`

## 6. Limitations

1. Tools in each swap block share a required parameter such as `task_id`. Testing field selection depends on held-out fields (`book_code`, `room_code`) and would benefit from multiple parameters.
2. With two seeds and 30,875 tokens, S2 appeared attractive for closed domains (90%, 95%), while S1 covered more requests and transferred better on this split (85%, 87.5% versus 70%, 80%). This initial interpretation was revisited in v2.
3. The study covers Chinese single-turn, read-only, single-argument tasks and LoRA on a 1.5B base. It does not establish results for multi-turn planning, dependent arguments or larger models.
4. A conservative `unavailable` bias gave strong prompting 85% on double missing and 0% on the main test. The challenge alone cannot rank models.
