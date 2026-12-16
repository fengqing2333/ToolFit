# ToolFit v2-P6 `test_natgen_v2` Human Review Packet

- **Review Status**: `automated_audit_only_pending_human_review`
- **Generator Seed**: `20260601`
- **Scale**: `72` groups (`36` swap blocks, `216` samples)
- **Integrity Note**: Automated leakage, mock-world collision, execution, and token-length audits have passed. Automated checks are **not** human review; this packet is provided for manual researcher verification.

## 1. Automated Audit Summary

| Check | Result |
|---|---|
| Exact request overlap vs v1 + confirm_v2 | `0` |
| Normalized skeleton overlap vs v1 + confirm_v2 | `0` |
| Entity ID overlap vs v1 + confirm_v2 + pilot | `0` |
| Expression family overlap | `0` |
| Mock-world value collisions | `0` |
| Callable mock-execution failures | `0` |
| Max token length (normal / strong) | `710 / 749 (<= 768)` |

## 2. Domain & Challenge Distribution

| Domain | Unseen? | Groups |
|---|---|---|
| `cloud_cluster` | Yes (New) | `18` |
| `parcel_dispatch` | Yes (New) | `18` |
| `build_task` | No (Paraphrased Desc) | `12` |
| `defect_ticket` | No (Paraphrased Desc) | `12` |
| `artifact_pkg` | No (Paraphrased Desc) | `12` |

| Challenge Tag | Groups |
|---|---|
| `adjacent_ascii_id` | `38` |
| `colloquial` | `24` |
| `ellipsis_inversion` | `24` |
| `mixed_cn_en_id` | `34` |
| `multi_distractor_nums` | `24` |
| `paraphrased_tool_desc` | `52` |
| `table_size_3` | `24` |
| `table_size_4` | `24` |
| `table_size_5` | `24` |
| `unseen_domain` | `36` |

## 3. Representative Groups for Manual Review (All 72 Groups Traceable in `test_natgen_v2.jsonl`)

| Group ID | Domain | Size | Slot | Tags | Complete Request | Missing-Arg Request |
|---|---|---|---|---|---|---|
| `ngv2_blk_000_a` | `cloud_cluster` | 3 | 1 | adjacent_ascii_id, colloquial, table_size_3, unseen_domain | 麻烦顺手瞅一眼K8C-710现在到底挂在哪个机房地域，这边切流量要用。 | 麻烦顺手瞅一眼这组集群现在到底挂在哪个机房地域，这边切流量要用。 |
| `ngv2_blk_001_b` | `cloud_cluster` | 4 | 1 | colloquial, mixed_cn_en_id, paraphrased_tool_desc, table_size_4, unseen_domain | 值班群里没人回话，能帮咱查查渝北-CL29现在的维护负责人是谁不？ | 值班群里没人回话，能帮咱查查那套算力集群现在的维护负责人是谁不？ |
| `ngv2_blk_003_a` | `cloud_cluster` | 3 | 2 | mixed_cn_en_id, multi_distractor_nums, paraphrased_tool_desc, table_size_3, unseen_domain | 告警面板刷出4条超时、延迟飙到380毫秒，急需确认滨海-CL38部署在哪个地域可用区。 | 告警面板刷出4条超时、延迟飙到380毫秒，急需确认出问题的那套集群部署在哪个地域可用区。 |
| `ngv2_blk_004_b` | `cloud_cluster` | 4 | 2 | adjacent_ascii_id, ellipsis_inversion, table_size_4, unseen_domain | 这事得找运维接口人拍板，K8C-773归哪位架构师盯着，帮忙拉一下。 | 这事得找运维接口人拍板，这套备灾集群归哪位架构师盯着，帮忙拉一下。 |
| `ngv2_blk_006_a` | `cloud_cluster` | 3 | 3 | adjacent_ascii_id, ellipsis_inversion, table_size_3, unseen_domain | 机房归属地域得先核实清楚，K8C-794落点在哪块儿帮查下。 | 机房归属地域得先核实清楚，这套核心集群落点在哪块儿帮查下。 |
| `ngv2_blk_007_b` | `cloud_cluster` | 4 | 3 | adjacent_ascii_id, multi_distractor_nums, paraphrased_tool_desc, table_size_4, unseen_domain | 凌晨2点响了6声电话，先帮我查查K8C-815现在的维护接口人是谁。 | 凌晨2点响了6声电话，先帮我查查报障那套集群现在的维护接口人是谁。 |
| `ngv2_blk_009_a` | `parcel_dispatch` | 3 | 1 | adjacent_ascii_id, colloquial, table_size_3, unseen_domain | 客户刚打来催件，顺手帮我查下WBL-836是哪家物流公司承运的。 | 客户刚打来催件，顺手帮我查下这票加急件是哪家物流公司承运的。 |
| `ngv2_blk_010_b` | `parcel_dispatch` | 4 | 4 | colloquial, mixed_cn_en_id, paraphrased_tool_desc, table_size_4, unseen_domain | 收件方急着安排卸货，能帮看下渝北-YD83预计哪个时段能送到不？ | 收件方急着安排卸货，能帮看下这批生鲜件预计哪个时段能送到不？ |
| `ngv2_blk_012_a` | `parcel_dispatch` | 3 | 2 | mixed_cn_en_id, multi_distractor_nums, paraphrased_tool_desc, table_size_3, unseen_domain | 上午10点发过2轮提醒、仓里积压了50件，先核实滨海-YD92交给了哪家快递承运商。 | 上午10点发过2轮提醒、仓里积压了50件，先核实这单外省件交给了哪家快递承运商。 |
| `ngv2_blk_013_b` | `parcel_dispatch` | 4 | 1 | adjacent_ascii_id, ellipsis_inversion, table_size_4, unseen_domain | 大概什么时间窗能到收件人手里，帮拉一下WBL-899的预计送达时段。 | 大概什么时间窗能到收件人手里，帮拉一下这票同城件的预计送达时段。 |
| `ngv2_blk_015_a` | `parcel_dispatch` | 3 | 3 | adjacent_ascii_id, ellipsis_inversion, table_size_3, unseen_domain | 承运的物流公司得先对上号，WBL-920是哪家拉走的帮查下。 | 承运的物流公司得先对上号，那批加急件是哪家拉走的帮查下。 |
| `ngv2_blk_016_b` | `parcel_dispatch` | 4 | 2 | adjacent_ascii_id, multi_distractor_nums, paraphrased_tool_desc, table_size_4, unseen_domain | 门店排了4名理货员、等了55分钟，快帮查下WBL-941系统给的预计送达时间窗。 | 门店排了4名理货员、等了55分钟，快帮查下这批补货单系统给的预计送达时间窗。 |
| `ngv2_blk_018_a` | `build_task` | 3 | 1 | adjacent_ascii_id, colloquial, paraphrased_tool_desc, table_size_3 | 群里催着上线呢，顺手帮瞅眼BLD-962现在跑成什么状态了。 | 群里催着上线呢，顺手帮瞅眼刚点的那条流水线现在跑成什么状态了。 |
| `ngv2_blk_019_b` | `build_task` | 4 | 3 | colloquial, mixed_cn_en_id, paraphrased_tool_desc, table_size_4 | 日志里红了一大片，劳驾帮我拉下渝北-CI137进程结束时的退出码数字。 | 日志里红了一大片，劳驾帮我拉下挂掉那条流水线进程结束时的退出码数字。 |
| `ngv2_blk_021_a` | `build_task` | 3 | 2 | mixed_cn_en_id, multi_distractor_nums, paraphrased_tool_desc, table_size_3 | 等了32分钟、刷了4遍看板还没变绿，帮忙看下滨海-CI146眼下跑在什么阶段了。 | 等了32分钟、刷了4遍看板还没变绿，帮忙看下主干那条构建任务眼下跑在什么阶段了。 |
| `ngv2_blk_022_b` | `build_task` | 4 | 4 | adjacent_ascii_id, multi_distractor_nums, paraphrased_tool_desc, table_size_4 | 第2台编译机报了3次内存告警，查一下BLD-1025主进程退出时吐出来的返回码。 | 第2台编译机报了3次内存告警，查一下中断那条构建主进程退出时吐出来的返回码。 |
| `ngv2_blk_024_a` | `defect_ticket` | 3 | 3 | adjacent_ascii_id, colloquial, paraphrased_tool_desc, table_size_3 | 晨会马上开始，顺手帮我看下DFX-1046现在定的是哪档严重级别。 | 晨会马上开始，顺手帮我看下新提的那条线上故障单现在定的是哪档严重级别。 |
| `ngv2_blk_025_b` | `defect_ticket` | 4 | 1 | colloquial, mixed_cn_en_id, paraphrased_tool_desc, table_size_4 | 测试这边等着回归呢，能帮瞄一眼琶洲-BG173现在流转到什么状态了不？ | 测试这边等着回归呢，能帮瞄一眼这条老工单现在流转到什么状态了不？ |
| `ngv2_blk_027_a` | `defect_ticket` | 3 | 1 | mixed_cn_en_id, multi_distractor_nums, paraphrased_tool_desc, table_size_3 | 告警群弹了6条通知、影响2个租户，快帮查下沪东-BG182评定的严重等级。 | 告警群弹了6条通知、影响2个租户，快帮查下刚转过来的故障单评定的严重等级。 |
| `ngv2_blk_028_b` | `defect_ticket` | 4 | 2 | adjacent_ascii_id, multi_distractor_nums, paraphrased_tool_desc, table_size_4 | 已经挂起4天、催办过2轮了，查一下DFX-1109目前所处的流转环节。 | 已经挂起4天、催办过2轮了，查一下客户反馈那条单子目前所处的流转环节。 |
| `ngv2_blk_030_a` | `artifact_pkg` | 3 | 2 | adjacent_ascii_id, colloquial, paraphrased_tool_desc, table_size_3 | 部署脚本要填包号，顺手帮我查下APK-1130对外标的版本号是多少。 | 部署脚本要填包号，顺手帮我查下刚打出来的那个安装包对外标的版本号是多少。 |
| `ngv2_blk_031_b` | `artifact_pkg` | 4 | 3 | colloquial, mixed_cn_en_id, paraphrased_tool_desc, table_size_4 | 现场机器杂得很，劳驾帮确认下星沙-PK209适配什么操作系统架构不？ | 现场机器杂得很，劳驾帮确认下这个客户端包适配什么操作系统架构不？ |
| `ngv2_blk_033_a` | `artifact_pkg` | 3 | 3 | mixed_cn_en_id, multi_distractor_nums, paraphrased_tool_desc, table_size_3 | 发版清单列了8项物料、对过3遍还差一项，帮忙查下紫金-PK218标注的版本号。 | 发版清单列了8项物料、对过3遍还差一项，帮忙查下待上线那个成品包标注的版本号。 |
| `ngv2_blk_034_b` | `artifact_pkg` | 4 | 4 | adjacent_ascii_id, multi_distractor_nums, paraphrased_tool_desc, table_size_4 | 机房备了4台国产卡、装了2套底座，先查下APK-1193目标适配的操作系统架构。 | 机房备了4台国产卡、装了2套底座，先查下这版离线包目标适配的操作系统架构。 |
