# ToolFit v2-P6 `test_natgen_v2` Complete 72-Group Human Review Packet

- **Review Status**: `automated_audit_only_pending_human_review`
- **Frozen Data Integrity**: Generated read-only from frozen `data/v2/p6/test_natgen_v2.jsonl` (`216` samples / `72` groups / `36` swap blocks) without altering any frozen dataset or manifest.
- **Honest Audit Notice**: Automated leakage, mock-world collision, mock-execution, and token-length audits all passed (`0` overlaps, `0` collisions, `0` exec failures, `max_seq_len = 710 / 749 <= 768`). Automated checks are **not** human review; manual researcher inspection remains pending.

## 1. Automated Audit & Known Design Confounding Disclosure

| Check | Value |
|---|---|
| Total groups / swap blocks / samples | `72` / `36` / `216` |
| Table size distribution (`3 / 4 / 5` tools) | `24 / 24 / 24` groups |
| Exact request / skeleton / entity / family overlap vs v1 + confirm_v2 | `0 / 0 / 0 / 0` |
| Mock-world collisions / callable exec failures | `0 / 0` |
| Max token length (normal / strong) | `710 / 749 (<= 768)` |

### Confounding Disclosure: `table_size` × `(domain, attribute)` Coupling

Because `table_size` cycled deterministically via `(3, 4, 5)[block_idx % 3]` across each domain's attribute-pair swap blocks, **tool count (`3`, `4`, `5`) is deterministically coupled with specific `(domain, attribute)` pairs**:

| Domain | `table_size = 3` Attributes | `table_size = 4` Attributes | `table_size = 5` Attributes |
|---|---|---|---|
| `artifact_pkg` | `version`, `sha256` | `size_mb`, `target_os` | `publisher`, `release_channel` |
| `build_task` | `status`, `duration` | `branch`, `exit_code` | `owner`, `trigger_source` |
| `cloud_cluster` | `region`, `node_count` | `k8s_version`, `maintainer` | `gpu_quota`, `uptime_days` |
| `defect_ticket` | `severity`, `assignee` | `module`, `state` | `reporter`, `fix_version` |
| `parcel_dispatch` | `carrier`, `weight_kg` | `current_hub`, `eta_window` | `temp_mode`, `signed_by` |

Accordingly, per-`table_size` pass-rate differences in `test_natgen_v2` **cannot** be attributed purely to distractor tool count without controlling for attribute and phrasing difficulty.

## 2. Complete 72-Group Inspection Dossier (All 3-, 4-, and 5-Tool Tables, Requests, and Gold Answers)

### Group `ngv2_blk_000_a` (`cloud_cluster`, `table_size=3`, `target_slot=1`, `attr=region`)

- **Swap Block**: `ngv2_blk_000` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `adjacent_ascii_id`, `colloquial`, `table_size_3`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 麻烦顺手瞅一眼K8C-710现在到底挂在哪个机房地域，这边切流量要用。
- **Missing-Arg Request (`missing_arg`)**: 麻烦顺手瞅一眼这组集群现在到底挂在哪个机房地域，这边切流量要用。
- **Gold `callable`**: `{"action": "call", "tool": "get_cluster_region", "arguments": {"cluster_id": "K8C-710"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "cluster_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_cluster_region` | `cluster_id` | 查询集群所在地域与可用区。 | 集群唯一标识。 |
| 2 | `get_cluster_maintainer` | `cluster_id` | 获取集群当前值班维护负责人。 | 集群唯一标识。 |
| 3 | `get_cluster_gpu_quota` | `cluster_id` | 查询集群已分配加速卡配额上限。 | 集群唯一标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_cluster_node_count`, `get_cluster_maintainer`, `get_cluster_gpu_quota`

### Group `ngv2_blk_000_b` (`cloud_cluster`, `table_size=3`, `target_slot=1`, `attr=node_count`)

- **Swap Block**: `ngv2_blk_000` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `adjacent_ascii_id`, `multi_distractor_nums`, `table_size_3`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 刚刚连着开了3次容量会、等了25分钟，先帮我拉下K8C-717眼下在线的工作节点有几台？
- **Missing-Arg Request (`missing_arg`)**: 刚刚连着开了3次容量会、等了25分钟，先帮我拉下这台集群眼下在线的工作节点有几台？
- **Gold `callable`**: `{"action": "call", "tool": "get_cluster_node_count", "arguments": {"cluster_id": "K8C-717"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "cluster_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_cluster_node_count` | `cluster_id` | 查询集群当前在线工作节点数。 | 集群唯一标识。 |
| 2 | `get_cluster_maintainer` | `cluster_id` | 获取集群当前值班维护负责人。 | 集群唯一标识。 |
| 3 | `get_cluster_gpu_quota` | `cluster_id` | 查询集群已分配加速卡配额上限。 | 集群唯一标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_cluster_region`, `get_cluster_maintainer`, `get_cluster_gpu_quota`

### Group `ngv2_blk_001_a` (`cloud_cluster`, `table_size=4`, `target_slot=1`, `attr=k8s_version`)

- **Swap Block**: `ngv2_blk_001` | **Unseen Domain**: `True` | **Paraphrased Desc**: `True` | **Tags**: `ellipsis_inversion`, `mixed_cn_en_id`, `paraphrased_tool_desc`, `table_size_4`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 升级窗口今晚就剩两小时了，容器编排内核版本到底是多少来着？查的是临港-CL26。
- **Missing-Arg Request (`missing_arg`)**: 升级窗口今晚就剩两小时了，容器编排内核版本到底是多少来着？查的是前面提的那个集群。
- **Gold `callable`**: `{"action": "call", "tool": "get_cluster_k8s_version", "arguments": {"cluster_id": "临港-CL26"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "cluster_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_cluster_k8s_version` | `cluster_id` | 获取集群调度平台发行版本号。 | 算力集群编号。 |
| 2 | `get_cluster_region` | `cluster_id` | 查看集群托管在哪个机房地域。 | 算力集群编号。 |
| 3 | `get_cluster_uptime_days` | `cluster_id` | 读取集群不间断服务了多少天。 | 算力集群编号。 |
| 4 | `get_cluster_gpu_quota` | `cluster_id` | 核对集群获批可用的显卡张数。 | 算力集群编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_cluster_maintainer`, `get_cluster_region`, `get_cluster_uptime_days`, `get_cluster_gpu_quota`

### Group `ngv2_blk_001_b` (`cloud_cluster`, `table_size=4`, `target_slot=1`, `attr=maintainer`)

- **Swap Block**: `ngv2_blk_001` | **Unseen Domain**: `True` | **Paraphrased Desc**: `True` | **Tags**: `colloquial`, `mixed_cn_en_id`, `paraphrased_tool_desc`, `table_size_4`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 值班群里没人回话，能帮咱查查渝北-CL29现在的维护负责人是谁不？
- **Missing-Arg Request (`missing_arg`)**: 值班群里没人回话，能帮咱查查那套算力集群现在的维护负责人是谁不？
- **Gold `callable`**: `{"action": "call", "tool": "get_cluster_maintainer", "arguments": {"cluster_id": "渝北-CL29"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "cluster_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_cluster_maintainer` | `cluster_id` | 查明集群对应的运维接口人姓名。 | 算力集群编号。 |
| 2 | `get_cluster_region` | `cluster_id` | 查看集群托管在哪个机房地域。 | 算力集群编号。 |
| 3 | `get_cluster_uptime_days` | `cluster_id` | 读取集群不间断服务了多少天。 | 算力集群编号。 |
| 4 | `get_cluster_gpu_quota` | `cluster_id` | 核对集群获批可用的显卡张数。 | 算力集群编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_cluster_k8s_version`, `get_cluster_region`, `get_cluster_uptime_days`, `get_cluster_gpu_quota`

### Group `ngv2_blk_002_a` (`cloud_cluster`, `table_size=5`, `target_slot=1`, `attr=gpu_quota`)

- **Swap Block**: `ngv2_blk_002` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `mixed_cn_en_id`, `multi_distractor_nums`, `table_size_5`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 项目组报了2批训练任务、预算压到120小时内，帮核对下南山-CL32批下来的显卡配额上限是多少。
- **Missing-Arg Request (`missing_arg`)**: 项目组报了2批训练任务、预算压到120小时内，帮核对下对应集群批下来的显卡配额上限是多少。
- **Gold `callable`**: `{"action": "call", "tool": "get_cluster_gpu_quota", "arguments": {"cluster_id": "南山-CL32"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "cluster_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_cluster_gpu_quota` | `cluster_id` | 查询集群已分配加速卡配额上限。 | 集群唯一标识。 |
| 2 | `get_cluster_region` | `cluster_id` | 查询集群所在地域与可用区。 | 集群唯一标识。 |
| 3 | `get_cluster_node_count` | `cluster_id` | 查询集群当前在线工作节点数。 | 集群唯一标识。 |
| 4 | `get_cluster_maintainer` | `cluster_id` | 获取集群当前值班维护负责人。 | 集群唯一标识。 |
| 5 | `get_cluster_k8s_version` | `cluster_id` | 读取集群容器编排内核版本。 | 集群唯一标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_cluster_uptime_days`, `get_cluster_region`, `get_cluster_node_count`, `get_cluster_maintainer`, `get_cluster_k8s_version`

### Group `ngv2_blk_002_b` (`cloud_cluster`, `table_size=5`, `target_slot=1`, `attr=uptime_days`)

- **Swap Block**: `ngv2_blk_002` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `adjacent_ascii_id`, `ellipsis_inversion`, `table_size_5`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 连续稳跑了多少天没重启过，能直接给个准数吗？目标集群就是K8C-745。
- **Missing-Arg Request (`missing_arg`)**: 连续稳跑了多少天没重启过，能直接给个准数吗？目标就是刚才聊的那套集群。
- **Gold `callable`**: `{"action": "call", "tool": "get_cluster_uptime_days", "arguments": {"cluster_id": "K8C-745"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "cluster_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_cluster_uptime_days` | `cluster_id` | 获取集群上次重启后连续运行天数。 | 集群唯一标识。 |
| 2 | `get_cluster_region` | `cluster_id` | 查询集群所在地域与可用区。 | 集群唯一标识。 |
| 3 | `get_cluster_node_count` | `cluster_id` | 查询集群当前在线工作节点数。 | 集群唯一标识。 |
| 4 | `get_cluster_maintainer` | `cluster_id` | 获取集群当前值班维护负责人。 | 集群唯一标识。 |
| 5 | `get_cluster_k8s_version` | `cluster_id` | 读取集群容器编排内核版本。 | 集群唯一标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_cluster_gpu_quota`, `get_cluster_region`, `get_cluster_node_count`, `get_cluster_maintainer`, `get_cluster_k8s_version`

### Group `ngv2_blk_003_a` (`cloud_cluster`, `table_size=3`, `target_slot=2`, `attr=region`)

- **Swap Block**: `ngv2_blk_003` | **Unseen Domain**: `True` | **Paraphrased Desc**: `True` | **Tags**: `mixed_cn_en_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_3`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 告警面板刷出4条超时、延迟飙到380毫秒，急需确认滨海-CL38部署在哪个地域可用区。
- **Missing-Arg Request (`missing_arg`)**: 告警面板刷出4条超时、延迟飙到380毫秒，急需确认出问题的那套集群部署在哪个地域可用区。
- **Gold `callable`**: `{"action": "call", "tool": "get_cluster_region", "arguments": {"cluster_id": "滨海-CL38"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "cluster_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_cluster_maintainer` | `cluster_id` | 查明集群对应的运维接口人姓名。 | 算力集群编号。 |
| 2 | `get_cluster_region` | `cluster_id` | 查看集群托管在哪个机房地域。 | 算力集群编号。 |
| 3 | `get_cluster_uptime_days` | `cluster_id` | 读取集群不间断服务了多少天。 | 算力集群编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_cluster_maintainer`, `get_cluster_node_count`, `get_cluster_uptime_days`

### Group `ngv2_blk_003_b` (`cloud_cluster`, `table_size=3`, `target_slot=2`, `attr=node_count`)

- **Swap Block**: `ngv2_blk_003` | **Unseen Domain**: `True` | **Paraphrased Desc**: `True` | **Tags**: `colloquial`, `mixed_cn_en_id`, `paraphrased_tool_desc`, `table_size_3`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 扩容脚本跑完没回显，劳驾帮看眼钱塘-CL41如今健康在线的节点总数变成多少了。
- **Missing-Arg Request (`missing_arg`)**: 扩容脚本跑完没回显，劳驾帮看眼那组机器如今健康在线的节点总数变成多少了。
- **Gold `callable`**: `{"action": "call", "tool": "get_cluster_node_count", "arguments": {"cluster_id": "钱塘-CL41"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "cluster_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_cluster_maintainer` | `cluster_id` | 查明集群对应的运维接口人姓名。 | 算力集群编号。 |
| 2 | `get_cluster_node_count` | `cluster_id` | 统计集群健康在线的机器台数。 | 算力集群编号。 |
| 3 | `get_cluster_uptime_days` | `cluster_id` | 读取集群不间断服务了多少天。 | 算力集群编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_cluster_maintainer`, `get_cluster_region`, `get_cluster_uptime_days`

### Group `ngv2_blk_004_a` (`cloud_cluster`, `table_size=4`, `target_slot=2`, `attr=k8s_version`)

- **Swap Block**: `ngv2_blk_004` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `adjacent_ascii_id`, `colloquial`, `table_size_4`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 安全团队催着填基线表，帮查下K8C-766跑的容器编排版本号呗。
- **Missing-Arg Request (`missing_arg`)**: 安全团队催着填基线表，帮查下这套线上集群跑的容器编排版本号呗。
- **Gold `callable`**: `{"action": "call", "tool": "get_cluster_k8s_version", "arguments": {"cluster_id": "K8C-766"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "cluster_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_cluster_region` | `cluster_id` | 查询集群所在地域与可用区。 | 集群唯一标识。 |
| 2 | `get_cluster_k8s_version` | `cluster_id` | 读取集群容器编排内核版本。 | 集群唯一标识。 |
| 3 | `get_cluster_uptime_days` | `cluster_id` | 获取集群上次重启后连续运行天数。 | 集群唯一标识。 |
| 4 | `get_cluster_gpu_quota` | `cluster_id` | 查询集群已分配加速卡配额上限。 | 集群唯一标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_cluster_region`, `get_cluster_maintainer`, `get_cluster_uptime_days`, `get_cluster_gpu_quota`

### Group `ngv2_blk_004_b` (`cloud_cluster`, `table_size=4`, `target_slot=2`, `attr=maintainer`)

- **Swap Block**: `ngv2_blk_004` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `adjacent_ascii_id`, `ellipsis_inversion`, `table_size_4`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 这事得找运维接口人拍板，K8C-773归哪位架构师盯着，帮忙拉一下。
- **Missing-Arg Request (`missing_arg`)**: 这事得找运维接口人拍板，这套备灾集群归哪位架构师盯着，帮忙拉一下。
- **Gold `callable`**: `{"action": "call", "tool": "get_cluster_maintainer", "arguments": {"cluster_id": "K8C-773"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "cluster_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_cluster_region` | `cluster_id` | 查询集群所在地域与可用区。 | 集群唯一标识。 |
| 2 | `get_cluster_maintainer` | `cluster_id` | 获取集群当前值班维护负责人。 | 集群唯一标识。 |
| 3 | `get_cluster_uptime_days` | `cluster_id` | 获取集群上次重启后连续运行天数。 | 集群唯一标识。 |
| 4 | `get_cluster_gpu_quota` | `cluster_id` | 查询集群已分配加速卡配额上限。 | 集群唯一标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_cluster_region`, `get_cluster_k8s_version`, `get_cluster_uptime_days`, `get_cluster_gpu_quota`

### Group `ngv2_blk_005_a` (`cloud_cluster`, `table_size=5`, `target_slot=2`, `attr=gpu_quota`)

- **Swap Block**: `ngv2_blk_005` | **Unseen Domain**: `True` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `ellipsis_inversion`, `paraphrased_tool_desc`, `table_size_5`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 加速卡总配额到底给到多少张了？我这边盯着K8C-780的排期表呢。
- **Missing-Arg Request (`missing_arg`)**: 加速卡总配额到底给到多少张了？我这边盯着这批训练集群的排期表呢。
- **Gold `callable`**: `{"action": "call", "tool": "get_cluster_gpu_quota", "arguments": {"cluster_id": "K8C-780"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "cluster_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_cluster_k8s_version` | `cluster_id` | 获取集群调度平台发行版本号。 | 算力集群编号。 |
| 2 | `get_cluster_gpu_quota` | `cluster_id` | 核对集群获批可用的显卡张数。 | 算力集群编号。 |
| 3 | `get_cluster_region` | `cluster_id` | 查看集群托管在哪个机房地域。 | 算力集群编号。 |
| 4 | `get_cluster_maintainer` | `cluster_id` | 查明集群对应的运维接口人姓名。 | 算力集群编号。 |
| 5 | `get_cluster_node_count` | `cluster_id` | 统计集群健康在线的机器台数。 | 算力集群编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_cluster_k8s_version`, `get_cluster_uptime_days`, `get_cluster_region`, `get_cluster_maintainer`, `get_cluster_node_count`

### Group `ngv2_blk_005_b` (`cloud_cluster`, `table_size=5`, `target_slot=2`, `attr=uptime_days`)

- **Swap Block**: `ngv2_blk_005` | **Unseen Domain**: `True` | **Paraphrased Desc**: `True` | **Tags**: `mixed_cn_en_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_5`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 近7天切过2回灰度、跑了15轮压测，想顺带问下前海-CL53自上次重启后连续运行几天了。
- **Missing-Arg Request (`missing_arg`)**: 近7天切过2回灰度、跑了15轮压测，想顺带问下主集群自上次重启后连续运行几天了。
- **Gold `callable`**: `{"action": "call", "tool": "get_cluster_uptime_days", "arguments": {"cluster_id": "前海-CL53"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "cluster_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_cluster_k8s_version` | `cluster_id` | 获取集群调度平台发行版本号。 | 算力集群编号。 |
| 2 | `get_cluster_uptime_days` | `cluster_id` | 读取集群不间断服务了多少天。 | 算力集群编号。 |
| 3 | `get_cluster_region` | `cluster_id` | 查看集群托管在哪个机房地域。 | 算力集群编号。 |
| 4 | `get_cluster_maintainer` | `cluster_id` | 查明集群对应的运维接口人姓名。 | 算力集群编号。 |
| 5 | `get_cluster_node_count` | `cluster_id` | 统计集群健康在线的机器台数。 | 算力集群编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_cluster_k8s_version`, `get_cluster_gpu_quota`, `get_cluster_region`, `get_cluster_maintainer`, `get_cluster_node_count`

### Group `ngv2_blk_006_a` (`cloud_cluster`, `table_size=3`, `target_slot=3`, `attr=region`)

- **Swap Block**: `ngv2_blk_006` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `adjacent_ascii_id`, `ellipsis_inversion`, `table_size_3`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 机房归属地域得先核实清楚，K8C-794落点在哪块儿帮查下。
- **Missing-Arg Request (`missing_arg`)**: 机房归属地域得先核实清楚，这套核心集群落点在哪块儿帮查下。
- **Gold `callable`**: `{"action": "call", "tool": "get_cluster_region", "arguments": {"cluster_id": "K8C-794"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "cluster_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_cluster_gpu_quota` | `cluster_id` | 查询集群已分配加速卡配额上限。 | 集群唯一标识。 |
| 2 | `get_cluster_maintainer` | `cluster_id` | 获取集群当前值班维护负责人。 | 集群唯一标识。 |
| 3 | `get_cluster_region` | `cluster_id` | 查询集群所在地域与可用区。 | 集群唯一标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_cluster_gpu_quota`, `get_cluster_maintainer`, `get_cluster_node_count`

### Group `ngv2_blk_006_b` (`cloud_cluster`, `table_size=3`, `target_slot=3`, `attr=node_count`)

- **Swap Block**: `ngv2_blk_006` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `adjacent_ascii_id`, `ellipsis_inversion`, `table_size_3`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 目前扛流量的在线节点到底剩几台？查下K8C-801给我个准话。
- **Missing-Arg Request (`missing_arg`)**: 目前扛流量的在线节点到底剩几台？查下那套边缘集群给我个准话。
- **Gold `callable`**: `{"action": "call", "tool": "get_cluster_node_count", "arguments": {"cluster_id": "K8C-801"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "cluster_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_cluster_gpu_quota` | `cluster_id` | 查询集群已分配加速卡配额上限。 | 集群唯一标识。 |
| 2 | `get_cluster_maintainer` | `cluster_id` | 获取集群当前值班维护负责人。 | 集群唯一标识。 |
| 3 | `get_cluster_node_count` | `cluster_id` | 查询集群当前在线工作节点数。 | 集群唯一标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_cluster_gpu_quota`, `get_cluster_maintainer`, `get_cluster_region`

### Group `ngv2_blk_007_a` (`cloud_cluster`, `table_size=4`, `target_slot=3`, `attr=k8s_version`)

- **Swap Block**: `ngv2_blk_007` | **Unseen Domain**: `True` | **Paraphrased Desc**: `True` | **Tags**: `mixed_cn_en_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_4`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 刚排查了5个插件冲突、翻了20页日志，还得核对下雁塔-CL62的容器调度发行版号。
- **Missing-Arg Request (`missing_arg`)**: 刚排查了5个插件冲突、翻了20页日志，还得核对下当前测试集群的容器调度发行版号。
- **Gold `callable`**: `{"action": "call", "tool": "get_cluster_k8s_version", "arguments": {"cluster_id": "雁塔-CL62"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "cluster_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_cluster_region` | `cluster_id` | 查看集群托管在哪个机房地域。 | 算力集群编号。 |
| 2 | `get_cluster_gpu_quota` | `cluster_id` | 核对集群获批可用的显卡张数。 | 算力集群编号。 |
| 3 | `get_cluster_k8s_version` | `cluster_id` | 获取集群调度平台发行版本号。 | 算力集群编号。 |
| 4 | `get_cluster_node_count` | `cluster_id` | 统计集群健康在线的机器台数。 | 算力集群编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_cluster_region`, `get_cluster_gpu_quota`, `get_cluster_maintainer`, `get_cluster_node_count`

### Group `ngv2_blk_007_b` (`cloud_cluster`, `table_size=4`, `target_slot=3`, `attr=maintainer`)

- **Swap Block**: `ngv2_blk_007` | **Unseen Domain**: `True` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_4`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 凌晨2点响了6声电话，先帮我查查K8C-815现在的维护接口人是谁。
- **Missing-Arg Request (`missing_arg`)**: 凌晨2点响了6声电话，先帮我查查报障那套集群现在的维护接口人是谁。
- **Gold `callable`**: `{"action": "call", "tool": "get_cluster_maintainer", "arguments": {"cluster_id": "K8C-815"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "cluster_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_cluster_region` | `cluster_id` | 查看集群托管在哪个机房地域。 | 算力集群编号。 |
| 2 | `get_cluster_gpu_quota` | `cluster_id` | 核对集群获批可用的显卡张数。 | 算力集群编号。 |
| 3 | `get_cluster_maintainer` | `cluster_id` | 查明集群对应的运维接口人姓名。 | 算力集群编号。 |
| 4 | `get_cluster_node_count` | `cluster_id` | 统计集群健康在线的机器台数。 | 算力集群编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_cluster_region`, `get_cluster_gpu_quota`, `get_cluster_k8s_version`, `get_cluster_node_count`

### Group `ngv2_blk_008_a` (`cloud_cluster`, `table_size=5`, `target_slot=3`, `attr=gpu_quota`)

- **Swap Block**: `ngv2_blk_008` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `adjacent_ascii_id`, `colloquial`, `table_size_5`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 老板刚在群里问K8C-822一共分了多少显卡配额，麻烦火速帮查下。
- **Missing-Arg Request (`missing_arg`)**: 老板刚在群里问新申请的集群一共分了多少显卡配额，麻烦火速帮查下。
- **Gold `callable`**: `{"action": "call", "tool": "get_cluster_gpu_quota", "arguments": {"cluster_id": "K8C-822"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "cluster_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_cluster_maintainer` | `cluster_id` | 获取集群当前值班维护负责人。 | 集群唯一标识。 |
| 2 | `get_cluster_node_count` | `cluster_id` | 查询集群当前在线工作节点数。 | 集群唯一标识。 |
| 3 | `get_cluster_gpu_quota` | `cluster_id` | 查询集群已分配加速卡配额上限。 | 集群唯一标识。 |
| 4 | `get_cluster_k8s_version` | `cluster_id` | 读取集群容器编排内核版本。 | 集群唯一标识。 |
| 5 | `get_cluster_region` | `cluster_id` | 查询集群所在地域与可用区。 | 集群唯一标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_cluster_maintainer`, `get_cluster_node_count`, `get_cluster_uptime_days`, `get_cluster_k8s_version`, `get_cluster_region`

### Group `ngv2_blk_008_b` (`cloud_cluster`, `table_size=5`, `target_slot=3`, `attr=uptime_days`)

- **Swap Block**: `ngv2_blk_008` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `colloquial`, `mixed_cn_en_id`, `table_size_5`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 顺手帮我瞄一眼鹿城-CL71不间断运行了多少天，写周报要填。
- **Missing-Arg Request (`missing_arg`)**: 顺手帮我瞄一眼那套生产集群不间断运行了多少天，写周报要填。
- **Gold `callable`**: `{"action": "call", "tool": "get_cluster_uptime_days", "arguments": {"cluster_id": "鹿城-CL71"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "cluster_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_cluster_maintainer` | `cluster_id` | 获取集群当前值班维护负责人。 | 集群唯一标识。 |
| 2 | `get_cluster_node_count` | `cluster_id` | 查询集群当前在线工作节点数。 | 集群唯一标识。 |
| 3 | `get_cluster_uptime_days` | `cluster_id` | 获取集群上次重启后连续运行天数。 | 集群唯一标识。 |
| 4 | `get_cluster_k8s_version` | `cluster_id` | 读取集群容器编排内核版本。 | 集群唯一标识。 |
| 5 | `get_cluster_region` | `cluster_id` | 查询集群所在地域与可用区。 | 集群唯一标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_cluster_maintainer`, `get_cluster_node_count`, `get_cluster_gpu_quota`, `get_cluster_k8s_version`, `get_cluster_region`

### Group `ngv2_blk_009_a` (`parcel_dispatch`, `table_size=3`, `target_slot=1`, `attr=carrier`)

- **Swap Block**: `ngv2_blk_009` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `adjacent_ascii_id`, `colloquial`, `table_size_3`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 客户刚打来催件，顺手帮我查下WBL-836是哪家物流公司承运的。
- **Missing-Arg Request (`missing_arg`)**: 客户刚打来催件，顺手帮我查下这票加急件是哪家物流公司承运的。
- **Gold `callable`**: `{"action": "call", "tool": "get_parcel_carrier", "arguments": {"waybill_id": "WBL-836"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "waybill_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_parcel_carrier` | `waybill_id` | 查询运单承运的物流公司名称。 | 快件运单编号。 |
| 2 | `get_parcel_signed_by` | `waybill_id` | 读取运单妥投后登记的签收人。 | 快件运单编号。 |
| 3 | `get_parcel_current_hub` | `waybill_id` | 查询运单最近扫描的分拨中转站。 | 快件运单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_parcel_weight_kg`, `get_parcel_signed_by`, `get_parcel_current_hub`

### Group `ngv2_blk_009_b` (`parcel_dispatch`, `table_size=3`, `target_slot=1`, `attr=weight_kg`)

- **Swap Block**: `ngv2_blk_009` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `adjacent_ascii_id`, `multi_distractor_nums`, `table_size_3`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 对账单差了3笔运费、核了40分钟，先帮调一下WBL-843揽收称重时的毛重公斤数。
- **Missing-Arg Request (`missing_arg`)**: 对账单差了3笔运费、核了40分钟，先帮调一下那票大货揽收称重时的毛重公斤数。
- **Gold `callable`**: `{"action": "call", "tool": "get_parcel_weight_kg", "arguments": {"waybill_id": "WBL-843"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "waybill_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_parcel_weight_kg` | `waybill_id` | 获取运单揽收称重毛重（千克）。 | 快件运单编号。 |
| 2 | `get_parcel_signed_by` | `waybill_id` | 读取运单妥投后登记的签收人。 | 快件运单编号。 |
| 3 | `get_parcel_current_hub` | `waybill_id` | 查询运单最近扫描的分拨中转站。 | 快件运单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_parcel_carrier`, `get_parcel_signed_by`, `get_parcel_current_hub`

### Group `ngv2_blk_010_a` (`parcel_dispatch`, `table_size=4`, `target_slot=4`, `attr=current_hub`)

- **Swap Block**: `ngv2_blk_010` | **Unseen Domain**: `True` | **Paraphrased Desc**: `True` | **Tags**: `ellipsis_inversion`, `mixed_cn_en_id`, `paraphrased_tool_desc`, `table_size_4`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 三天没挪窝了，现在卡在哪个分拨中转站点来着？单子是临港-YD80。
- **Missing-Arg Request (`missing_arg`)**: 三天没挪窝了，现在卡在哪个分拨中转站点来着？就是前天发出的那票货。
- **Gold `callable`**: `{"action": "call", "tool": "get_parcel_current_hub", "arguments": {"waybill_id": "临港-YD80"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "waybill_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_parcel_temp_mode` | `waybill_id` | 确认这票货走普通干线还是冷链。 | 包裹物流单号。 |
| 2 | `get_parcel_carrier` | `waybill_id` | 查看这票货由哪家快递承运派送。 | 包裹物流单号。 |
| 3 | `get_parcel_weight_kg` | `waybill_id` | 核对这票货过秤后的实际公斤数。 | 包裹物流单号。 |
| 4 | `get_parcel_current_hub` | `waybill_id` | 定位这票货停留在哪个转运中心。 | 包裹物流单号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_parcel_temp_mode`, `get_parcel_carrier`, `get_parcel_weight_kg`, `get_parcel_eta_window`

### Group `ngv2_blk_010_b` (`parcel_dispatch`, `table_size=4`, `target_slot=4`, `attr=eta_window`)

- **Swap Block**: `ngv2_blk_010` | **Unseen Domain**: `True` | **Paraphrased Desc**: `True` | **Tags**: `colloquial`, `mixed_cn_en_id`, `paraphrased_tool_desc`, `table_size_4`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 收件方急着安排卸货，能帮看下渝北-YD83预计哪个时段能送到不？
- **Missing-Arg Request (`missing_arg`)**: 收件方急着安排卸货，能帮看下这批生鲜件预计哪个时段能送到不？
- **Gold `callable`**: `{"action": "call", "tool": "get_parcel_eta_window", "arguments": {"waybill_id": "渝北-YD83"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "waybill_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_parcel_temp_mode` | `waybill_id` | 确认这票货走普通干线还是冷链。 | 包裹物流单号。 |
| 2 | `get_parcel_carrier` | `waybill_id` | 查看这票货由哪家快递承运派送。 | 包裹物流单号。 |
| 3 | `get_parcel_weight_kg` | `waybill_id` | 核对这票货过秤后的实际公斤数。 | 包裹物流单号。 |
| 4 | `get_parcel_eta_window` | `waybill_id` | 查这票货预计哪个时间窗送达。 | 包裹物流单号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_parcel_temp_mode`, `get_parcel_carrier`, `get_parcel_weight_kg`, `get_parcel_current_hub`

### Group `ngv2_blk_011_a` (`parcel_dispatch`, `table_size=5`, `target_slot=4`, `attr=temp_mode`)

- **Swap Block**: `ngv2_blk_011` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `mixed_cn_en_id`, `multi_distractor_nums`, `table_size_5`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 冷库刚清点完180箱、室外飙到36度，赶紧确认南山-YD86走的温控等级是哪种。
- **Missing-Arg Request (`missing_arg`)**: 冷库刚清点完180箱、室外飙到36度，赶紧确认这批药品包裹走的温控等级是哪种。
- **Gold `callable`**: `{"action": "call", "tool": "get_parcel_temp_mode", "arguments": {"waybill_id": "南山-YD86"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "waybill_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_parcel_current_hub` | `waybill_id` | 查询运单最近扫描的分拨中转站。 | 快件运单编号。 |
| 2 | `get_parcel_eta_window` | `waybill_id` | 获取运单系统测算的预计送达时段。 | 快件运单编号。 |
| 3 | `get_parcel_carrier` | `waybill_id` | 查询运单承运的物流公司名称。 | 快件运单编号。 |
| 4 | `get_parcel_temp_mode` | `waybill_id` | 查询运单全程要求的温控等级。 | 快件运单编号。 |
| 5 | `get_parcel_weight_kg` | `waybill_id` | 获取运单揽收称重毛重（千克）。 | 快件运单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_parcel_current_hub`, `get_parcel_eta_window`, `get_parcel_carrier`, `get_parcel_signed_by`, `get_parcel_weight_kg`

### Group `ngv2_blk_011_b` (`parcel_dispatch`, `table_size=5`, `target_slot=4`, `attr=signed_by`)

- **Swap Block**: `ngv2_blk_011` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `adjacent_ascii_id`, `ellipsis_inversion`, `table_size_5`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 到底是谁代收签字的？前台说没印象，帮查下WBL-871的签收人。
- **Missing-Arg Request (`missing_arg`)**: 到底是谁代收签字的？前台说没印象，帮查下昨天妥投那票件的签收人。
- **Gold `callable`**: `{"action": "call", "tool": "get_parcel_signed_by", "arguments": {"waybill_id": "WBL-871"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "waybill_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_parcel_current_hub` | `waybill_id` | 查询运单最近扫描的分拨中转站。 | 快件运单编号。 |
| 2 | `get_parcel_eta_window` | `waybill_id` | 获取运单系统测算的预计送达时段。 | 快件运单编号。 |
| 3 | `get_parcel_carrier` | `waybill_id` | 查询运单承运的物流公司名称。 | 快件运单编号。 |
| 4 | `get_parcel_signed_by` | `waybill_id` | 读取运单妥投后登记的签收人。 | 快件运单编号。 |
| 5 | `get_parcel_weight_kg` | `waybill_id` | 获取运单揽收称重毛重（千克）。 | 快件运单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_parcel_current_hub`, `get_parcel_eta_window`, `get_parcel_carrier`, `get_parcel_temp_mode`, `get_parcel_weight_kg`

### Group `ngv2_blk_012_a` (`parcel_dispatch`, `table_size=3`, `target_slot=2`, `attr=carrier`)

- **Swap Block**: `ngv2_blk_012` | **Unseen Domain**: `True` | **Paraphrased Desc**: `True` | **Tags**: `mixed_cn_en_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_3`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 上午10点发过2轮提醒、仓里积压了50件，先核实滨海-YD92交给了哪家快递承运商。
- **Missing-Arg Request (`missing_arg`)**: 上午10点发过2轮提醒、仓里积压了50件，先核实这单外省件交给了哪家快递承运商。
- **Gold `callable`**: `{"action": "call", "tool": "get_parcel_carrier", "arguments": {"waybill_id": "滨海-YD92"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "waybill_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_parcel_eta_window` | `waybill_id` | 查这票货预计哪个时间窗送达。 | 包裹物流单号。 |
| 2 | `get_parcel_carrier` | `waybill_id` | 查看这票货由哪家快递承运派送。 | 包裹物流单号。 |
| 3 | `get_parcel_signed_by` | `waybill_id` | 查明这票货最终由谁签收。 | 包裹物流单号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_parcel_eta_window`, `get_parcel_weight_kg`, `get_parcel_signed_by`

### Group `ngv2_blk_012_b` (`parcel_dispatch`, `table_size=3`, `target_slot=2`, `attr=weight_kg`)

- **Swap Block**: `ngv2_blk_012` | **Unseen Domain**: `True` | **Paraphrased Desc**: `True` | **Tags**: `colloquial`, `mixed_cn_en_id`, `paraphrased_tool_desc`, `table_size_3`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 运费看着有点偏高，劳驾帮瞅眼钱塘-YD95过秤登记的重量到底几公斤。
- **Missing-Arg Request (`missing_arg`)**: 运费看着有点偏高，劳驾帮瞅眼那箱样品过秤登记的重量到底几公斤。
- **Gold `callable`**: `{"action": "call", "tool": "get_parcel_weight_kg", "arguments": {"waybill_id": "钱塘-YD95"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "waybill_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_parcel_eta_window` | `waybill_id` | 查这票货预计哪个时间窗送达。 | 包裹物流单号。 |
| 2 | `get_parcel_weight_kg` | `waybill_id` | 核对这票货过秤后的实际公斤数。 | 包裹物流单号。 |
| 3 | `get_parcel_signed_by` | `waybill_id` | 查明这票货最终由谁签收。 | 包裹物流单号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_parcel_eta_window`, `get_parcel_carrier`, `get_parcel_signed_by`

### Group `ngv2_blk_013_a` (`parcel_dispatch`, `table_size=4`, `target_slot=1`, `attr=current_hub`)

- **Swap Block**: `ngv2_blk_013` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `adjacent_ascii_id`, `colloquial`, `table_size_4`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 帮我瞄一下WBL-892眼下停在哪个集散转运中心了呗。
- **Missing-Arg Request (`missing_arg`)**: 帮我瞄一下客户催的那票货眼下停在哪个集散转运中心了呗。
- **Gold `callable`**: `{"action": "call", "tool": "get_parcel_current_hub", "arguments": {"waybill_id": "WBL-892"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "waybill_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_parcel_current_hub` | `waybill_id` | 查询运单最近扫描的分拨中转站。 | 快件运单编号。 |
| 2 | `get_parcel_carrier` | `waybill_id` | 查询运单承运的物流公司名称。 | 快件运单编号。 |
| 3 | `get_parcel_temp_mode` | `waybill_id` | 查询运单全程要求的温控等级。 | 快件运单编号。 |
| 4 | `get_parcel_weight_kg` | `waybill_id` | 获取运单揽收称重毛重（千克）。 | 快件运单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_parcel_eta_window`, `get_parcel_carrier`, `get_parcel_temp_mode`, `get_parcel_weight_kg`

### Group `ngv2_blk_013_b` (`parcel_dispatch`, `table_size=4`, `target_slot=1`, `attr=eta_window`)

- **Swap Block**: `ngv2_blk_013` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `adjacent_ascii_id`, `ellipsis_inversion`, `table_size_4`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 大概什么时间窗能到收件人手里，帮拉一下WBL-899的预计送达时段。
- **Missing-Arg Request (`missing_arg`)**: 大概什么时间窗能到收件人手里，帮拉一下这票同城件的预计送达时段。
- **Gold `callable`**: `{"action": "call", "tool": "get_parcel_eta_window", "arguments": {"waybill_id": "WBL-899"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "waybill_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_parcel_eta_window` | `waybill_id` | 获取运单系统测算的预计送达时段。 | 快件运单编号。 |
| 2 | `get_parcel_carrier` | `waybill_id` | 查询运单承运的物流公司名称。 | 快件运单编号。 |
| 3 | `get_parcel_temp_mode` | `waybill_id` | 查询运单全程要求的温控等级。 | 快件运单编号。 |
| 4 | `get_parcel_weight_kg` | `waybill_id` | 获取运单揽收称重毛重（千克）。 | 快件运单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_parcel_current_hub`, `get_parcel_carrier`, `get_parcel_temp_mode`, `get_parcel_weight_kg`

### Group `ngv2_blk_014_a` (`parcel_dispatch`, `table_size=5`, `target_slot=5`, `attr=temp_mode`)

- **Swap Block**: `ngv2_blk_014` | **Unseen Domain**: `True` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `ellipsis_inversion`, `paraphrased_tool_desc`, `table_size_5`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 走的是常温干线还是冷链温区？我这边要核对WBL-906的温控要求。
- **Missing-Arg Request (`missing_arg`)**: 走的是常温干线还是冷链温区？我这边要核对刚入库那票货的温控要求。
- **Gold `callable`**: `{"action": "call", "tool": "get_parcel_temp_mode", "arguments": {"waybill_id": "WBL-906"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "waybill_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_parcel_current_hub` | `waybill_id` | 定位这票货停留在哪个转运中心。 | 包裹物流单号。 |
| 2 | `get_parcel_eta_window` | `waybill_id` | 查这票货预计哪个时间窗送达。 | 包裹物流单号。 |
| 3 | `get_parcel_carrier` | `waybill_id` | 查看这票货由哪家快递承运派送。 | 包裹物流单号。 |
| 4 | `get_parcel_weight_kg` | `waybill_id` | 核对这票货过秤后的实际公斤数。 | 包裹物流单号。 |
| 5 | `get_parcel_temp_mode` | `waybill_id` | 确认这票货走普通干线还是冷链。 | 包裹物流单号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_parcel_current_hub`, `get_parcel_eta_window`, `get_parcel_carrier`, `get_parcel_weight_kg`, `get_parcel_signed_by`

### Group `ngv2_blk_014_b` (`parcel_dispatch`, `table_size=5`, `target_slot=5`, `attr=signed_by`)

- **Swap Block**: `ngv2_blk_014` | **Unseen Domain**: `True` | **Paraphrased Desc**: `True` | **Tags**: `mixed_cn_en_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_5`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 客服回访了2通电话、隔了14小时还没结案，帮忙查下前海-YD107最后登记的签收人姓名。
- **Missing-Arg Request (`missing_arg`)**: 客服回访了2通电话、隔了14小时还没结案，帮忙查下已签收那单最后登记的签收人姓名。
- **Gold `callable`**: `{"action": "call", "tool": "get_parcel_signed_by", "arguments": {"waybill_id": "前海-YD107"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "waybill_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_parcel_current_hub` | `waybill_id` | 定位这票货停留在哪个转运中心。 | 包裹物流单号。 |
| 2 | `get_parcel_eta_window` | `waybill_id` | 查这票货预计哪个时间窗送达。 | 包裹物流单号。 |
| 3 | `get_parcel_carrier` | `waybill_id` | 查看这票货由哪家快递承运派送。 | 包裹物流单号。 |
| 4 | `get_parcel_weight_kg` | `waybill_id` | 核对这票货过秤后的实际公斤数。 | 包裹物流单号。 |
| 5 | `get_parcel_signed_by` | `waybill_id` | 查明这票货最终由谁签收。 | 包裹物流单号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_parcel_current_hub`, `get_parcel_eta_window`, `get_parcel_carrier`, `get_parcel_weight_kg`, `get_parcel_temp_mode`

### Group `ngv2_blk_015_a` (`parcel_dispatch`, `table_size=3`, `target_slot=3`, `attr=carrier`)

- **Swap Block**: `ngv2_blk_015` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `adjacent_ascii_id`, `ellipsis_inversion`, `table_size_3`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 承运的物流公司得先对上号，WBL-920是哪家拉走的帮查下。
- **Missing-Arg Request (`missing_arg`)**: 承运的物流公司得先对上号，那批加急件是哪家拉走的帮查下。
- **Gold `callable`**: `{"action": "call", "tool": "get_parcel_carrier", "arguments": {"waybill_id": "WBL-920"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "waybill_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_parcel_eta_window` | `waybill_id` | 获取运单系统测算的预计送达时段。 | 快件运单编号。 |
| 2 | `get_parcel_current_hub` | `waybill_id` | 查询运单最近扫描的分拨中转站。 | 快件运单编号。 |
| 3 | `get_parcel_carrier` | `waybill_id` | 查询运单承运的物流公司名称。 | 快件运单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_parcel_eta_window`, `get_parcel_current_hub`, `get_parcel_weight_kg`

### Group `ngv2_blk_015_b` (`parcel_dispatch`, `table_size=3`, `target_slot=3`, `attr=weight_kg`)

- **Swap Block**: `ngv2_blk_015` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `adjacent_ascii_id`, `ellipsis_inversion`, `table_size_3`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 计费毛重到底称出多少千克？帮查查WBL-927的称重记录。
- **Missing-Arg Request (`missing_arg`)**: 计费毛重到底称出多少千克？帮查查退回来的那个包裹的称重记录。
- **Gold `callable`**: `{"action": "call", "tool": "get_parcel_weight_kg", "arguments": {"waybill_id": "WBL-927"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "waybill_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_parcel_eta_window` | `waybill_id` | 获取运单系统测算的预计送达时段。 | 快件运单编号。 |
| 2 | `get_parcel_current_hub` | `waybill_id` | 查询运单最近扫描的分拨中转站。 | 快件运单编号。 |
| 3 | `get_parcel_weight_kg` | `waybill_id` | 获取运单揽收称重毛重（千克）。 | 快件运单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_parcel_eta_window`, `get_parcel_current_hub`, `get_parcel_carrier`

### Group `ngv2_blk_016_a` (`parcel_dispatch`, `table_size=4`, `target_slot=2`, `attr=current_hub`)

- **Swap Block**: `ngv2_blk_016` | **Unseen Domain**: `True` | **Paraphrased Desc**: `True` | **Tags**: `mixed_cn_en_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_4`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 路上耽搁了28小时、绕过3个省界，帮查下雁塔-YD116最近扫在哪个分拨中转站点。
- **Missing-Arg Request (`missing_arg`)**: 路上耽搁了28小时、绕过3个省界，帮查下那票跨省快件最近扫在哪个分拨中转站点。
- **Gold `callable`**: `{"action": "call", "tool": "get_parcel_current_hub", "arguments": {"waybill_id": "雁塔-YD116"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "waybill_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_parcel_temp_mode` | `waybill_id` | 确认这票货走普通干线还是冷链。 | 包裹物流单号。 |
| 2 | `get_parcel_current_hub` | `waybill_id` | 定位这票货停留在哪个转运中心。 | 包裹物流单号。 |
| 3 | `get_parcel_weight_kg` | `waybill_id` | 核对这票货过秤后的实际公斤数。 | 包裹物流单号。 |
| 4 | `get_parcel_signed_by` | `waybill_id` | 查明这票货最终由谁签收。 | 包裹物流单号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_parcel_temp_mode`, `get_parcel_eta_window`, `get_parcel_weight_kg`, `get_parcel_signed_by`

### Group `ngv2_blk_016_b` (`parcel_dispatch`, `table_size=4`, `target_slot=2`, `attr=eta_window`)

- **Swap Block**: `ngv2_blk_016` | **Unseen Domain**: `True` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_4`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 门店排了4名理货员、等了55分钟，快帮查下WBL-941系统给的预计送达时间窗。
- **Missing-Arg Request (`missing_arg`)**: 门店排了4名理货员、等了55分钟，快帮查下这批补货单系统给的预计送达时间窗。
- **Gold `callable`**: `{"action": "call", "tool": "get_parcel_eta_window", "arguments": {"waybill_id": "WBL-941"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "waybill_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_parcel_temp_mode` | `waybill_id` | 确认这票货走普通干线还是冷链。 | 包裹物流单号。 |
| 2 | `get_parcel_eta_window` | `waybill_id` | 查这票货预计哪个时间窗送达。 | 包裹物流单号。 |
| 3 | `get_parcel_weight_kg` | `waybill_id` | 核对这票货过秤后的实际公斤数。 | 包裹物流单号。 |
| 4 | `get_parcel_signed_by` | `waybill_id` | 查明这票货最终由谁签收。 | 包裹物流单号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_parcel_temp_mode`, `get_parcel_current_hub`, `get_parcel_weight_kg`, `get_parcel_signed_by`

### Group `ngv2_blk_017_a` (`parcel_dispatch`, `table_size=5`, `target_slot=1`, `attr=temp_mode`)

- **Swap Block**: `ngv2_blk_017` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `adjacent_ascii_id`, `colloquial`, `table_size_5`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 质检同事问WBL-948全程用的是哪种温控等级，麻烦顺手查下。
- **Missing-Arg Request (`missing_arg`)**: 质检同事问这批试剂运单全程用的是哪种温控等级，麻烦顺手查下。
- **Gold `callable`**: `{"action": "call", "tool": "get_parcel_temp_mode", "arguments": {"waybill_id": "WBL-948"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "waybill_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_parcel_temp_mode` | `waybill_id` | 查询运单全程要求的温控等级。 | 快件运单编号。 |
| 2 | `get_parcel_eta_window` | `waybill_id` | 获取运单系统测算的预计送达时段。 | 快件运单编号。 |
| 3 | `get_parcel_carrier` | `waybill_id` | 查询运单承运的物流公司名称。 | 快件运单编号。 |
| 4 | `get_parcel_current_hub` | `waybill_id` | 查询运单最近扫描的分拨中转站。 | 快件运单编号。 |
| 5 | `get_parcel_weight_kg` | `waybill_id` | 获取运单揽收称重毛重（千克）。 | 快件运单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_parcel_signed_by`, `get_parcel_eta_window`, `get_parcel_carrier`, `get_parcel_current_hub`, `get_parcel_weight_kg`

### Group `ngv2_blk_017_b` (`parcel_dispatch`, `table_size=5`, `target_slot=1`, `attr=signed_by`)

- **Swap Block**: `ngv2_blk_017` | **Unseen Domain**: `True` | **Paraphrased Desc**: `False` | **Tags**: `colloquial`, `mixed_cn_en_id`, `table_size_5`, `unseen_domain`
- **Complete Request (`callable` & `missing_tool`)**: 麻烦帮看下鹿城-YD125最终是谁签的字，客户说没拿到件。
- **Missing-Arg Request (`missing_arg`)**: 麻烦帮看下上周发的那个件最终是谁签的字，客户说没拿到件。
- **Gold `callable`**: `{"action": "call", "tool": "get_parcel_signed_by", "arguments": {"waybill_id": "鹿城-YD125"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "waybill_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_parcel_signed_by` | `waybill_id` | 读取运单妥投后登记的签收人。 | 快件运单编号。 |
| 2 | `get_parcel_eta_window` | `waybill_id` | 获取运单系统测算的预计送达时段。 | 快件运单编号。 |
| 3 | `get_parcel_carrier` | `waybill_id` | 查询运单承运的物流公司名称。 | 快件运单编号。 |
| 4 | `get_parcel_current_hub` | `waybill_id` | 查询运单最近扫描的分拨中转站。 | 快件运单编号。 |
| 5 | `get_parcel_weight_kg` | `waybill_id` | 获取运单揽收称重毛重（千克）。 | 快件运单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_parcel_temp_mode`, `get_parcel_eta_window`, `get_parcel_carrier`, `get_parcel_current_hub`, `get_parcel_weight_kg`

### Group `ngv2_blk_018_a` (`build_task`, `table_size=3`, `target_slot=1`, `attr=status`)

- **Swap Block**: `ngv2_blk_018` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `colloquial`, `paraphrased_tool_desc`, `table_size_3`
- **Complete Request (`callable` & `missing_tool`)**: 群里催着上线呢，顺手帮瞅眼BLD-962现在跑成什么状态了。
- **Missing-Arg Request (`missing_arg`)**: 群里催着上线呢，顺手帮瞅眼刚点的那条流水线现在跑成什么状态了。
- **Gold `callable`**: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "BLD-962"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "task_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_build_status` | `task_id` | 看下流水线作业当前运行阶段与结果。 | 流水线作业代码。 |
| 2 | `get_build_branch` | `task_id` | 确认流水线作业拉取的源码分支。 | 流水线作业代码。 |
| 3 | `get_build_owner` | `task_id` | 查明流水线作业由哪位工程师发起。 | 流水线作业代码。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_build_duration`, `get_build_branch`, `get_build_owner`

### Group `ngv2_blk_018_b` (`build_task`, `table_size=3`, `target_slot=1`, `attr=duration`)

- **Swap Block**: `ngv2_blk_018` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `mixed_cn_en_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_3`
- **Complete Request (`callable` & `missing_tool`)**: 连着失败2回、机器排了19分钟队，帮算算京西-CI131从头到尾跑完一共耗了多久。
- **Missing-Arg Request (`missing_arg`)**: 连着失败2回、机器排了19分钟队，帮算算那条编译作业从头到尾跑完一共耗了多久。
- **Gold `callable`**: `{"action": "call", "tool": "get_build_duration", "arguments": {"task_id": "京西-CI131"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "task_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_build_duration` | `task_id` | 统计流水线作业启动到结束总耗时。 | 流水线作业代码。 |
| 2 | `get_build_branch` | `task_id` | 确认流水线作业拉取的源码分支。 | 流水线作业代码。 |
| 3 | `get_build_owner` | `task_id` | 查明流水线作业由哪位工程师发起。 | 流水线作业代码。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_build_status`, `get_build_branch`, `get_build_owner`

### Group `ngv2_blk_019_a` (`build_task`, `table_size=4`, `target_slot=3`, `attr=branch`)

- **Swap Block**: `ngv2_blk_019` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `ellipsis_inversion`, `paraphrased_tool_desc`, `table_size_4`
- **Complete Request (`callable` & `missing_tool`)**: 拉错代码就麻烦了，绑定的源码分支名到底叫啥？帮查下BLD-976。
- **Missing-Arg Request (`missing_arg`)**: 拉错代码就麻烦了，绑定的源码分支名到底叫啥？帮查下刚才跑的那条构建作业。
- **Gold `callable`**: `{"action": "call", "tool": "get_build_branch", "arguments": {"task_id": "BLD-976"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "task_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_build_duration` | `task_id` | 统计流水线作业启动到结束总耗时。 | 流水线作业代码。 |
| 2 | `get_build_owner` | `task_id` | 查明流水线作业由哪位工程师发起。 | 流水线作业代码。 |
| 3 | `get_build_branch` | `task_id` | 确认流水线作业拉取的源码分支。 | 流水线作业代码。 |
| 4 | `get_build_trigger_source` | `task_id` | 查看流水线作业的触发事件来源。 | 流水线作业代码。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_build_duration`, `get_build_owner`, `get_build_exit_code`, `get_build_trigger_source`

### Group `ngv2_blk_019_b` (`build_task`, `table_size=4`, `target_slot=3`, `attr=exit_code`)

- **Swap Block**: `ngv2_blk_019` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `colloquial`, `mixed_cn_en_id`, `paraphrased_tool_desc`, `table_size_4`
- **Complete Request (`callable` & `missing_tool`)**: 日志里红了一大片，劳驾帮我拉下渝北-CI137进程结束时的退出码数字。
- **Missing-Arg Request (`missing_arg`)**: 日志里红了一大片，劳驾帮我拉下挂掉那条流水线进程结束时的退出码数字。
- **Gold `callable`**: `{"action": "call", "tool": "get_build_exit_code", "arguments": {"task_id": "渝北-CI137"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "task_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_build_duration` | `task_id` | 统计流水线作业启动到结束总耗时。 | 流水线作业代码。 |
| 2 | `get_build_owner` | `task_id` | 查明流水线作业由哪位工程师发起。 | 流水线作业代码。 |
| 3 | `get_build_exit_code` | `task_id` | 读取流水线作业进程的退出状态码。 | 流水线作业代码。 |
| 4 | `get_build_trigger_source` | `task_id` | 查看流水线作业的触发事件来源。 | 流水线作业代码。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_build_duration`, `get_build_owner`, `get_build_branch`, `get_build_trigger_source`

### Group `ngv2_blk_020_a` (`build_task`, `table_size=5`, `target_slot=2`, `attr=owner`)

- **Swap Block**: `ngv2_blk_020` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `ellipsis_inversion`, `mixed_cn_en_id`, `paraphrased_tool_desc`, `table_size_5`
- **Complete Request (`callable` & `missing_tool`)**: 这条卡住打包机的流水线究竟是谁发起认领的？编号是南山-CI140。
- **Missing-Arg Request (`missing_arg`)**: 这条卡住打包机的流水线究竟是谁发起认领的？就是排在最前面那个任务。
- **Gold `callable`**: `{"action": "call", "tool": "get_build_owner", "arguments": {"task_id": "南山-CI140"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "task_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_build_branch` | `task_id` | 确认流水线作业拉取的源码分支。 | 流水线作业代码。 |
| 2 | `get_build_owner` | `task_id` | 查明流水线作业由哪位工程师发起。 | 流水线作业代码。 |
| 3 | `get_build_exit_code` | `task_id` | 读取流水线作业进程的退出状态码。 | 流水线作业代码。 |
| 4 | `get_build_status` | `task_id` | 看下流水线作业当前运行阶段与结果。 | 流水线作业代码。 |
| 5 | `get_build_duration` | `task_id` | 统计流水线作业启动到结束总耗时。 | 流水线作业代码。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_build_branch`, `get_build_trigger_source`, `get_build_exit_code`, `get_build_status`, `get_build_duration`

### Group `ngv2_blk_020_b` (`build_task`, `table_size=5`, `target_slot=2`, `attr=trigger_source`)

- **Swap Block**: `ngv2_blk_020` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_5`
- **Complete Request (`callable` & `missing_tool`)**: 半夜3点突然冒出5条构建记录，先帮我查查BLD-997是什么事件触发起来的。
- **Missing-Arg Request (`missing_arg`)**: 半夜3点突然冒出5条构建记录，先帮我查查异常那条作业是什么事件触发起来的。
- **Gold `callable`**: `{"action": "call", "tool": "get_build_trigger_source", "arguments": {"task_id": "BLD-997"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "task_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_build_branch` | `task_id` | 确认流水线作业拉取的源码分支。 | 流水线作业代码。 |
| 2 | `get_build_trigger_source` | `task_id` | 查看流水线作业的触发事件来源。 | 流水线作业代码。 |
| 3 | `get_build_exit_code` | `task_id` | 读取流水线作业进程的退出状态码。 | 流水线作业代码。 |
| 4 | `get_build_status` | `task_id` | 看下流水线作业当前运行阶段与结果。 | 流水线作业代码。 |
| 5 | `get_build_duration` | `task_id` | 统计流水线作业启动到结束总耗时。 | 流水线作业代码。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_build_branch`, `get_build_owner`, `get_build_exit_code`, `get_build_status`, `get_build_duration`

### Group `ngv2_blk_021_a` (`build_task`, `table_size=3`, `target_slot=2`, `attr=status`)

- **Swap Block**: `ngv2_blk_021` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `mixed_cn_en_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_3`
- **Complete Request (`callable` & `missing_tool`)**: 等了32分钟、刷了4遍看板还没变绿，帮忙看下滨海-CI146眼下跑在什么阶段了。
- **Missing-Arg Request (`missing_arg`)**: 等了32分钟、刷了4遍看板还没变绿，帮忙看下主干那条构建任务眼下跑在什么阶段了。
- **Gold `callable`**: `{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "滨海-CI146"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "task_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_build_exit_code` | `task_id` | 读取流水线作业进程的退出状态码。 | 流水线作业代码。 |
| 2 | `get_build_status` | `task_id` | 看下流水线作业当前运行阶段与结果。 | 流水线作业代码。 |
| 3 | `get_build_branch` | `task_id` | 确认流水线作业拉取的源码分支。 | 流水线作业代码。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_build_exit_code`, `get_build_duration`, `get_build_branch`

### Group `ngv2_blk_021_b` (`build_task`, `table_size=3`, `target_slot=2`, `attr=duration`)

- **Swap Block**: `ngv2_blk_021` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `ellipsis_inversion`, `paraphrased_tool_desc`, `table_size_3`
- **Complete Request (`callable` & `missing_tool`)**: 总耗时怎么比平时翻了一倍？帮把BLD-1011的完整运行时长拉出来看看。
- **Missing-Arg Request (`missing_arg`)**: 总耗时怎么比平时翻了一倍？帮把昨晚跑的那条打包作业的完整运行时长拉出来看看。
- **Gold `callable`**: `{"action": "call", "tool": "get_build_duration", "arguments": {"task_id": "BLD-1011"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "task_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_build_exit_code` | `task_id` | 读取流水线作业进程的退出状态码。 | 流水线作业代码。 |
| 2 | `get_build_duration` | `task_id` | 统计流水线作业启动到结束总耗时。 | 流水线作业代码。 |
| 3 | `get_build_branch` | `task_id` | 确认流水线作业拉取的源码分支。 | 流水线作业代码。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_build_exit_code`, `get_build_status`, `get_build_branch`

### Group `ngv2_blk_022_a` (`build_task`, `table_size=4`, `target_slot=4`, `attr=branch`)

- **Swap Block**: `ngv2_blk_022` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `colloquial`, `mixed_cn_en_id`, `paraphrased_tool_desc`, `table_size_4`
- **Complete Request (`callable` & `missing_tool`)**: 发版前再复核一遍，帮咱看眼天府-CI152拉的是仓库里哪个分支呗。
- **Missing-Arg Request (`missing_arg`)**: 发版前再复核一遍，帮咱看眼这条待发布流水线拉的是仓库里哪个分支呗。
- **Gold `callable`**: `{"action": "call", "tool": "get_build_branch", "arguments": {"task_id": "天府-CI152"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "task_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_build_duration` | `task_id` | 统计流水线作业启动到结束总耗时。 | 流水线作业代码。 |
| 2 | `get_build_owner` | `task_id` | 查明流水线作业由哪位工程师发起。 | 流水线作业代码。 |
| 3 | `get_build_status` | `task_id` | 看下流水线作业当前运行阶段与结果。 | 流水线作业代码。 |
| 4 | `get_build_branch` | `task_id` | 确认流水线作业拉取的源码分支。 | 流水线作业代码。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_build_duration`, `get_build_owner`, `get_build_status`, `get_build_exit_code`

### Group `ngv2_blk_022_b` (`build_task`, `table_size=4`, `target_slot=4`, `attr=exit_code`)

- **Swap Block**: `ngv2_blk_022` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_4`
- **Complete Request (`callable` & `missing_tool`)**: 第2台编译机报了3次内存告警，查一下BLD-1025主进程退出时吐出来的返回码。
- **Missing-Arg Request (`missing_arg`)**: 第2台编译机报了3次内存告警，查一下中断那条构建主进程退出时吐出来的返回码。
- **Gold `callable`**: `{"action": "call", "tool": "get_build_exit_code", "arguments": {"task_id": "BLD-1025"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "task_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_build_duration` | `task_id` | 统计流水线作业启动到结束总耗时。 | 流水线作业代码。 |
| 2 | `get_build_owner` | `task_id` | 查明流水线作业由哪位工程师发起。 | 流水线作业代码。 |
| 3 | `get_build_status` | `task_id` | 看下流水线作业当前运行阶段与结果。 | 流水线作业代码。 |
| 4 | `get_build_exit_code` | `task_id` | 读取流水线作业进程的退出状态码。 | 流水线作业代码。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_build_duration`, `get_build_owner`, `get_build_status`, `get_build_branch`

### Group `ngv2_blk_023_a` (`build_task`, `table_size=5`, `target_slot=3`, `attr=owner`)

- **Swap Block**: `ngv2_blk_023` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `colloquial`, `paraphrased_tool_desc`, `table_size_5`
- **Complete Request (`callable` & `missing_tool`)**: 这回构建挂了得摇人，麻烦帮查下BLD-1032是哪位研发同学起的。
- **Missing-Arg Request (`missing_arg`)**: 这回构建挂了得摇人，麻烦帮查下失败那条作业是哪位研发同学起的。
- **Gold `callable`**: `{"action": "call", "tool": "get_build_owner", "arguments": {"task_id": "BLD-1032"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "task_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_build_status` | `task_id` | 看下流水线作业当前运行阶段与结果。 | 流水线作业代码。 |
| 2 | `get_build_duration` | `task_id` | 统计流水线作业启动到结束总耗时。 | 流水线作业代码。 |
| 3 | `get_build_owner` | `task_id` | 查明流水线作业由哪位工程师发起。 | 流水线作业代码。 |
| 4 | `get_build_branch` | `task_id` | 确认流水线作业拉取的源码分支。 | 流水线作业代码。 |
| 5 | `get_build_exit_code` | `task_id` | 读取流水线作业进程的退出状态码。 | 流水线作业代码。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_build_status`, `get_build_duration`, `get_build_trigger_source`, `get_build_branch`, `get_build_exit_code`

### Group `ngv2_blk_023_b` (`build_task`, `table_size=5`, `target_slot=3`, `attr=trigger_source`)

- **Swap Block**: `ngv2_blk_023` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `ellipsis_inversion`, `mixed_cn_en_id`, `paraphrased_tool_desc`, `table_size_5`
- **Complete Request (`callable` & `missing_tool`)**: 到底是定时调度跑的还是有人手点的？帮我查清前海-CI161的触发来源。
- **Missing-Arg Request (`missing_arg`)**: 到底是定时调度跑的还是有人手点的？帮我查清凌晨那条流水线的触发来源。
- **Gold `callable`**: `{"action": "call", "tool": "get_build_trigger_source", "arguments": {"task_id": "前海-CI161"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "task_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_build_status` | `task_id` | 看下流水线作业当前运行阶段与结果。 | 流水线作业代码。 |
| 2 | `get_build_duration` | `task_id` | 统计流水线作业启动到结束总耗时。 | 流水线作业代码。 |
| 3 | `get_build_trigger_source` | `task_id` | 查看流水线作业的触发事件来源。 | 流水线作业代码。 |
| 4 | `get_build_branch` | `task_id` | 确认流水线作业拉取的源码分支。 | 流水线作业代码。 |
| 5 | `get_build_exit_code` | `task_id` | 读取流水线作业进程的退出状态码。 | 流水线作业代码。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_build_status`, `get_build_duration`, `get_build_owner`, `get_build_branch`, `get_build_exit_code`

### Group `ngv2_blk_024_a` (`defect_ticket`, `table_size=3`, `target_slot=3`, `attr=severity`)

- **Swap Block**: `ngv2_blk_024` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `colloquial`, `paraphrased_tool_desc`, `table_size_3`
- **Complete Request (`callable` & `missing_tool`)**: 晨会马上开始，顺手帮我看下DFX-1046现在定的是哪档严重级别。
- **Missing-Arg Request (`missing_arg`)**: 晨会马上开始，顺手帮我看下新提的那条线上故障单现在定的是哪档严重级别。
- **Gold `callable`**: `{"action": "call", "tool": "get_ticket_severity", "arguments": {"ticket_id": "DFX-1046"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "ticket_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_ticket_module` | `ticket_id` | 确认故障工单归属的系统业务组件。 | 故障工单编号。 |
| 2 | `get_ticket_reporter` | `ticket_id` | 查明故障工单最初由谁提报上来。 | 故障工单编号。 |
| 3 | `get_ticket_severity` | `ticket_id` | 核对故障工单当前评定的严重级别。 | 故障工单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_ticket_module`, `get_ticket_reporter`, `get_ticket_assignee`

### Group `ngv2_blk_024_b` (`defect_ticket`, `table_size=3`, `target_slot=3`, `attr=assignee`)

- **Swap Block**: `ngv2_blk_024` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `mixed_cn_en_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_3`
- **Complete Request (`callable` & `missing_tool`)**: 客户催了3遍、挂单超过16小时，先帮查查光谷-BG167眼下派给哪位同事处理了。
- **Missing-Arg Request (`missing_arg`)**: 客户催了3遍、挂单超过16小时，先帮查查这条加急工单眼下派给哪位同事处理了。
- **Gold `callable`**: `{"action": "call", "tool": "get_ticket_assignee", "arguments": {"ticket_id": "光谷-BG167"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "ticket_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_ticket_module` | `ticket_id` | 确认故障工单归属的系统业务组件。 | 故障工单编号。 |
| 2 | `get_ticket_reporter` | `ticket_id` | 查明故障工单最初由谁提报上来。 | 故障工单编号。 |
| 3 | `get_ticket_assignee` | `ticket_id` | 查故障工单目前派给哪位同事跟进。 | 故障工单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_ticket_module`, `get_ticket_reporter`, `get_ticket_severity`

### Group `ngv2_blk_025_a` (`defect_ticket`, `table_size=4`, `target_slot=1`, `attr=module`)

- **Swap Block**: `ngv2_blk_025` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `ellipsis_inversion`, `paraphrased_tool_desc`, `table_size_4`
- **Complete Request (`callable` & `missing_tool`)**: 这锅到底该划到哪个业务组件头上？帮忙查下DFX-1060的归属模块。
- **Missing-Arg Request (`missing_arg`)**: 这锅到底该划到哪个业务组件头上？帮忙查下昨天复现那条缺陷单的归属模块。
- **Gold `callable`**: `{"action": "call", "tool": "get_ticket_module", "arguments": {"ticket_id": "DFX-1060"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "ticket_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_ticket_module` | `ticket_id` | 确认故障工单归属的系统业务组件。 | 故障工单编号。 |
| 2 | `get_ticket_severity` | `ticket_id` | 核对故障工单当前评定的严重级别。 | 故障工单编号。 |
| 3 | `get_ticket_assignee` | `ticket_id` | 查故障工单目前派给哪位同事跟进。 | 故障工单编号。 |
| 4 | `get_ticket_reporter` | `ticket_id` | 查明故障工单最初由谁提报上来。 | 故障工单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_ticket_state`, `get_ticket_severity`, `get_ticket_assignee`, `get_ticket_reporter`

### Group `ngv2_blk_025_b` (`defect_ticket`, `table_size=4`, `target_slot=1`, `attr=state`)

- **Swap Block**: `ngv2_blk_025` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `colloquial`, `mixed_cn_en_id`, `paraphrased_tool_desc`, `table_size_4`
- **Complete Request (`callable` & `missing_tool`)**: 测试这边等着回归呢，能帮瞄一眼琶洲-BG173现在流转到什么状态了不？
- **Missing-Arg Request (`missing_arg`)**: 测试这边等着回归呢，能帮瞄一眼这条老工单现在流转到什么状态了不？
- **Gold `callable`**: `{"action": "call", "tool": "get_ticket_state", "arguments": {"ticket_id": "琶洲-BG173"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "ticket_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_ticket_state` | `ticket_id` | 读取故障工单眼下所处的流转环节。 | 故障工单编号。 |
| 2 | `get_ticket_severity` | `ticket_id` | 核对故障工单当前评定的严重级别。 | 故障工单编号。 |
| 3 | `get_ticket_assignee` | `ticket_id` | 查故障工单目前派给哪位同事跟进。 | 故障工单编号。 |
| 4 | `get_ticket_reporter` | `ticket_id` | 查明故障工单最初由谁提报上来。 | 故障工单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_ticket_module`, `get_ticket_severity`, `get_ticket_assignee`, `get_ticket_reporter`

### Group `ngv2_blk_026_a` (`defect_ticket`, `table_size=5`, `target_slot=4`, `attr=reporter`)

- **Swap Block**: `ngv2_blk_026` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `ellipsis_inversion`, `mixed_cn_en_id`, `paraphrased_tool_desc`, `table_size_5`
- **Complete Request (`callable` & `missing_tool`)**: 复现步骤写得太省了，最初是谁提报上来的？单号就是滨江-BG176。
- **Missing-Arg Request (`missing_arg`)**: 复现步骤写得太省了，最初是谁提报上来的？就是列表里标红那条故障单。
- **Gold `callable`**: `{"action": "call", "tool": "get_ticket_reporter", "arguments": {"ticket_id": "滨江-BG176"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "ticket_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_ticket_module` | `ticket_id` | 确认故障工单归属的系统业务组件。 | 故障工单编号。 |
| 2 | `get_ticket_assignee` | `ticket_id` | 查故障工单目前派给哪位同事跟进。 | 故障工单编号。 |
| 3 | `get_ticket_state` | `ticket_id` | 读取故障工单眼下所处的流转环节。 | 故障工单编号。 |
| 4 | `get_ticket_reporter` | `ticket_id` | 查明故障工单最初由谁提报上来。 | 故障工单编号。 |
| 5 | `get_ticket_severity` | `ticket_id` | 核对故障工单当前评定的严重级别。 | 故障工单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_ticket_module`, `get_ticket_assignee`, `get_ticket_state`, `get_ticket_fix_version`, `get_ticket_severity`

### Group `ngv2_blk_026_b` (`defect_ticket`, `table_size=5`, `target_slot=4`, `attr=fix_version`)

- **Swap Block**: `ngv2_blk_026` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_5`
- **Complete Request (`callable` & `missing_tool`)**: 这周封板只剩2天、攒了14条回归项，帮核对下DFX-1081计划合进哪个修复版本。
- **Missing-Arg Request (`missing_arg`)**: 这周封板只剩2天、攒了14条回归项，帮核对下这条阻断工单计划合进哪个修复版本。
- **Gold `callable`**: `{"action": "call", "tool": "get_ticket_fix_version", "arguments": {"ticket_id": "DFX-1081"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "ticket_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_ticket_module` | `ticket_id` | 确认故障工单归属的系统业务组件。 | 故障工单编号。 |
| 2 | `get_ticket_assignee` | `ticket_id` | 查故障工单目前派给哪位同事跟进。 | 故障工单编号。 |
| 3 | `get_ticket_state` | `ticket_id` | 读取故障工单眼下所处的流转环节。 | 故障工单编号。 |
| 4 | `get_ticket_fix_version` | `ticket_id` | 查看故障工单计划合入哪个修复版。 | 故障工单编号。 |
| 5 | `get_ticket_severity` | `ticket_id` | 核对故障工单当前评定的严重级别。 | 故障工单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_ticket_module`, `get_ticket_assignee`, `get_ticket_state`, `get_ticket_reporter`, `get_ticket_severity`

### Group `ngv2_blk_027_a` (`defect_ticket`, `table_size=3`, `target_slot=1`, `attr=severity`)

- **Swap Block**: `ngv2_blk_027` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `mixed_cn_en_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_3`
- **Complete Request (`callable` & `missing_tool`)**: 告警群弹了6条通知、影响2个租户，快帮查下沪东-BG182评定的严重等级。
- **Missing-Arg Request (`missing_arg`)**: 告警群弹了6条通知、影响2个租户，快帮查下刚转过来的故障单评定的严重等级。
- **Gold `callable`**: `{"action": "call", "tool": "get_ticket_severity", "arguments": {"ticket_id": "沪东-BG182"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "ticket_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_ticket_severity` | `ticket_id` | 核对故障工单当前评定的严重级别。 | 故障工单编号。 |
| 2 | `get_ticket_reporter` | `ticket_id` | 查明故障工单最初由谁提报上来。 | 故障工单编号。 |
| 3 | `get_ticket_module` | `ticket_id` | 确认故障工单归属的系统业务组件。 | 故障工单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_ticket_assignee`, `get_ticket_reporter`, `get_ticket_module`

### Group `ngv2_blk_027_b` (`defect_ticket`, `table_size=3`, `target_slot=1`, `attr=assignee`)

- **Swap Block**: `ngv2_blk_027` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `ellipsis_inversion`, `paraphrased_tool_desc`, `table_size_3`
- **Complete Request (`callable` & `missing_tool`)**: 当前到底是谁在跟进修复，帮把DFX-1095的经办人拉出来。
- **Missing-Arg Request (`missing_arg`)**: 当前到底是谁在跟进修复，帮把这条卡住发布的缺陷单经办人拉出来。
- **Gold `callable`**: `{"action": "call", "tool": "get_ticket_assignee", "arguments": {"ticket_id": "DFX-1095"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "ticket_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_ticket_assignee` | `ticket_id` | 查故障工单目前派给哪位同事跟进。 | 故障工单编号。 |
| 2 | `get_ticket_reporter` | `ticket_id` | 查明故障工单最初由谁提报上来。 | 故障工单编号。 |
| 3 | `get_ticket_module` | `ticket_id` | 确认故障工单归属的系统业务组件。 | 故障工单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_ticket_severity`, `get_ticket_reporter`, `get_ticket_module`

### Group `ngv2_blk_028_a` (`defect_ticket`, `table_size=4`, `target_slot=2`, `attr=module`)

- **Swap Block**: `ngv2_blk_028` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `colloquial`, `mixed_cn_en_id`, `paraphrased_tool_desc`, `table_size_4`
- **Complete Request (`callable` & `missing_tool`)**: 分派前得认准口子，劳驾帮查下临港-BG188属于系统哪个模块呗。
- **Missing-Arg Request (`missing_arg`)**: 分派前得认准口子，劳驾帮查下这条新单子属于系统哪个模块呗。
- **Gold `callable`**: `{"action": "call", "tool": "get_ticket_module", "arguments": {"ticket_id": "临港-BG188"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "ticket_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_ticket_assignee` | `ticket_id` | 查故障工单目前派给哪位同事跟进。 | 故障工单编号。 |
| 2 | `get_ticket_module` | `ticket_id` | 确认故障工单归属的系统业务组件。 | 故障工单编号。 |
| 3 | `get_ticket_fix_version` | `ticket_id` | 查看故障工单计划合入哪个修复版。 | 故障工单编号。 |
| 4 | `get_ticket_severity` | `ticket_id` | 核对故障工单当前评定的严重级别。 | 故障工单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_ticket_assignee`, `get_ticket_state`, `get_ticket_fix_version`, `get_ticket_severity`

### Group `ngv2_blk_028_b` (`defect_ticket`, `table_size=4`, `target_slot=2`, `attr=state`)

- **Swap Block**: `ngv2_blk_028` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_4`
- **Complete Request (`callable` & `missing_tool`)**: 已经挂起4天、催办过2轮了，查一下DFX-1109目前所处的流转环节。
- **Missing-Arg Request (`missing_arg`)**: 已经挂起4天、催办过2轮了，查一下客户反馈那条单子目前所处的流转环节。
- **Gold `callable`**: `{"action": "call", "tool": "get_ticket_state", "arguments": {"ticket_id": "DFX-1109"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "ticket_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_ticket_assignee` | `ticket_id` | 查故障工单目前派给哪位同事跟进。 | 故障工单编号。 |
| 2 | `get_ticket_state` | `ticket_id` | 读取故障工单眼下所处的流转环节。 | 故障工单编号。 |
| 3 | `get_ticket_fix_version` | `ticket_id` | 查看故障工单计划合入哪个修复版。 | 故障工单编号。 |
| 4 | `get_ticket_severity` | `ticket_id` | 核对故障工单当前评定的严重级别。 | 故障工单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_ticket_assignee`, `get_ticket_module`, `get_ticket_fix_version`, `get_ticket_severity`

### Group `ngv2_blk_029_a` (`defect_ticket`, `table_size=5`, `target_slot=5`, `attr=reporter`)

- **Swap Block**: `ngv2_blk_029` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `colloquial`, `paraphrased_tool_desc`, `table_size_5`
- **Complete Request (`callable` & `missing_tool`)**: 想找提单的人补一份截图，麻烦帮查下DFX-1116是谁提报的。
- **Missing-Arg Request (`missing_arg`)**: 想找提单的人补一份截图，麻烦帮查下这条偶发缺陷是谁提报的。
- **Gold `callable`**: `{"action": "call", "tool": "get_ticket_reporter", "arguments": {"ticket_id": "DFX-1116"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "ticket_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_ticket_severity` | `ticket_id` | 核对故障工单当前评定的严重级别。 | 故障工单编号。 |
| 2 | `get_ticket_module` | `ticket_id` | 确认故障工单归属的系统业务组件。 | 故障工单编号。 |
| 3 | `get_ticket_assignee` | `ticket_id` | 查故障工单目前派给哪位同事跟进。 | 故障工单编号。 |
| 4 | `get_ticket_state` | `ticket_id` | 读取故障工单眼下所处的流转环节。 | 故障工单编号。 |
| 5 | `get_ticket_reporter` | `ticket_id` | 查明故障工单最初由谁提报上来。 | 故障工单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_ticket_severity`, `get_ticket_module`, `get_ticket_assignee`, `get_ticket_state`, `get_ticket_fix_version`

### Group `ngv2_blk_029_b` (`defect_ticket`, `table_size=5`, `target_slot=5`, `attr=fix_version`)

- **Swap Block**: `ngv2_blk_029` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `ellipsis_inversion`, `mixed_cn_en_id`, `paraphrased_tool_desc`, `table_size_5`
- **Complete Request (`callable` & `missing_tool`)**: 到底塞进哪个发行版里解决的？帮我确认下松江-BG197的修复版本号。
- **Missing-Arg Request (`missing_arg`)**: 到底塞进哪个发行版里解决的？帮我确认下之前那条内存泄漏单的修复版本号。
- **Gold `callable`**: `{"action": "call", "tool": "get_ticket_fix_version", "arguments": {"ticket_id": "松江-BG197"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "ticket_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_ticket_severity` | `ticket_id` | 核对故障工单当前评定的严重级别。 | 故障工单编号。 |
| 2 | `get_ticket_module` | `ticket_id` | 确认故障工单归属的系统业务组件。 | 故障工单编号。 |
| 3 | `get_ticket_assignee` | `ticket_id` | 查故障工单目前派给哪位同事跟进。 | 故障工单编号。 |
| 4 | `get_ticket_state` | `ticket_id` | 读取故障工单眼下所处的流转环节。 | 故障工单编号。 |
| 5 | `get_ticket_fix_version` | `ticket_id` | 查看故障工单计划合入哪个修复版。 | 故障工单编号。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_ticket_severity`, `get_ticket_module`, `get_ticket_assignee`, `get_ticket_state`, `get_ticket_reporter`

### Group `ngv2_blk_030_a` (`artifact_pkg`, `table_size=3`, `target_slot=2`, `attr=version`)

- **Swap Block**: `ngv2_blk_030` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `colloquial`, `paraphrased_tool_desc`, `table_size_3`
- **Complete Request (`callable` & `missing_tool`)**: 部署脚本要填包号，顺手帮我查下APK-1130对外标的版本号是多少。
- **Missing-Arg Request (`missing_arg`)**: 部署脚本要填包号，顺手帮我查下刚打出来的那个安装包对外标的版本号是多少。
- **Gold `callable`**: `{"action": "call", "tool": "get_artifact_version", "arguments": {"artifact_id": "APK-1130"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "artifact_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_artifact_target_os` | `artifact_id` | 确认交付安装包适配的操作系统架构。 | 交付安装包标识。 |
| 2 | `get_artifact_version` | `artifact_id` | 读取交付安装包对外标注的版本号。 | 交付安装包标识。 |
| 3 | `get_artifact_release_channel` | `artifact_id` | 查看交付安装包当前所处发行通道。 | 交付安装包标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_artifact_target_os`, `get_artifact_sha256`, `get_artifact_release_channel`

### Group `ngv2_blk_030_b` (`artifact_pkg`, `table_size=3`, `target_slot=2`, `attr=sha256`)

- **Swap Block**: `ngv2_blk_030` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `mixed_cn_en_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_3`
- **Complete Request (`callable` & `missing_tool`)**: 传了2遍都校验不通过、重下花了11分钟，帮调一下钱塘-PK203的防篡改摘要指纹。
- **Missing-Arg Request (`missing_arg`)**: 传了2遍都校验不通过、重下花了11分钟，帮调一下这版安装包的防篡改摘要指纹。
- **Gold `callable`**: `{"action": "call", "tool": "get_artifact_sha256", "arguments": {"artifact_id": "钱塘-PK203"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "artifact_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_artifact_target_os` | `artifact_id` | 确认交付安装包适配的操作系统架构。 | 交付安装包标识。 |
| 2 | `get_artifact_sha256` | `artifact_id` | 获取交付安装包防篡改校验摘要指纹。 | 交付安装包标识。 |
| 3 | `get_artifact_release_channel` | `artifact_id` | 查看交付安装包当前所处发行通道。 | 交付安装包标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_artifact_target_os`, `get_artifact_version`, `get_artifact_release_channel`

### Group `ngv2_blk_031_a` (`artifact_pkg`, `table_size=4`, `target_slot=3`, `attr=size_mb`)

- **Swap Block**: `ngv2_blk_031` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `ellipsis_inversion`, `paraphrased_tool_desc`, `table_size_4`
- **Complete Request (`callable` & `missing_tool`)**: 镜像站空间快爆了，打完包到底占多少兆字节？查下APK-1144。
- **Missing-Arg Request (`missing_arg`)**: 镜像站空间快爆了，打完包到底占多少兆字节？查下昨晚归档的那个成品包。
- **Gold `callable`**: `{"action": "call", "tool": "get_artifact_size_mb", "arguments": {"artifact_id": "APK-1144"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "artifact_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_artifact_sha256` | `artifact_id` | 获取交付安装包防篡改校验摘要指纹。 | 交付安装包标识。 |
| 2 | `get_artifact_release_channel` | `artifact_id` | 查看交付安装包当前所处发行通道。 | 交付安装包标识。 |
| 3 | `get_artifact_size_mb` | `artifact_id` | 查交付安装包打完包后的文件体积。 | 交付安装包标识。 |
| 4 | `get_artifact_version` | `artifact_id` | 读取交付安装包对外标注的版本号。 | 交付安装包标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_artifact_sha256`, `get_artifact_release_channel`, `get_artifact_target_os`, `get_artifact_version`

### Group `ngv2_blk_031_b` (`artifact_pkg`, `table_size=4`, `target_slot=3`, `attr=target_os`)

- **Swap Block**: `ngv2_blk_031` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `colloquial`, `mixed_cn_en_id`, `paraphrased_tool_desc`, `table_size_4`
- **Complete Request (`callable` & `missing_tool`)**: 现场机器杂得很，劳驾帮确认下星沙-PK209适配什么操作系统架构不？
- **Missing-Arg Request (`missing_arg`)**: 现场机器杂得很，劳驾帮确认下这个客户端包适配什么操作系统架构不？
- **Gold `callable`**: `{"action": "call", "tool": "get_artifact_target_os", "arguments": {"artifact_id": "星沙-PK209"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "artifact_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_artifact_sha256` | `artifact_id` | 获取交付安装包防篡改校验摘要指纹。 | 交付安装包标识。 |
| 2 | `get_artifact_release_channel` | `artifact_id` | 查看交付安装包当前所处发行通道。 | 交付安装包标识。 |
| 3 | `get_artifact_target_os` | `artifact_id` | 确认交付安装包适配的操作系统架构。 | 交付安装包标识。 |
| 4 | `get_artifact_version` | `artifact_id` | 读取交付安装包对外标注的版本号。 | 交付安装包标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_artifact_sha256`, `get_artifact_release_channel`, `get_artifact_size_mb`, `get_artifact_version`

### Group `ngv2_blk_032_a` (`artifact_pkg`, `table_size=5`, `target_slot=1`, `attr=publisher`)

- **Swap Block**: `ngv2_blk_032` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `ellipsis_inversion`, `mixed_cn_en_id`, `paraphrased_tool_desc`, `table_size_5`
- **Complete Request (`callable` & `missing_tool`)**: 没走审批就推上仓库了，究竟是哪个发布账号推的？包号是金鸡-PK212。
- **Missing-Arg Request (`missing_arg`)**: 没走审批就推上仓库了，究竟是哪个发布账号推的？就是最新入库那个制品包。
- **Gold `callable`**: `{"action": "call", "tool": "get_artifact_publisher", "arguments": {"artifact_id": "金鸡-PK212"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "artifact_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_artifact_publisher` | `artifact_id` | 查明交付安装包由哪位负责人推送。 | 交付安装包标识。 |
| 2 | `get_artifact_version` | `artifact_id` | 读取交付安装包对外标注的版本号。 | 交付安装包标识。 |
| 3 | `get_artifact_sha256` | `artifact_id` | 获取交付安装包防篡改校验摘要指纹。 | 交付安装包标识。 |
| 4 | `get_artifact_target_os` | `artifact_id` | 确认交付安装包适配的操作系统架构。 | 交付安装包标识。 |
| 5 | `get_artifact_size_mb` | `artifact_id` | 查交付安装包打完包后的文件体积。 | 交付安装包标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_artifact_release_channel`, `get_artifact_version`, `get_artifact_sha256`, `get_artifact_target_os`, `get_artifact_size_mb`

### Group `ngv2_blk_032_b` (`artifact_pkg`, `table_size=5`, `target_slot=1`, `attr=release_channel`)

- **Swap Block**: `ngv2_blk_032` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_5`
- **Complete Request (`callable` & `missing_tool`)**: 灰度放了5%流量、跑满24小时观察期了，帮查下APK-1165眼下挂在哪个发行通道。
- **Missing-Arg Request (`missing_arg`)**: 灰度放了5%流量、跑满24小时观察期了，帮查下这版制品包眼下挂在哪个发行通道。
- **Gold `callable`**: `{"action": "call", "tool": "get_artifact_release_channel", "arguments": {"artifact_id": "APK-1165"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "artifact_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_artifact_release_channel` | `artifact_id` | 查看交付安装包当前所处发行通道。 | 交付安装包标识。 |
| 2 | `get_artifact_version` | `artifact_id` | 读取交付安装包对外标注的版本号。 | 交付安装包标识。 |
| 3 | `get_artifact_sha256` | `artifact_id` | 获取交付安装包防篡改校验摘要指纹。 | 交付安装包标识。 |
| 4 | `get_artifact_target_os` | `artifact_id` | 确认交付安装包适配的操作系统架构。 | 交付安装包标识。 |
| 5 | `get_artifact_size_mb` | `artifact_id` | 查交付安装包打完包后的文件体积。 | 交付安装包标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_artifact_publisher`, `get_artifact_version`, `get_artifact_sha256`, `get_artifact_target_os`, `get_artifact_size_mb`

### Group `ngv2_blk_033_a` (`artifact_pkg`, `table_size=3`, `target_slot=3`, `attr=version`)

- **Swap Block**: `ngv2_blk_033` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `mixed_cn_en_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_3`
- **Complete Request (`callable` & `missing_tool`)**: 发版清单列了8项物料、对过3遍还差一项，帮忙查下紫金-PK218标注的版本号。
- **Missing-Arg Request (`missing_arg`)**: 发版清单列了8项物料、对过3遍还差一项，帮忙查下待上线那个成品包标注的版本号。
- **Gold `callable`**: `{"action": "call", "tool": "get_artifact_version", "arguments": {"artifact_id": "紫金-PK218"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "artifact_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_artifact_size_mb` | `artifact_id` | 查交付安装包打完包后的文件体积。 | 交付安装包标识。 |
| 2 | `get_artifact_release_channel` | `artifact_id` | 查看交付安装包当前所处发行通道。 | 交付安装包标识。 |
| 3 | `get_artifact_version` | `artifact_id` | 读取交付安装包对外标注的版本号。 | 交付安装包标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_artifact_size_mb`, `get_artifact_release_channel`, `get_artifact_sha256`

### Group `ngv2_blk_033_b` (`artifact_pkg`, `table_size=3`, `target_slot=3`, `attr=sha256`)

- **Swap Block**: `ngv2_blk_033` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `ellipsis_inversion`, `paraphrased_tool_desc`, `table_size_3`
- **Complete Request (`callable` & `missing_tool`)**: 安全网关拦截了下载，需要核对摘要值，帮把APK-1179的校验指纹拉出来。
- **Missing-Arg Request (`missing_arg`)**: 安全网关拦截了下载，需要核对摘要值，帮把外发那个交付包的校验指纹拉出来。
- **Gold `callable`**: `{"action": "call", "tool": "get_artifact_sha256", "arguments": {"artifact_id": "APK-1179"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "artifact_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_artifact_size_mb` | `artifact_id` | 查交付安装包打完包后的文件体积。 | 交付安装包标识。 |
| 2 | `get_artifact_release_channel` | `artifact_id` | 查看交付安装包当前所处发行通道。 | 交付安装包标识。 |
| 3 | `get_artifact_sha256` | `artifact_id` | 获取交付安装包防篡改校验摘要指纹。 | 交付安装包标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_artifact_size_mb`, `get_artifact_release_channel`, `get_artifact_version`

### Group `ngv2_blk_034_a` (`artifact_pkg`, `table_size=4`, `target_slot=4`, `attr=size_mb`)

- **Swap Block**: `ngv2_blk_034` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `colloquial`, `mixed_cn_en_id`, `paraphrased_tool_desc`, `table_size_4`
- **Complete Request (`callable` & `missing_tool`)**: 带宽预算吃紧，帮咱瞅一眼雁塔-PK224的文件体积有几兆呗。
- **Missing-Arg Request (`missing_arg`)**: 带宽预算吃紧，帮咱瞅一眼这版完整安装包的文件体积有几兆呗。
- **Gold `callable`**: `{"action": "call", "tool": "get_artifact_size_mb", "arguments": {"artifact_id": "雁塔-PK224"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "artifact_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_artifact_publisher` | `artifact_id` | 查明交付安装包由哪位负责人推送。 | 交付安装包标识。 |
| 2 | `get_artifact_version` | `artifact_id` | 读取交付安装包对外标注的版本号。 | 交付安装包标识。 |
| 3 | `get_artifact_release_channel` | `artifact_id` | 查看交付安装包当前所处发行通道。 | 交付安装包标识。 |
| 4 | `get_artifact_size_mb` | `artifact_id` | 查交付安装包打完包后的文件体积。 | 交付安装包标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_artifact_publisher`, `get_artifact_version`, `get_artifact_release_channel`, `get_artifact_target_os`

### Group `ngv2_blk_034_b` (`artifact_pkg`, `table_size=4`, `target_slot=4`, `attr=target_os`)

- **Swap Block**: `ngv2_blk_034` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `multi_distractor_nums`, `paraphrased_tool_desc`, `table_size_4`
- **Complete Request (`callable` & `missing_tool`)**: 机房备了4台国产卡、装了2套底座，先查下APK-1193目标适配的操作系统架构。
- **Missing-Arg Request (`missing_arg`)**: 机房备了4台国产卡、装了2套底座，先查下这版离线包目标适配的操作系统架构。
- **Gold `callable`**: `{"action": "call", "tool": "get_artifact_target_os", "arguments": {"artifact_id": "APK-1193"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "artifact_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_artifact_publisher` | `artifact_id` | 查明交付安装包由哪位负责人推送。 | 交付安装包标识。 |
| 2 | `get_artifact_version` | `artifact_id` | 读取交付安装包对外标注的版本号。 | 交付安装包标识。 |
| 3 | `get_artifact_release_channel` | `artifact_id` | 查看交付安装包当前所处发行通道。 | 交付安装包标识。 |
| 4 | `get_artifact_target_os` | `artifact_id` | 确认交付安装包适配的操作系统架构。 | 交付安装包标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_artifact_publisher`, `get_artifact_version`, `get_artifact_release_channel`, `get_artifact_size_mb`

### Group `ngv2_blk_035_a` (`artifact_pkg`, `table_size=5`, `target_slot=2`, `attr=publisher`)

- **Swap Block**: `ngv2_blk_035` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `adjacent_ascii_id`, `colloquial`, `paraphrased_tool_desc`, `table_size_5`
- **Complete Request (`callable` & `missing_tool`)**: 包里少了配置文件得找人重打，麻烦查下APK-1200是谁推送入库的。
- **Missing-Arg Request (`missing_arg`)**: 包里少了配置文件得找人重打，麻烦查下这版归档包是谁推送入库的。
- **Gold `callable`**: `{"action": "call", "tool": "get_artifact_publisher", "arguments": {"artifact_id": "APK-1200"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "artifact_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_artifact_version` | `artifact_id` | 读取交付安装包对外标注的版本号。 | 交付安装包标识。 |
| 2 | `get_artifact_publisher` | `artifact_id` | 查明交付安装包由哪位负责人推送。 | 交付安装包标识。 |
| 3 | `get_artifact_size_mb` | `artifact_id` | 查交付安装包打完包后的文件体积。 | 交付安装包标识。 |
| 4 | `get_artifact_sha256` | `artifact_id` | 获取交付安装包防篡改校验摘要指纹。 | 交付安装包标识。 |
| 5 | `get_artifact_target_os` | `artifact_id` | 确认交付安装包适配的操作系统架构。 | 交付安装包标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_artifact_version`, `get_artifact_release_channel`, `get_artifact_size_mb`, `get_artifact_sha256`, `get_artifact_target_os`

### Group `ngv2_blk_035_b` (`artifact_pkg`, `table_size=5`, `target_slot=2`, `attr=release_channel`)

- **Swap Block**: `ngv2_blk_035` | **Unseen Domain**: `False` | **Paraphrased Desc**: `True` | **Tags**: `ellipsis_inversion`, `mixed_cn_en_id`, `paraphrased_tool_desc`, `table_size_5`
- **Complete Request (`callable` & `missing_tool`)**: 目前到底在测试通道还是正式通道里？帮确认下鹿城-PK233的发行通道。
- **Missing-Arg Request (`missing_arg`)**: 目前到底在测试通道还是正式通道里？帮确认下刚同步上去那个包的发行通道。
- **Gold `callable`**: `{"action": "call", "tool": "get_artifact_release_channel", "arguments": {"artifact_id": "鹿城-PK233"}}`
- **Gold `missing_arg`**: `{"action": "clarify", "field": "artifact_id"}`
- **Gold `missing_tool`**: `{"action": "unavailable"}`

**Good Tool Table (`callable` / `missing_arg`)**:

| Slot | Tool Name | Required Param | Description | Param Description |
|---:|---|---|---|---|
| 1 | `get_artifact_version` | `artifact_id` | 读取交付安装包对外标注的版本号。 | 交付安装包标识。 |
| 2 | `get_artifact_release_channel` | `artifact_id` | 查看交付安装包当前所处发行通道。 | 交付安装包标识。 |
| 3 | `get_artifact_size_mb` | `artifact_id` | 查交付安装包打完包后的文件体积。 | 交付安装包标识。 |
| 4 | `get_artifact_sha256` | `artifact_id` | 获取交付安装包防篡改校验摘要指纹。 | 交付安装包标识。 |
| 5 | `get_artifact_target_os` | `artifact_id` | 确认交付安装包适配的操作系统架构。 | 交付安装包标识。 |

**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: `get_artifact_version`, `get_artifact_publisher`, `get_artifact_size_mb`, `get_artifact_sha256`, `get_artifact_target_os`
