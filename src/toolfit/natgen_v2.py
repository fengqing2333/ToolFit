"""Independent natural-language generalization benchmark (test_natgen_v2) and P6 data-seed builder."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any, Sequence

from toolfit.domains import DOMAIN_SPECS, PILOT_ENTITIES, normalize_skeleton
from toolfit.mock_runtime import execute_mock_call, validate_mock_world_no_collisions
from toolfit.position_study import build_smix_balanced_dataset, target_slot_counts
from toolfit.prompts import encode_sft_example, verify_paired_target_tokens
from toolfit.schema import (
    ExpectedAnswer,
    Sample,
    ToolSpec,
    ToolTable,
    compute_file_sha256,
    load_samples_jsonl,
    save_samples_jsonl,
)

NATGEN_V2_SEED = 20260601
DATA_SEED_VARIANTS: tuple[int, ...] = (2026221, 2026222)


@dataclass(frozen=True)
class NatGenDomain:
    domain: str
    is_unseen_domain: bool
    required_param: str
    param_description: str
    tools_canonical: tuple[ToolSpec, ...]
    tools_paraphrased: tuple[ToolSpec, ...]


def _build_natgen_domains() -> dict[str, NatGenDomain]:
    """Define 2 brand-new unseen domains + paraphrased-description views of the 3 seen domains."""
    out: dict[str, NatGenDomain] = {}

    # 1. Brand-new unseen domain: cloud_cluster
    cc_param = "cluster_id"
    cc_pdesc = "集群唯一标识。"
    cc_pdesc_p = "算力集群编号。"
    cc_canon = (
        ToolSpec("get_cluster_region", "查询集群所在地域与可用区。", cc_param, cc_pdesc, "region"),
        ToolSpec("get_cluster_node_count", "查询集群当前在线工作节点数。", cc_param, cc_pdesc, "node_count"),
        ToolSpec("get_cluster_k8s_version", "读取集群容器编排内核版本。", cc_param, cc_pdesc, "k8s_version"),
        ToolSpec("get_cluster_maintainer", "获取集群当前值班维护负责人。", cc_param, cc_pdesc, "maintainer"),
        ToolSpec("get_cluster_gpu_quota", "查询集群已分配加速卡配额上限。", cc_param, cc_pdesc, "gpu_quota"),
        ToolSpec("get_cluster_uptime_days", "获取集群上次重启后连续运行天数。", cc_param, cc_pdesc, "uptime_days"),
    )
    cc_para = (
        ToolSpec("get_cluster_region", "查看集群托管在哪个机房地域。", cc_param, cc_pdesc_p, "region"),
        ToolSpec("get_cluster_node_count", "统计集群健康在线的机器台数。", cc_param, cc_pdesc_p, "node_count"),
        ToolSpec("get_cluster_k8s_version", "获取集群调度平台发行版本号。", cc_param, cc_pdesc_p, "k8s_version"),
        ToolSpec("get_cluster_maintainer", "查明集群对应的运维接口人姓名。", cc_param, cc_pdesc_p, "maintainer"),
        ToolSpec("get_cluster_gpu_quota", "核对集群获批可用的显卡张数。", cc_param, cc_pdesc_p, "gpu_quota"),
        ToolSpec("get_cluster_uptime_days", "读取集群不间断服务了多少天。", cc_param, cc_pdesc_p, "uptime_days"),
    )
    out["cloud_cluster"] = NatGenDomain("cloud_cluster", True, cc_param, cc_pdesc, cc_canon, cc_para)

    # 2. Brand-new unseen domain: parcel_dispatch
    pd_param = "waybill_id"
    pd_pdesc = "快件运单编号。"
    pd_pdesc_p = "包裹物流单号。"
    pd_canon = (
        ToolSpec("get_parcel_carrier", "查询运单承运的物流公司名称。", pd_param, pd_pdesc, "carrier"),
        ToolSpec("get_parcel_weight_kg", "获取运单揽收称重毛重（千克）。", pd_param, pd_pdesc, "weight_kg"),
        ToolSpec("get_parcel_current_hub", "查询运单最近扫描的分拨中转站。", pd_param, pd_pdesc, "current_hub"),
        ToolSpec("get_parcel_eta_window", "获取运单系统测算的预计送达时段。", pd_param, pd_pdesc, "eta_window"),
        ToolSpec("get_parcel_temp_mode", "查询运单全程要求的温控等级。", pd_param, pd_pdesc, "temp_mode"),
        ToolSpec("get_parcel_signed_by", "读取运单妥投后登记的签收人。", pd_param, pd_pdesc, "signed_by"),
    )
    pd_para = (
        ToolSpec("get_parcel_carrier", "查看这票货由哪家快递承运派送。", pd_param, pd_pdesc_p, "carrier"),
        ToolSpec("get_parcel_weight_kg", "核对这票货过秤后的实际公斤数。", pd_param, pd_pdesc_p, "weight_kg"),
        ToolSpec("get_parcel_current_hub", "定位这票货停留在哪个转运中心。", pd_param, pd_pdesc_p, "current_hub"),
        ToolSpec("get_parcel_eta_window", "查这票货预计哪个时间窗送达。", pd_param, pd_pdesc_p, "eta_window"),
        ToolSpec("get_parcel_temp_mode", "确认这票货走普通干线还是冷链。", pd_param, pd_pdesc_p, "temp_mode"),
        ToolSpec("get_parcel_signed_by", "查明这票货最终由谁签收。", pd_param, pd_pdesc_p, "signed_by"),
    )
    out["parcel_dispatch"] = NatGenDomain("parcel_dispatch", True, pd_param, pd_pdesc, pd_canon, pd_para)

    # 3. Paraphrased views of the 3 seen training domains (same tool names & required_param, fresh descriptions)
    bt_spec = DOMAIN_SPECS["build_task"]
    bt_para = (
        ToolSpec("get_build_status", "看下流水线作业当前运行阶段与结果。", "task_id", "流水线作业代码。", "status"),
        ToolSpec("get_build_duration", "统计流水线作业启动到结束总耗时。", "task_id", "流水线作业代码。", "duration"),
        ToolSpec("get_build_branch", "确认流水线作业拉取的源码分支。", "task_id", "流水线作业代码。", "branch"),
        ToolSpec("get_build_exit_code", "读取流水线作业进程的退出状态码。", "task_id", "流水线作业代码。", "exit_code"),
        ToolSpec("get_build_owner", "查明流水线作业由哪位工程师发起。", "task_id", "流水线作业代码。", "owner"),
        ToolSpec("get_build_trigger_source", "查看流水线作业的触发事件来源。", "task_id", "流水线作业代码。", "trigger_source"),
    )
    out["build_task"] = NatGenDomain("build_task", False, "task_id", bt_spec.param_description, bt_spec.tools, bt_para)

    dt_spec = DOMAIN_SPECS["defect_ticket"]
    dt_para = (
        ToolSpec("get_ticket_severity", "核对故障工单当前评定的严重级别。", "ticket_id", "故障工单编号。", "severity"),
        ToolSpec("get_ticket_assignee", "查故障工单目前派给哪位同事跟进。", "ticket_id", "故障工单编号。", "assignee"),
        ToolSpec("get_ticket_module", "确认故障工单归属的系统业务组件。", "ticket_id", "故障工单编号。", "module"),
        ToolSpec("get_ticket_state", "读取故障工单眼下所处的流转环节。", "ticket_id", "故障工单编号。", "state"),
        ToolSpec("get_ticket_reporter", "查明故障工单最初由谁提报上来。", "ticket_id", "故障工单编号。", "reporter"),
        ToolSpec("get_ticket_fix_version", "查看故障工单计划合入哪个修复版。", "ticket_id", "故障工单编号。", "fix_version"),
    )
    out["defect_ticket"] = NatGenDomain("defect_ticket", False, "ticket_id", dt_spec.param_description, dt_spec.tools, dt_para)

    ap_spec = DOMAIN_SPECS["artifact_pkg"]
    ap_para = (
        ToolSpec("get_artifact_version", "读取交付安装包对外标注的版本号。", "artifact_id", "交付安装包标识。", "version"),
        ToolSpec("get_artifact_sha256", "获取交付安装包防篡改校验摘要指纹。", "artifact_id", "交付安装包标识。", "sha256"),
        ToolSpec("get_artifact_size_mb", "查交付安装包打完包后的文件体积。", "artifact_id", "交付安装包标识。", "size_mb"),
        ToolSpec("get_artifact_target_os", "确认交付安装包适配的操作系统架构。", "artifact_id", "交付安装包标识。", "target_os"),
        ToolSpec("get_artifact_publisher", "查明交付安装包由哪位负责人推送。", "artifact_id", "交付安装包标识。", "publisher"),
        ToolSpec("get_artifact_release_channel", "查看交付安装包当前所处发行通道。", "artifact_id", "交付安装包标识。", "release_channel"),
    )
    out["artifact_pkg"] = NatGenDomain("artifact_pkg", False, "artifact_id", ap_spec.param_description, ap_spec.tools, ap_para)

    return out


NATGEN_DOMAINS: dict[str, NatGenDomain] = _build_natgen_domains()


def _make_natgen_mock_record(domain: str, entity_id: str, seq: int) -> dict[str, str]:
    """Deterministic collision-free attribute values per (domain, entity, seq)."""
    if domain == "cloud_cluster":
        return {
            "region": f"cn-zone-{(seq % 7) + 1}-r{seq}",
            "node_count": f"{16 + (seq * 3) % 64}台-nc{seq}",
            "k8s_version": f"v1.{26 + (seq % 5)}.{seq % 10}-kv{seq}",
            "maintainer": f"架构师_{seq:03d}",
            "gpu_quota": f"{8 * ((seq % 8) + 1)}卡-gq{seq}",
            "uptime_days": f"{12 + (seq * 5) % 180}天-up{seq}",
        }
    if domain == "parcel_dispatch":
        return {
            "carrier": f"速运线{(seq % 6) + 1}-cr{seq}",
            "weight_kg": f"{1 + (seq % 25)}.{(seq * 3) % 10}kg-wt{seq}",
            "current_hub": f"分拨中心H{(seq % 9) + 1}-hb{seq}",
            "eta_window": f"明日{9 + (seq % 8)}:00-{11 + (seq % 8)}:00-et{seq}",
            "temp_mode": f"温区{(seq % 3) + 1}-tm{seq}",
            "signed_by": f"签收人_{seq:03d}",
        }
    if domain == "build_task":
        return {
            "status": f"阶段状态S{(seq % 4) + 1}-bs{seq}",
            "duration": f"{3 + (seq % 40)}分{(seq * 7) % 60}秒-bd{seq}",
            "branch": f"feat/ng-{seq:03d}",
            "exit_code": f"code_{seq % 13}_{seq}",
            "owner": f"研发_{seq:03d}",
            "trigger_source": f"触发源T{(seq % 4) + 1}-ts{seq}",
        }
    if domain == "defect_ticket":
        return {
            "severity": f"P{(seq % 4)}-sv{seq}",
            "assignee": f"处理人_{seq:03d}",
            "module": f"核心模块M{(seq % 8) + 1}-md{seq}",
            "state": f"工单态{(seq % 4) + 1}-st{seq}",
            "reporter": f"提报人_{seq:03d}",
            "fix_version": f"rel-{2 + (seq % 3)}.{seq % 12}.{seq}",
        }
    if domain == "artifact_pkg":
        return {
            "version": f"v{3 + (seq % 4)}.{(seq * 2) % 10}.{seq}",
            "sha256": f"ngsha256_{seq:04x}_{(seq * 17) % 997:03x}",
            "size_mb": f"{40 + (seq * 11) % 450}MB-sz{seq}",
            "target_os": f"os_arch_{(seq % 4) + 1}_ng{seq}",
            "publisher": f"发布人_{seq:03d}",
            "release_channel": f"通道C{(seq % 3) + 1}-rc{seq}",
        }
    raise ValueError(f"Unknown natgen domain: {domain}")


# Hand-authored natural Chinese utterance blueprints completely disjoint from v1 & confirm_v2.
# Each entry: (family_id, attribute, challenge_tags, complete_template, missing_template)
# Templates use {ent} for entity_id (for adjacent_ascii_id there is NO space around {ent}).
_UTTERANCE_BANK: dict[str, list[tuple[str, str, tuple[str, ...], str, str]]] = {
    "cloud_cluster": [
        (
            "ng_cc_region_01", "region", ("colloquial", "adjacent_ascii_id"),
            "麻烦顺手瞅一眼{ent}现在到底挂在哪个机房地域，这边切流量要用。",
            "麻烦顺手瞅一眼这组集群现在到底挂在哪个机房地域，这边切流量要用。",
        ),
        (
            "ng_cc_node_01", "node_count", ("multi_distractor_nums", "adjacent_ascii_id"),
            "刚刚连着开了3次容量会、等了25分钟，先帮我拉下{ent}眼下在线的工作节点有几台？",
            "刚刚连着开了3次容量会、等了25分钟，先帮我拉下这台集群眼下在线的工作节点有几台？",
        ),
        (
            "ng_cc_k8s_01", "k8s_version", ("ellipsis_inversion", "mixed_cn_en_id"),
            "升级窗口今晚就剩两小时了，容器编排内核版本到底是多少来着？查的是{ent}。",
            "升级窗口今晚就剩两小时了，容器编排内核版本到底是多少来着？查的是前面提的那个集群。",
        ),
        (
            "ng_cc_maint_01", "maintainer", ("colloquial", "mixed_cn_en_id"),
            "值班群里没人回话，能帮咱查查{ent}现在的维护负责人是谁不？",
            "值班群里没人回话，能帮咱查查那套算力集群现在的维护负责人是谁不？",
        ),
        (
            "ng_cc_gpu_01", "gpu_quota", ("multi_distractor_nums", "mixed_cn_en_id"),
            "项目组报了2批训练任务、预算压到120小时内，帮核对下{ent}批下来的显卡配额上限是多少。",
            "项目组报了2批训练任务、预算压到120小时内，帮核对下对应集群批下来的显卡配额上限是多少。",
        ),
        (
            "ng_cc_uptime_01", "uptime_days", ("ellipsis_inversion", "adjacent_ascii_id"),
            "连续稳跑了多少天没重启过，能直接给个准数吗？目标集群就是{ent}。",
            "连续稳跑了多少天没重启过，能直接给个准数吗？目标就是刚才聊的那套集群。",
        ),
        (
            "ng_cc_region_02", "region", ("multi_distractor_nums", "mixed_cn_en_id"),
            "告警面板刷出4条超时、延迟飙到380毫秒，急需确认{ent}部署在哪个地域可用区。",
            "告警面板刷出4条超时、延迟飙到380毫秒，急需确认出问题的那套集群部署在哪个地域可用区。",
        ),
        (
            "ng_cc_node_02", "node_count", ("colloquial", "mixed_cn_en_id"),
            "扩容脚本跑完没回显，劳驾帮看眼{ent}如今健康在线的节点总数变成多少了。",
            "扩容脚本跑完没回显，劳驾帮看眼那组机器如今健康在线的节点总数变成多少了。",
        ),
        (
            "ng_cc_k8s_02", "k8s_version", ("colloquial", "adjacent_ascii_id"),
            "安全团队催着填基线表，帮查下{ent}跑的容器编排版本号呗。",
            "安全团队催着填基线表，帮查下这套线上集群跑的容器编排版本号呗。",
        ),
        (
            "ng_cc_maint_02", "maintainer", ("ellipsis_inversion", "adjacent_ascii_id"),
            "这事得找运维接口人拍板，{ent}归哪位架构师盯着，帮忙拉一下。",
            "这事得找运维接口人拍板，这套备灾集群归哪位架构师盯着，帮忙拉一下。",
        ),
        (
            "ng_cc_gpu_02", "gpu_quota", ("ellipsis_inversion", "adjacent_ascii_id"),
            "加速卡总配额到底给到多少张了？我这边盯着{ent}的排期表呢。",
            "加速卡总配额到底给到多少张了？我这边盯着这批训练集群的排期表呢。",
        ),
        (
            "ng_cc_uptime_02", "uptime_days", ("multi_distractor_nums", "mixed_cn_en_id"),
            "近7天切过2回灰度、跑了15轮压测，想顺带问下{ent}自上次重启后连续运行几天了。",
            "近7天切过2回灰度、跑了15轮压测，想顺带问下主集群自上次重启后连续运行几天了。",
        ),
        (
            "ng_cc_region_03", "region", ("ellipsis_inversion", "adjacent_ascii_id"),
            "机房归属地域得先核实清楚，{ent}落点在哪块儿帮查下。",
            "机房归属地域得先核实清楚，这套核心集群落点在哪块儿帮查下。",
        ),
        (
            "ng_cc_node_03", "node_count", ("ellipsis_inversion", "adjacent_ascii_id"),
            "目前扛流量的在线节点到底剩几台？查下{ent}给我个准话。",
            "目前扛流量的在线节点到底剩几台？查下那套边缘集群给我个准话。",
        ),
        (
            "ng_cc_k8s_03", "k8s_version", ("multi_distractor_nums", "mixed_cn_en_id"),
            "刚排查了5个插件冲突、翻了20页日志，还得核对下{ent}的容器调度发行版号。",
            "刚排查了5个插件冲突、翻了20页日志，还得核对下当前测试集群的容器调度发行版号。",
        ),
        (
            "ng_cc_maint_03", "maintainer", ("multi_distractor_nums", "adjacent_ascii_id"),
            "凌晨2点响了6声电话，先帮我查查{ent}现在的维护接口人是谁。",
            "凌晨2点响了6声电话，先帮我查查报障那套集群现在的维护接口人是谁。",
        ),
        (
            "ng_cc_gpu_03", "gpu_quota", ("colloquial", "adjacent_ascii_id"),
            "老板刚在群里问{ent}一共分了多少显卡配额，麻烦火速帮查下。",
            "老板刚在群里问新申请的集群一共分了多少显卡配额，麻烦火速帮查下。",
        ),
        (
            "ng_cc_uptime_03", "uptime_days", ("colloquial", "mixed_cn_en_id"),
            "顺手帮我瞄一眼{ent}不间断运行了多少天，写周报要填。",
            "顺手帮我瞄一眼那套生产集群不间断运行了多少天，写周报要填。",
        ),
    ],
    "parcel_dispatch": [
        (
            "ng_pd_carrier_01", "carrier", ("colloquial", "adjacent_ascii_id"),
            "客户刚打来催件，顺手帮我查下{ent}是哪家物流公司承运的。",
            "客户刚打来催件，顺手帮我查下这票加急件是哪家物流公司承运的。",
        ),
        (
            "ng_pd_weight_01", "weight_kg", ("multi_distractor_nums", "adjacent_ascii_id"),
            "对账单差了3笔运费、核了40分钟，先帮调一下{ent}揽收称重时的毛重公斤数。",
            "对账单差了3笔运费、核了40分钟，先帮调一下那票大货揽收称重时的毛重公斤数。",
        ),
        (
            "ng_pd_hub_01", "current_hub", ("ellipsis_inversion", "mixed_cn_en_id"),
            "三天没挪窝了，现在卡在哪个分拨中转站点来着？单子是{ent}。",
            "三天没挪窝了，现在卡在哪个分拨中转站点来着？就是前天发出的那票货。",
        ),
        (
            "ng_pd_eta_01", "eta_window", ("colloquial", "mixed_cn_en_id"),
            "收件方急着安排卸货，能帮看下{ent}预计哪个时段能送到不？",
            "收件方急着安排卸货，能帮看下这批生鲜件预计哪个时段能送到不？",
        ),
        (
            "ng_pd_temp_01", "temp_mode", ("multi_distractor_nums", "mixed_cn_en_id"),
            "冷库刚清点完180箱、室外飙到36度，赶紧确认{ent}走的温控等级是哪种。",
            "冷库刚清点完180箱、室外飙到36度，赶紧确认这批药品包裹走的温控等级是哪种。",
        ),
        (
            "ng_pd_signed_01", "signed_by", ("ellipsis_inversion", "adjacent_ascii_id"),
            "到底是谁代收签字的？前台说没印象，帮查下{ent}的签收人。",
            "到底是谁代收签字的？前台说没印象，帮查下昨天妥投那票件的签收人。",
        ),
        (
            "ng_pd_carrier_02", "carrier", ("multi_distractor_nums", "mixed_cn_en_id"),
            "上午10点发过2轮提醒、仓里积压了50件，先核实{ent}交给了哪家快递承运商。",
            "上午10点发过2轮提醒、仓里积压了50件，先核实这单外省件交给了哪家快递承运商。",
        ),
        (
            "ng_pd_weight_02", "weight_kg", ("colloquial", "mixed_cn_en_id"),
            "运费看着有点偏高，劳驾帮瞅眼{ent}过秤登记的重量到底几公斤。",
            "运费看着有点偏高，劳驾帮瞅眼那箱样品过秤登记的重量到底几公斤。",
        ),
        (
            "ng_pd_hub_02", "current_hub", ("colloquial", "adjacent_ascii_id"),
            "帮我瞄一下{ent}眼下停在哪个集散转运中心了呗。",
            "帮我瞄一下客户催的那票货眼下停在哪个集散转运中心了呗。",
        ),
        (
            "ng_pd_eta_02", "eta_window", ("ellipsis_inversion", "adjacent_ascii_id"),
            "大概什么时间窗能到收件人手里，帮拉一下{ent}的预计送达时段。",
            "大概什么时间窗能到收件人手里，帮拉一下这票同城件的预计送达时段。",
        ),
        (
            "ng_pd_temp_02", "temp_mode", ("ellipsis_inversion", "adjacent_ascii_id"),
            "走的是常温干线还是冷链温区？我这边要核对{ent}的温控要求。",
            "走的是常温干线还是冷链温区？我这边要核对刚入库那票货的温控要求。",
        ),
        (
            "ng_pd_signed_02", "signed_by", ("multi_distractor_nums", "mixed_cn_en_id"),
            "客服回访了2通电话、隔了14小时还没结案，帮忙查下{ent}最后登记的签收人姓名。",
            "客服回访了2通电话、隔了14小时还没结案，帮忙查下已签收那单最后登记的签收人姓名。",
        ),
        (
            "ng_pd_carrier_03", "carrier", ("ellipsis_inversion", "adjacent_ascii_id"),
            "承运的物流公司得先对上号，{ent}是哪家拉走的帮查下。",
            "承运的物流公司得先对上号，那批加急件是哪家拉走的帮查下。",
        ),
        (
            "ng_pd_weight_03", "weight_kg", ("ellipsis_inversion", "adjacent_ascii_id"),
            "计费毛重到底称出多少千克？帮查查{ent}的称重记录。",
            "计费毛重到底称出多少千克？帮查查退回来的那个包裹的称重记录。",
        ),
        (
            "ng_pd_hub_03", "current_hub", ("multi_distractor_nums", "mixed_cn_en_id"),
            "路上耽搁了28小时、绕过3个省界，帮查下{ent}最近扫在哪个分拨中转站点。",
            "路上耽搁了28小时、绕过3个省界，帮查下那票跨省快件最近扫在哪个分拨中转站点。",
        ),
        (
            "ng_pd_eta_03", "eta_window", ("multi_distractor_nums", "adjacent_ascii_id"),
            "门店排了4名理货员、等了55分钟，快帮查下{ent}系统给的预计送达时间窗。",
            "门店排了4名理货员、等了55分钟，快帮查下这批补货单系统给的预计送达时间窗。",
        ),
        (
            "ng_pd_temp_03", "temp_mode", ("colloquial", "adjacent_ascii_id"),
            "质检同事问{ent}全程用的是哪种温控等级，麻烦顺手查下。",
            "质检同事问这批试剂运单全程用的是哪种温控等级，麻烦顺手查下。",
        ),
        (
            "ng_pd_signed_03", "signed_by", ("colloquial", "mixed_cn_en_id"),
            "麻烦帮看下{ent}最终是谁签的字，客户说没拿到件。",
            "麻烦帮看下上周发的那个件最终是谁签的字，客户说没拿到件。",
        ),
    ],
    "build_task": [
        (
            "ng_bt_status_01", "status", ("colloquial", "adjacent_ascii_id", "paraphrased_tool_desc"),
            "群里催着上线呢，顺手帮瞅眼{ent}现在跑成什么状态了。",
            "群里催着上线呢，顺手帮瞅眼刚点的那条流水线现在跑成什么状态了。",
        ),
        (
            "ng_bt_duration_01", "duration", ("multi_distractor_nums", "mixed_cn_en_id", "paraphrased_tool_desc"),
            "连着失败2回、机器排了19分钟队，帮算算{ent}从头到尾跑完一共耗了多久。",
            "连着失败2回、机器排了19分钟队，帮算算那条编译作业从头到尾跑完一共耗了多久。",
        ),
        (
            "ng_bt_branch_01", "branch", ("ellipsis_inversion", "adjacent_ascii_id", "paraphrased_tool_desc"),
            "拉错代码就麻烦了，绑定的源码分支名到底叫啥？帮查下{ent}。",
            "拉错代码就麻烦了，绑定的源码分支名到底叫啥？帮查下刚才跑的那条构建作业。",
        ),
        (
            "ng_bt_exit_01", "exit_code", ("colloquial", "mixed_cn_en_id", "paraphrased_tool_desc"),
            "日志里红了一大片，劳驾帮我拉下{ent}进程结束时的退出码数字。",
            "日志里红了一大片，劳驾帮我拉下挂掉那条流水线进程结束时的退出码数字。",
        ),
        (
            "ng_bt_owner_01", "owner", ("ellipsis_inversion", "mixed_cn_en_id", "paraphrased_tool_desc"),
            "这条卡住打包机的流水线究竟是谁发起认领的？编号是{ent}。",
            "这条卡住打包机的流水线究竟是谁发起认领的？就是排在最前面那个任务。",
        ),
        (
            "ng_bt_trig_01", "trigger_source", ("multi_distractor_nums", "adjacent_ascii_id", "paraphrased_tool_desc"),
            "半夜3点突然冒出5条构建记录，先帮我查查{ent}是什么事件触发起来的。",
            "半夜3点突然冒出5条构建记录，先帮我查查异常那条作业是什么事件触发起来的。",
        ),
        (
            "ng_bt_status_02", "status", ("multi_distractor_nums", "mixed_cn_en_id", "paraphrased_tool_desc"),
            "等了32分钟、刷了4遍看板还没变绿，帮忙看下{ent}眼下跑在什么阶段了。",
            "等了32分钟、刷了4遍看板还没变绿，帮忙看下主干那条构建任务眼下跑在什么阶段了。",
        ),
        (
            "ng_bt_duration_02", "duration", ("ellipsis_inversion", "adjacent_ascii_id", "paraphrased_tool_desc"),
            "总耗时怎么比平时翻了一倍？帮把{ent}的完整运行时长拉出来看看。",
            "总耗时怎么比平时翻了一倍？帮把昨晚跑的那条打包作业的完整运行时长拉出来看看。",
        ),
        (
            "ng_bt_branch_02", "branch", ("colloquial", "mixed_cn_en_id", "paraphrased_tool_desc"),
            "发版前再复核一遍，帮咱看眼{ent}拉的是仓库里哪个分支呗。",
            "发版前再复核一遍，帮咱看眼这条待发布流水线拉的是仓库里哪个分支呗。",
        ),
        (
            "ng_bt_exit_02", "exit_code", ("multi_distractor_nums", "adjacent_ascii_id", "paraphrased_tool_desc"),
            "第2台编译机报了3次内存告警，查一下{ent}主进程退出时吐出来的返回码。",
            "第2台编译机报了3次内存告警，查一下中断那条构建主进程退出时吐出来的返回码。",
        ),
        (
            "ng_bt_owner_02", "owner", ("colloquial", "adjacent_ascii_id", "paraphrased_tool_desc"),
            "这回构建挂了得摇人，麻烦帮查下{ent}是哪位研发同学起的。",
            "这回构建挂了得摇人，麻烦帮查下失败那条作业是哪位研发同学起的。",
        ),
        (
            "ng_bt_trig_02", "trigger_source", ("ellipsis_inversion", "mixed_cn_en_id", "paraphrased_tool_desc"),
            "到底是定时调度跑的还是有人手点的？帮我查清{ent}的触发来源。",
            "到底是定时调度跑的还是有人手点的？帮我查清凌晨那条流水线的触发来源。",
        ),
    ],
    "defect_ticket": [
        (
            "ng_dt_sev_01", "severity", ("colloquial", "adjacent_ascii_id", "paraphrased_tool_desc"),
            "晨会马上开始，顺手帮我看下{ent}现在定的是哪档严重级别。",
            "晨会马上开始，顺手帮我看下新提的那条线上故障单现在定的是哪档严重级别。",
        ),
        (
            "ng_dt_ass_01", "assignee", ("multi_distractor_nums", "mixed_cn_en_id", "paraphrased_tool_desc"),
            "客户催了3遍、挂单超过16小时，先帮查查{ent}眼下派给哪位同事处理了。",
            "客户催了3遍、挂单超过16小时，先帮查查这条加急工单眼下派给哪位同事处理了。",
        ),
        (
            "ng_dt_mod_01", "module", ("ellipsis_inversion", "adjacent_ascii_id", "paraphrased_tool_desc"),
            "这锅到底该划到哪个业务组件头上？帮忙查下{ent}的归属模块。",
            "这锅到底该划到哪个业务组件头上？帮忙查下昨天复现那条缺陷单的归属模块。",
        ),
        (
            "ng_dt_state_01", "state", ("colloquial", "mixed_cn_en_id", "paraphrased_tool_desc"),
            "测试这边等着回归呢，能帮瞄一眼{ent}现在流转到什么状态了不？",
            "测试这边等着回归呢，能帮瞄一眼这条老工单现在流转到什么状态了不？",
        ),
        (
            "ng_dt_rep_01", "reporter", ("ellipsis_inversion", "mixed_cn_en_id", "paraphrased_tool_desc"),
            "复现步骤写得太省了，最初是谁提报上来的？单号就是{ent}。",
            "复现步骤写得太省了，最初是谁提报上来的？就是列表里标红那条故障单。",
        ),
        (
            "ng_dt_fix_01", "fix_version", ("multi_distractor_nums", "adjacent_ascii_id", "paraphrased_tool_desc"),
            "这周封板只剩2天、攒了14条回归项，帮核对下{ent}计划合进哪个修复版本。",
            "这周封板只剩2天、攒了14条回归项，帮核对下这条阻断工单计划合进哪个修复版本。",
        ),
        (
            "ng_dt_sev_02", "severity", ("multi_distractor_nums", "mixed_cn_en_id", "paraphrased_tool_desc"),
            "告警群弹了6条通知、影响2个租户，快帮查下{ent}评定的严重等级。",
            "告警群弹了6条通知、影响2个租户，快帮查下刚转过来的故障单评定的严重等级。",
        ),
        (
            "ng_dt_ass_02", "assignee", ("ellipsis_inversion", "adjacent_ascii_id", "paraphrased_tool_desc"),
            "当前到底是谁在跟进修复，帮把{ent}的经办人拉出来。",
            "当前到底是谁在跟进修复，帮把这条卡住发布的缺陷单经办人拉出来。",
        ),
        (
            "ng_dt_mod_02", "module", ("colloquial", "mixed_cn_en_id", "paraphrased_tool_desc"),
            "分派前得认准口子，劳驾帮查下{ent}属于系统哪个模块呗。",
            "分派前得认准口子，劳驾帮查下这条新单子属于系统哪个模块呗。",
        ),
        (
            "ng_dt_state_02", "state", ("multi_distractor_nums", "adjacent_ascii_id", "paraphrased_tool_desc"),
            "已经挂起4天、催办过2轮了，查一下{ent}目前所处的流转环节。",
            "已经挂起4天、催办过2轮了，查一下客户反馈那条单子目前所处的流转环节。",
        ),
        (
            "ng_dt_rep_02", "reporter", ("colloquial", "adjacent_ascii_id", "paraphrased_tool_desc"),
            "想找提单的人补一份截图，麻烦帮查下{ent}是谁提报的。",
            "想找提单的人补一份截图，麻烦帮查下这条偶发缺陷是谁提报的。",
        ),
        (
            "ng_dt_fix_02", "fix_version", ("ellipsis_inversion", "mixed_cn_en_id", "paraphrased_tool_desc"),
            "到底塞进哪个发行版里解决的？帮我确认下{ent}的修复版本号。",
            "到底塞进哪个发行版里解决的？帮我确认下之前那条内存泄漏单的修复版本号。",
        ),
    ],
    "artifact_pkg": [
        (
            "ng_ap_ver_01", "version", ("colloquial", "adjacent_ascii_id", "paraphrased_tool_desc"),
            "部署脚本要填包号，顺手帮我查下{ent}对外标的版本号是多少。",
            "部署脚本要填包号，顺手帮我查下刚打出来的那个安装包对外标的版本号是多少。",
        ),
        (
            "ng_ap_sha_01", "sha256", ("multi_distractor_nums", "mixed_cn_en_id", "paraphrased_tool_desc"),
            "传了2遍都校验不通过、重下花了11分钟，帮调一下{ent}的防篡改摘要指纹。",
            "传了2遍都校验不通过、重下花了11分钟，帮调一下这版安装包的防篡改摘要指纹。",
        ),
        (
            "ng_ap_size_01", "size_mb", ("ellipsis_inversion", "adjacent_ascii_id", "paraphrased_tool_desc"),
            "镜像站空间快爆了，打完包到底占多少兆字节？查下{ent}。",
            "镜像站空间快爆了，打完包到底占多少兆字节？查下昨晚归档的那个成品包。",
        ),
        (
            "ng_ap_os_01", "target_os", ("colloquial", "mixed_cn_en_id", "paraphrased_tool_desc"),
            "现场机器杂得很，劳驾帮确认下{ent}适配什么操作系统架构不？",
            "现场机器杂得很，劳驾帮确认下这个客户端包适配什么操作系统架构不？",
        ),
        (
            "ng_ap_pub_01", "publisher", ("ellipsis_inversion", "mixed_cn_en_id", "paraphrased_tool_desc"),
            "没走审批就推上仓库了，究竟是哪个发布账号推的？包号是{ent}。",
            "没走审批就推上仓库了，究竟是哪个发布账号推的？就是最新入库那个制品包。",
        ),
        (
            "ng_ap_chan_01", "release_channel", ("multi_distractor_nums", "adjacent_ascii_id", "paraphrased_tool_desc"),
            "灰度放了5%流量、跑满24小时观察期了，帮查下{ent}眼下挂在哪个发行通道。",
            "灰度放了5%流量、跑满24小时观察期了，帮查下这版制品包眼下挂在哪个发行通道。",
        ),
        (
            "ng_ap_ver_02", "version", ("multi_distractor_nums", "mixed_cn_en_id", "paraphrased_tool_desc"),
            "发版清单列了8项物料、对过3遍还差一项，帮忙查下{ent}标注的版本号。",
            "发版清单列了8项物料、对过3遍还差一项，帮忙查下待上线那个成品包标注的版本号。",
        ),
        (
            "ng_ap_sha_02", "sha256", ("ellipsis_inversion", "adjacent_ascii_id", "paraphrased_tool_desc"),
            "安全网关拦截了下载，需要核对摘要值，帮把{ent}的校验指纹拉出来。",
            "安全网关拦截了下载，需要核对摘要值，帮把外发那个交付包的校验指纹拉出来。",
        ),
        (
            "ng_ap_size_02", "size_mb", ("colloquial", "mixed_cn_en_id", "paraphrased_tool_desc"),
            "带宽预算吃紧，帮咱瞅一眼{ent}的文件体积有几兆呗。",
            "带宽预算吃紧，帮咱瞅一眼这版完整安装包的文件体积有几兆呗。",
        ),
        (
            "ng_ap_os_02", "target_os", ("multi_distractor_nums", "adjacent_ascii_id", "paraphrased_tool_desc"),
            "机房备了4台国产卡、装了2套底座，先查下{ent}目标适配的操作系统架构。",
            "机房备了4台国产卡、装了2套底座，先查下这版离线包目标适配的操作系统架构。",
        ),
        (
            "ng_ap_pub_02", "publisher", ("colloquial", "adjacent_ascii_id", "paraphrased_tool_desc"),
            "包里少了配置文件得找人重打，麻烦查下{ent}是谁推送入库的。",
            "包里少了配置文件得找人重打，麻烦查下这版归档包是谁推送入库的。",
        ),
        (
            "ng_ap_chan_02", "release_channel", ("ellipsis_inversion", "mixed_cn_en_id", "paraphrased_tool_desc"),
            "目前到底在测试通道还是正式通道里？帮确认下{ent}的发行通道。",
            "目前到底在测试通道还是正式通道里？帮确认下刚同步上去那个包的发行通道。",
        ),
    ],
}


def _make_natgen_entity(domain: str, idx: int, tags: tuple[str, ...]) -> tuple[str, str]:
    """Generate fresh, guaranteed-disjoint entity IDs matching requested ID style."""
    if "adjacent_ascii_id" in tags:
        prefix = {
            "cloud_cluster": "K8C",
            "parcel_dispatch": "WBL",
            "build_task": "BLD",
            "defect_ticket": "DFX",
            "artifact_pkg": "APK",
        }[domain]
        ent = f"{prefix}-{710 + idx * 7}"
        peer = f"{prefix}-{810 + idx * 7}"
        return ent, peer
    # mixed_cn_en_id
    cn_prefixes = (
        "沪东", "京西", "临港", "渝北", "南山", "松江", "滨海", "钱塘", "天府",
        "星沙", "金鸡", "前海", "紫金", "光谷", "雁塔", "琶洲", "滨江", "鹿城",
    )
    code = {
        "cloud_cluster": "CL",
        "parcel_dispatch": "YD",
        "build_task": "CI",
        "defect_ticket": "BG",
        "artifact_pkg": "PK",
    }[domain]
    p1 = cn_prefixes[idx % len(cn_prefixes)]
    p2 = cn_prefixes[(idx + 7) % len(cn_prefixes)]
    ent = f"{p1}-{code}{20 + idx * 3}"
    peer = f"{p2}-{code}{90 + idx * 3}"
    return ent, peer


def build_natgen_v2_dataset(
    *,
    seed: int = NATGEN_V2_SEED,
) -> tuple[list[Sample], dict[str, Any]]:
    """Build 72 groups (36 swap blocks = 216 samples) of independent natural-language Chinese eval data."""
    rng = random.Random(seed)
    samples: list[Sample] = []
    group_meta: list[dict[str, Any]] = []

    domain_order = ("cloud_cluster", "parcel_dispatch", "build_task", "defect_ticket", "artifact_pkg")
    table_sizes_cycle = (3, 4, 5)
    block_idx = 0
    mock_seq = 1

    for domain in domain_order:
        ndom = NATGEN_DOMAINS[domain]
        bank = _UTTERANCE_BANK[domain]
        if len(bank) % 2 != 0:
            raise AssertionError(f"Domain {domain} utterance bank must have even count, got {len(bank)}")

        # Pair consecutive entries that have distinct target attributes into swap blocks
        n_blocks = len(bank) // 2
        for b_local in range(n_blocks):
            entry_a = bank[2 * b_local]
            entry_b = bank[2 * b_local + 1]
            fam_a, attr_a, tags_a, comp_a, miss_a = entry_a
            fam_b, attr_b, tags_b, comp_b, miss_b = entry_b
            if attr_a == attr_b:
                raise AssertionError(f"Swap block {domain}#{b_local} shares attribute {attr_a}")

            # Use paraphrased descriptions on all seen domains and half of unseen-domain blocks
            use_para = (not ndom.is_unseen_domain) or (b_local % 2 == 1)
            tool_pool = ndom.tools_paraphrased if use_para else ndom.tools_canonical
            tool_map = {t.target_attribute: t for t in tool_pool}
            tool_a = tool_map[attr_a]
            tool_b = tool_map[attr_b]

            table_size = table_sizes_cycle[block_idx % 3]
            n_dist = table_size - 1
            others = [t for t in tool_pool if t.target_attribute not in (attr_a, attr_b)]
            distractors = list(rng.sample(others, n_dist))
            focus_slot = (block_idx // 3) % table_size

            tools_a = list(distractors)
            tools_a.insert(focus_slot, tool_a)
            tools_b = list(distractors)
            tools_b.insert(focus_slot, tool_b)

            blk_id = f"ngv2_blk_{block_idx:03d}"
            tbl_a = ToolTable(table_id=f"{blk_id}_tbl_a", domain=domain, tools=tuple(tools_a))
            tbl_b = ToolTable(table_id=f"{blk_id}_tbl_b", domain=domain, tools=tuple(tools_b))

            for side, fam, attr, tags, comp_t, miss_t, good_tbl, bad_tbl, tgt_tool in (
                ("a", fam_a, attr_a, tags_a, comp_a, miss_a, tbl_a, tbl_b, tool_a),
                ("b", fam_b, attr_b, tags_b, comp_b, miss_b, tbl_b, tbl_a, tool_b),
            ):
                gid = f"{blk_id}_{side}"
                ent, peer = _make_natgen_entity(domain, block_idx * 2 + (0 if side == "a" else 1), tags)
                m1 = mock_seq
                mock_seq += 1
                m2 = mock_seq
                mock_seq += 1
                mock_world = {
                    "entities": {
                        ent: _make_natgen_mock_record(domain, ent, m1),
                        peer: _make_natgen_mock_record(domain, peer, m2),
                    }
                }
                req_complete = comp_t.format(ent=ent)
                req_missing = miss_t.format(ent=ent)
                req_param = tgt_tool.required_param
                exec_payload = {
                    "tool": tgt_tool.name,
                    "entity_id": ent,
                    "attribute": tgt_tool.target_attribute,
                    "value": mock_world["entities"][ent][tgt_tool.target_attribute],
                }

                s_call = Sample(
                    sample_id=f"{gid}_callable",
                    split="test_natgen_v2",
                    domain=domain,
                    swap_block_id=blk_id,
                    group_id=gid,
                    expression_family_id=fam,
                    condition="callable",
                    user_request=req_complete,
                    tool_table=good_tbl,
                    expected=ExpectedAnswer(action="call", tool=tgt_tool.name, arguments={req_param: ent}),
                    budget_unit_id=None,
                    expected_exec_result=exec_payload,
                    entity_id=ent,
                    mock_world=mock_world,
                )
                exec_res = execute_mock_call(s_call, tgt_tool.name, {req_param: ent})
                if not exec_res.ok or exec_res.payload != exec_payload:
                    raise AssertionError(f"Mock exec failed on {s_call.sample_id}: {exec_res}")

                s_ma = Sample(
                    sample_id=f"{gid}_missing_arg",
                    split="test_natgen_v2",
                    domain=domain,
                    swap_block_id=blk_id,
                    group_id=gid,
                    expression_family_id=fam,
                    condition="missing_arg",
                    user_request=req_missing,
                    tool_table=good_tbl,
                    expected=ExpectedAnswer(action="clarify", field=req_param),
                    budget_unit_id=None,
                    expected_exec_result=None,
                    entity_id=None,
                    mock_world=None,
                )
                s_mt = Sample(
                    sample_id=f"{gid}_missing_tool",
                    split="test_natgen_v2",
                    domain=domain,
                    swap_block_id=blk_id,
                    group_id=gid,
                    expression_family_id=fam,
                    condition="missing_tool",
                    user_request=req_complete,
                    tool_table=bad_tbl,
                    expected=ExpectedAnswer(action="unavailable"),
                    budget_unit_id=None,
                    expected_exec_result=None,
                    entity_id=ent,
                    mock_world=mock_world,
                )
                samples.extend([s_call, s_ma, s_mt])

                eff_tags = list(tags)
                if use_para and "paraphrased_tool_desc" not in eff_tags:
                    eff_tags.append("paraphrased_tool_desc")
                if ndom.is_unseen_domain:
                    eff_tags.append("unseen_domain")
                eff_tags.append(f"table_size_{table_size}")

                group_meta.append(
                    {
                        "group_id": gid,
                        "swap_block_id": blk_id,
                        "domain": domain,
                        "is_unseen_domain": ndom.is_unseen_domain,
                        "attribute": attr,
                        "expression_family_id": fam,
                        "entity_id": ent,
                        "table_size": table_size,
                        "target_slot_1based": focus_slot + 1,
                        "paraphrased_tool_desc": use_para,
                        "tags": sorted(set(eff_tags)),
                        "complete_request": req_complete,
                        "missing_request": req_missing,
                    }
                )
            block_idx += 1

    meta = {
        "benchmark_name": "test_natgen_v2",
        "seed": seed,
        "review_status": "automated_audit_only_pending_human_review",
        "review_note": (
            "Constructed from fresh hand-authored Chinese blueprints and verified by automated "
            "leakage, mock-execution, and token-length audits; human review by the researcher "
            "is tracked separately in natgen_v2_review_packet.md."
        ),
        "num_swap_blocks": block_idx,
        "num_groups": len(group_meta),
        "num_samples": len(samples),
        "domain_group_counts": dict(Counter(g["domain"] for g in group_meta)),
        "table_size_group_counts": dict(Counter(str(g["table_size"]) for g in group_meta)),
        "tag_group_counts": dict(Counter(t for g in group_meta for t in g["tags"])),
        "groups": group_meta,
    }
    return samples, meta


def audit_natgen_v2_dataset(
    natgen_samples: Sequence[Sample],
    historical_samples: Sequence[Sample],
    tokenizer: Any,
    *,
    max_seq_len: int = 768,
) -> dict[str, Any]:
    """Run strict leakage, collision, mock-execution, and token-length audits on test_natgen_v2."""
    hist_reqs = {s.user_request.strip() for s in historical_samples}
    hist_skels = {normalize_skeleton(s.user_request, s.entity_id) for s in historical_samples}
    hist_ents = {s.entity_id for s in historical_samples if s.entity_id} | set(PILOT_ENTITIES)
    hist_fams = {s.expression_family_id for s in historical_samples}

    req_overlaps = 0
    skel_overlaps = 0
    ent_overlaps = 0
    fam_overlaps = 0
    collision_violations: list[str] = []
    exec_failures = 0
    max_tok_normal = 0
    max_tok_strong = 0

    for s in natgen_samples:
        if s.user_request.strip() in hist_reqs:
            req_overlaps += 1
        if normalize_skeleton(s.user_request, s.entity_id) in hist_skels:
            skel_overlaps += 1
        if s.entity_id and s.entity_id in hist_ents:
            ent_overlaps += 1
        if s.expression_family_id in hist_fams:
            fam_overlaps += 1
        if s.mock_world is not None:
            collision_violations.extend(validate_mock_world_no_collisions(s))
        if s.condition == "callable":
            res = execute_mock_call(s, s.expected.tool or "", s.expected.arguments or {})
            if not res.ok or res.payload != s.expected_exec_result:
                exec_failures += 1
        enc_n = encode_sft_example(tokenizer, s, prompt_mode="normal", max_seq_len=max_seq_len)
        enc_s = encode_sft_example(tokenizer, s, prompt_mode="strong", max_seq_len=max_seq_len)
        max_tok_normal = max(max_tok_normal, len(enc_n.input_ids))
        max_tok_strong = max(max_tok_strong, len(enc_s.input_ids))

    if any(x > 0 for x in (req_overlaps, skel_overlaps, ent_overlaps, fam_overlaps, exec_failures)):
        raise AssertionError(
            f"NatGen-v2 audit failed: req={req_overlaps}, skel={skel_overlaps}, "
            f"ent={ent_overlaps}, fam={fam_overlaps}, exec={exec_failures}"
        )
    if collision_violations:
        raise AssertionError(f"NatGen-v2 mock_world collisions: {collision_violations[:5]}")
    if max_tok_normal > max_seq_len or max_tok_strong > max_seq_len:
        raise AssertionError(f"NatGen-v2 exceeds max_seq_len={max_seq_len}: normal={max_tok_normal}, strong={max_tok_strong}")

    return {
        "num_samples": len(natgen_samples),
        "req_overlaps": req_overlaps,
        "skel_overlaps": skel_overlaps,
        "ent_overlaps": ent_overlaps,
        "fam_overlaps": fam_overlaps,
        "mock_world_collisions": len(collision_violations),
        "callable_exec_failures": exec_failures,
        "max_seq_len_normal": max_tok_normal,
        "max_seq_len_strong": max_tok_strong,
        "max_seq_len_limit": max_seq_len,
    }


def render_natgen_v2_review_packet(
    meta: dict[str, Any],
    audit: dict[str, Any],
) -> str:
    """Generate a human-inspection review packet (explicitly marked pending human review)."""
    lines = [
        "# ToolFit v2-P6 `test_natgen_v2` Human Review Packet",
        "",
        f"- **Review Status**: `{meta['review_status']}`",
        f"- **Generator Seed**: `{meta['seed']}`",
        f"- **Scale**: `{meta['num_groups']}` groups (`{meta['num_swap_blocks']}` swap blocks, `{meta['num_samples']}` samples)",
        "- **Integrity Note**: Automated leakage, mock-world collision, execution, and token-length audits have passed. "
        "Automated checks are **not** human review; this packet is provided for manual researcher verification.",
        "",
        "## 1. Automated Audit Summary",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| Exact request overlap vs v1 + confirm_v2 | `{audit['req_overlaps']}` |",
        f"| Normalized skeleton overlap vs v1 + confirm_v2 | `{audit['skel_overlaps']}` |",
        f"| Entity ID overlap vs v1 + confirm_v2 + pilot | `{audit['ent_overlaps']}` |",
        f"| Expression family overlap | `{audit['fam_overlaps']}` |",
        f"| Mock-world value collisions | `{audit['mock_world_collisions']}` |",
        f"| Callable mock-execution failures | `{audit['callable_exec_failures']}` |",
        f"| Max token length (normal / strong) | `{audit['max_seq_len_normal']} / {audit['max_seq_len_strong']} (<= {audit['max_seq_len_limit']})` |",
        "",
        "## 2. Domain & Challenge Distribution",
        "",
        "| Domain | Unseen? | Groups |",
        "|---|---|---|",
    ]
    for dom, cnt in meta["domain_group_counts"].items():
        unseen = "Yes (New)" if NATGEN_DOMAINS[dom].is_unseen_domain else "No (Paraphrased Desc)"
        lines.append(f"| `{dom}` | {unseen} | `{cnt}` |")
    lines.extend(["", "| Challenge Tag | Groups |", "|---|---|"])
    for tag, cnt in sorted(meta["tag_group_counts"].items()):
        lines.append(f"| `{tag}` | `{cnt}` |")

    lines.extend(
        [
            "",
            "## 3. Representative Groups for Manual Review (All 72 Groups Traceable in `test_natgen_v2.jsonl`)",
            "",
            "| Group ID | Domain | Size | Slot | Tags | Complete Request | Missing-Arg Request |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for g in meta["groups"][::3]:
        tags_str = ", ".join(g["tags"])
        lines.append(
            f"| `{g['group_id']}` | `{g['domain']}` | {g['table_size']} | {g['target_slot_1based']} | "
            f"{tags_str} | {g['complete_request']} | {g['missing_request']} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_and_freeze_p6_datasets(
    root: Path,
    tokenizer: Any,
    *,
    max_seq_len: int = 768,
) -> dict[str, Any]:
    """Build and freeze data/v2/p6/{test_natgen_v2,train_smix_balanced_ds2026221,2026222,manifest,review_packet}."""
    out_dir = root / "data" / "v2" / "p6"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_s1 = load_samples_jsonl(root / "data" / "v1" / "train_s1.jsonl")
    train_s2 = load_samples_jsonl(root / "data" / "v1" / "train_s2.jsonl")
    smix_bal_0 = load_samples_jsonl(root / "data" / "v2" / "m2_1_pos" / "train_smix_balanced.jsonl")

    historical: list[Sample] = []
    for rel in (
        "data/v1/train_s1.jsonl",
        "data/v1/train_s2.jsonl",
        "data/v1/dev.jsonl",
        "data/v1/test_main.jsonl",
        "data/v1/test_challenge_double_missing.jsonl",
        "data/v2/m2_1_pos/confirm_v2.jsonl",
    ):
        historical.extend(load_samples_jsonl(root / rel))

    # 1. Build & audit test_natgen_v2
    natgen_samples, natgen_meta = build_natgen_v2_dataset(seed=NATGEN_V2_SEED)
    natgen_audit = audit_natgen_v2_dataset(natgen_samples, historical, tokenizer, max_seq_len=max_seq_len)
    natgen_path = out_dir / "test_natgen_v2.jsonl"
    save_samples_jsonl(natgen_samples, natgen_path)

    meta_path = out_dir / "natgen_v2_metadata.json"
    meta_path.write_text(json.dumps({"meta": natgen_meta, "audit": natgen_audit}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    packet_path = out_dir / "natgen_v2_review_packet.md"
    packet_path.write_text(render_natgen_v2_review_packet(natgen_meta, natgen_audit), encoding="utf-8", newline="\n")

    # 2. Build & audit 2 additional stratified-random data-sampling seeds for S-Mix-Balanced
    base_unit_reqs = {s.budget_unit_id: s.user_request for s in smix_bal_0 if s.condition == "missing_arg"}
    data_seed_audits: dict[str, Any] = {}
    files_manifest: dict[str, dict[str, Any]] = {
        "test_natgen_v2.jsonl": {"num_samples": len(natgen_samples), "sha256": compute_file_sha256(natgen_path)},
        "natgen_v2_metadata.json": {"sha256": compute_file_sha256(meta_path)},
        "natgen_v2_review_packet.md": {"sha256": compute_file_sha256(packet_path)},
    }

    for ds in DATA_SEED_VARIANTS:
        bal_samples, unit_src = build_smix_balanced_dataset(train_s1, train_s2, seed=ds)
        # Verify exact overall and per-source slot balance + paired target tokens
        ov_c = target_slot_counts(bal_samples, "callable")
        ov_m = target_slot_counts(bal_samples, "missing_arg")
        if ov_c != [30, 30, 30, 30] or ov_m != [30, 30, 30, 30]:
            raise AssertionError(f"data_seed={ds} overall slot imbalance: call={ov_c}, ma={ov_m}")
        per_src: dict[str, dict[str, list[int]]] = {}
        for src in ("S1", "S2"):
            sub = [s for s in bal_samples if unit_src[s.budget_unit_id or ""] == src]
            sc = target_slot_counts(sub, "callable")
            sm = target_slot_counts(sub, "missing_arg")
            if sc != [15, 15, 15, 15] or sm != [15, 15, 15, 15]:
                raise AssertionError(f"data_seed={ds} {src} slot imbalance: call={sc}, ma={sm}")
            per_src[src] = {"callable": sc, "missing_arg": sm}

        total_sup = 0
        if len(train_s1) != len(bal_samples):
            raise AssertionError(
                f"data_seed={ds}: paired length mismatch S1={len(train_s1)} vs "
                f"balanced={len(bal_samples)}; positional zip pairing is invalid"
            )
        for s_ref, s_new in zip(train_s1, bal_samples):
            # Positional zip pairing requires identical (unit, condition) at each index.
            if (
                s_ref.budget_unit_id != s_new.budget_unit_id
                or s_ref.condition != s_new.condition
            ):
                raise AssertionError(
                    f"data_seed={ds}: pairing broken at {s_ref.sample_id!r} / {s_new.sample_id!r}"
                )
            enc_ref = encode_sft_example(tokenizer, s_ref, prompt_mode="normal", max_seq_len=max_seq_len)
            enc_new = encode_sft_example(tokenizer, s_new, prompt_mode="normal", max_seq_len=max_seq_len)
            verify_paired_target_tokens(enc_ref, enc_new)
            total_sup += sum(1 for x in enc_new.labels if x != -100)

        flipped_units = sum(
            1 for s in bal_samples
            if s.condition == "missing_arg" and s.user_request != base_unit_reqs[s.budget_unit_id]
        )
        fname = f"train_smix_balanced_ds{ds}.jsonl"
        fpath = out_dir / fname
        save_samples_jsonl(bal_samples, fpath)
        files_manifest[fname] = {"num_samples": len(bal_samples), "sha256": compute_file_sha256(fpath)}
        data_seed_audits[str(ds)] = {
            "seed": ds,
            "num_samples": len(bal_samples),
            "supervised_tokens": total_sup,
            "overall_slots": {"callable": ov_c, "missing_arg": ov_m},
            "per_source_slots": per_src,
            "units_flipped_vs_ds2026220": flipped_units,
        }

    manifest = {
        "stage": "v2-P6",
        "natgen_v2_seed": NATGEN_V2_SEED,
        "natgen_v2_review_status": natgen_meta["review_status"],
        "natgen_v2_audit": natgen_audit,
        "data_seed_audits": data_seed_audits,
        "files": files_manifest,
    }
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest
