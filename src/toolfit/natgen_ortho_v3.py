"""Orthogonal, unconfounded Chinese natural-language generalization benchmark (natgen_ortho_v3)."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Sequence

import numpy as np

from toolfit.domains import PILOT_ENTITIES, normalize_skeleton
from toolfit.mock_runtime import execute_mock_call, validate_mock_world_no_collisions
from toolfit.prompts import encode_sft_example
from toolfit.schema import (
    ExpectedAnswer,
    Sample,
    ToolSpec,
    ToolTable,
    compute_file_sha256,
    load_samples_jsonl,
    save_samples_jsonl,
)

NATGEN_ORTHO_V3_SEED = 20260701

DOMAIN_ORDER: tuple[str, ...] = (
    "lab_specimen",
    "fleet_vehicle",
    "build_task",
    "defect_ticket",
)
TABLE_SIZES: tuple[int, ...] = (3, 4, 5)
ID_STYLES: tuple[str, ...] = ("pure_cn_id", "pure_ascii_id", "mixed_cn_en_id")
PHRASING_STYLES: tuple[str, ...] = (
    "colloquial",
    "ellipsis_inversion",
    "multi_distractor_nums",
)

HISTORICAL_DATASET_FILES: tuple[str, ...] = (
    "data/v1/train_s1.jsonl",
    "data/v1/train_s2.jsonl",
    "data/v1/dev.jsonl",
    "data/v1/test_main.jsonl",
    "data/v1/test_challenge_double_missing.jsonl",
    "data/v2/m2_1_pos/confirm_v2.jsonl",
    "data/v2/p6/test_natgen_v2.jsonl",
    "data/v2/stress/test_anon_tools.jsonl",
    "data/v2/stress/test_hard_distractor.jsonl",
    "data/v2/stress/test_order_p0.jsonl",
    "data/v2/stress/test_order_p1.jsonl",
    "data/v2/stress/test_order_p2.jsonl",
)

# Guaranteed-disjoint 2-char pure Chinese entity codenames (zero overlap with v1/v2/pilot).
PURE_CN_PRIMARY: tuple[str, ...] = (
    "银杏", "赤骥", "玄鹿", "青蝉", "丹鹤", "白鹭", "紫燕", "金桂",
    "红枫", "玉兰", "青柏", "蓝鲸", "金雕", "紫荆", "海棠", "丁香",
    "芙蓉", "杜鹃", "水仙", "茉莉", "蔷薇", "珊瑚", "玛瑙", "翡翠",
)
PURE_CN_PEER: tuple[str, ...] = (
    "琉璃", "琥石", "青鸾", "朱雀", "白虎", "玄武", "青龙", "火凤",
    "雪狐", "银狼", "苍豹", "黑鹰", "红隼", "翠鸟", "画眉", "黄鹂",
    "玉兔", "赤狐", "碧螺", "青瓷", "白玉", "赤金", "乌木", "沉香",
)

# Codename prefixes for mixed_cn_en_id (disjoint from natgen_v2/v1; note 龙泉 and 开阳
# also coincide with Chinese place names and are tracked explicitly in sensitivity analyses).
MIXED_CN_PREFIXES: tuple[str, ...] = (
    "琥珀", "玄铁", "灵犀", "磐石", "赤霄", "飞鸿", "苍鹰", "星穹",
    "青铜", "白檀", "朱砂", "紫檀", "碧玉", "金戈", "龙泉", "凤羽",
    "麒麟", "鲲鹏", "天枢", "玉衡", "开阳", "天璇", "天玑", "天权",
)
MIXED_ID_GEO_OVERLAP_PREFIXES: tuple[str, ...] = ("龙泉", "开阳")
MIXED_ID_GEO_OVERLAP_GROUPS: tuple[str, ...] = ("ortho3_blk_023_a", "ortho3_blk_031_a")

ASCII_DOMAIN_PREFIXES: dict[str, str] = {
    "lab_specimen": "SPC",
    "fleet_vehicle": "FLT",
    "build_task": "BKT",
    "defect_ticket": "DTR",
}
MIXED_DOMAIN_CODES: dict[str, str] = {
    "lab_specimen": "SM",
    "fleet_vehicle": "FV",
    "build_task": "PL",
    "defect_ticket": "TR",
}

_MIXED_ID_RE = re.compile(r"^[\u4e00-\u9fff]{2}-[A-Z]{2}\d+$")


@dataclass(frozen=True)
class OrthoDomain:
    domain: str
    is_unseen_domain: bool
    required_param: str
    param_description: str
    tested_attributes: tuple[str, str, str]
    tools: tuple[ToolSpec, ...]


def _build_ortho_domains() -> dict[str, OrthoDomain]:
    """Define 2 brand-new unseen domains + 2 freshly paraphrased seen domains (6 tools each)."""
    out: dict[str, OrthoDomain] = {}

    # 1. Unseen domain #1: lab_specimen
    ls_param = "specimen_id"
    ls_pdesc = "实验样本唯一编号。"
    out["lab_specimen"] = OrthoDomain(
        domain="lab_specimen",
        is_unseen_domain=True,
        required_param=ls_param,
        param_description=ls_pdesc,
        tested_attributes=("storage_zone", "custodian", "assay_status"),
        tools=(
            ToolSpec("get_specimen_storage_zone", "查询实验样本当前存放的冷柜分区位置。", ls_param, ls_pdesc, "storage_zone"),
            ToolSpec("get_specimen_custodian", "获取实验样本当前登记的保管人姓名。", ls_param, ls_pdesc, "custodian"),
            ToolSpec("get_specimen_assay_status", "查询实验样本目前所处的化验检测进度状态。", ls_param, ls_pdesc, "assay_status"),
            ToolSpec("get_specimen_freezer_temp", "读取实验样本储位设定的保存温度档位。", ls_param, ls_pdesc, "freezer_temp"),
            ToolSpec("get_specimen_received_date", "获取实验样本登记入库接收的具体日期。", ls_param, ls_pdesc, "received_date"),
            ToolSpec("get_specimen_shelf_life", "查询实验样本允许保留的有效复检期限天数。", ls_param, ls_pdesc, "shelf_life"),
        ),
    )

    # 2. Unseen domain #2: fleet_vehicle
    fv_param = "vehicle_id"
    fv_pdesc = "调度车辆唯一编号。"
    out["fleet_vehicle"] = OrthoDomain(
        domain="fleet_vehicle",
        is_unseen_domain=True,
        required_param=fv_param,
        param_description=fv_pdesc,
        tested_attributes=("depot_site", "assigned_driver", "inspection_due"),
        tools=(
            ToolSpec("get_vehicle_depot_site", "查询调度车辆平时停放归属的驻车场站。", fv_param, fv_pdesc, "depot_site"),
            ToolSpec("get_vehicle_assigned_driver", "获取调度车辆当前绑定的主驾司机姓名。", fv_param, fv_pdesc, "assigned_driver"),
            ToolSpec("get_vehicle_inspection_due", "查询调度车辆下一次强制年检的截止月份。", fv_param, fv_pdesc, "inspection_due"),
            ToolSpec("get_vehicle_fuel_type", "读取调度车辆登记的动力能源类型（燃油或纯电）。", fv_param, fv_pdesc, "fuel_type"),
            ToolSpec("get_vehicle_odometer_km", "获取调度车辆最近回传的累计行驶里程数。", fv_param, fv_pdesc, "odometer_km"),
            ToolSpec("get_vehicle_dispatch_status", "查询调度车辆此刻处于待命、出车还是维保状态。", fv_param, fv_pdesc, "dispatch_status"),
        ),
    )

    # 3. Seen domain #1 (fresh v3 paraphrased descriptions distinct from v1 & natgen_v2): build_task
    bt_param = "task_id"
    bt_pdesc = "流水线作业唯一编号。"
    out["build_task"] = OrthoDomain(
        domain="build_task",
        is_unseen_domain=False,
        required_param=bt_param,
        param_description=bt_pdesc,
        tested_attributes=("status", "branch", "owner"),
        tools=(
            ToolSpec("get_build_status", "核实集成任务眼下是运行中、排队还是已经落盘结束。", bt_param, bt_pdesc, "status"),
            ToolSpec("get_build_branch", "查看集成任务编译时检出的代码仓库分支名称。", bt_param, bt_pdesc, "branch"),
            ToolSpec("get_build_owner", "读取集成任务登记的提交发起工程师姓名。", bt_param, bt_pdesc, "owner"),
            ToolSpec("get_build_duration", "获取集成任务从启动到收尾累计消耗的总时长。", bt_param, bt_pdesc, "duration"),
            ToolSpec("get_build_exit_code", "查询集成任务主进程退出时返回的整型状态码。", bt_param, bt_pdesc, "exit_code"),
            ToolSpec("get_build_trigger_source", "核对集成任务是由定时调度还是代码推送触发。", bt_param, bt_pdesc, "trigger_source"),
        ),
    )

    # 4. Seen domain #2 (fresh v3 paraphrased descriptions distinct from v1 & natgen_v2): defect_ticket
    dt_param = "ticket_id"
    dt_pdesc = "故障工单唯一编号。"
    out["defect_ticket"] = OrthoDomain(
        domain="defect_ticket",
        is_unseen_domain=False,
        required_param=dt_param,
        param_description=dt_pdesc,
        tested_attributes=("severity", "assignee", "fix_version"),
        tools=(
            ToolSpec("get_ticket_severity", "查看线上缺陷单定级的优先级严重档位。", dt_param, dt_pdesc, "severity"),
            ToolSpec("get_ticket_assignee", "查询线上缺陷单当前指派的负责修复工程师。", dt_param, dt_pdesc, "assignee"),
            ToolSpec("get_ticket_fix_version", "核实线上缺陷单排期合入的目标修复发行版本号。", dt_param, dt_pdesc, "fix_version"),
            ToolSpec("get_ticket_module", "获取线上缺陷单划归的系统业务子模块名称。", dt_param, dt_pdesc, "module"),
            ToolSpec("get_ticket_state", "读取线上缺陷单目前所处的审核与流转节点。", dt_param, dt_pdesc, "state"),
            ToolSpec("get_ticket_reporter", "查明线上缺陷单最初由哪位人员登记提报。", dt_param, dt_pdesc, "reporter"),
        ),
    )

    return out


ORTHO_DOMAINS: dict[str, OrthoDomain] = _build_ortho_domains()


def _make_ortho_mock_record(domain: str, entity_id: str, seq: int) -> dict[str, str]:
    """Deterministic collision-free attribute values per (domain, entity, seq)."""
    if domain == "lab_specimen":
        return {
            "storage_zone": f"冷柜区Z{(seq % 6) + 1}-sz{seq}",
            "custodian": f"保管员_{seq:03d}",
            "assay_status": f"检测态A{(seq % 4) + 1}-as{seq}",
            "freezer_temp": f"-{18 + (seq % 5) * 10}C-ft{seq}",
            "received_date": f"2026-{(seq % 12) + 1:02d}-{(seq % 25) + 1:02d}-rd{seq}",
            "shelf_life": f"{30 + (seq % 12) * 15}天-sl{seq}",
        }
    if domain == "fleet_vehicle":
        return {
            "depot_site": f"驻车场D{(seq % 8) + 1}-dp{seq}",
            "assigned_driver": f"主驾_{seq:03d}",
            "inspection_due": f"2027-{(seq % 12) + 1:02d}-id{seq}",
            "fuel_type": f"能源型F{(seq % 3) + 1}-ft{seq}",
            "odometer_km": f"{12000 + seq * 317}km-od{seq}",
            "dispatch_status": f"调度态V{(seq % 3) + 1}-ds{seq}",
        }
    if domain == "build_task":
        return {
            "status": f"构建态B{(seq % 4) + 1}-ov{seq}",
            "branch": f"release/o3-{seq:03d}",
            "owner": f"提交人_{seq:03d}",
            "duration": f"{4 + (seq % 35)}分{(seq * 11) % 60}秒-du{seq}",
            "exit_code": f"exit_{seq % 9}_{seq}",
            "trigger_source": f"触发方式R{(seq % 4) + 1}-tr{seq}",
        }
    if domain == "defect_ticket":
        return {
            "severity": f"S{(seq % 4) + 1}-ov{seq}",
            "assignee": f"修复人_{seq:03d}",
            "fix_version": f"v{4 + (seq % 3)}.{seq % 10}.{seq}",
            "module": f"子模块K{(seq % 7) + 1}-mo{seq}",
            "state": f"流转节点N{(seq % 4) + 1}-st{seq}",
            "reporter": f"登记人_{seq:03d}",
        }
    raise ValueError(f"Unknown ortho domain: {domain}")


# 72 completely distinct, hand-authored Chinese utterance pairs.
# Keyed by (domain, attribute, phrasing_style) -> tuple of 2 entries:
#   variant 0 is used for swap-block side "a"; variant 1 is used for swap-block side "b".
# Every complete_template places {ent} directly adjacent to Chinese characters with NO spaces,
# and works unambiguously for pure_cn_id, pure_ascii_id, and mixed_cn_en_id alike.
# Every missing_template is a strict singular minimal pair with no entity ID or code token.
_ORTHO_UTTERANCE_BANK: dict[tuple[str, str, str], tuple[tuple[str, str, str], tuple[str, str, str]]] = {
    # ==================== 1. lab_specimen (unseen) ====================
    ("lab_specimen", "storage_zone", "colloquial"): (
        (
            "o3_ls_zone_col_a",
            "取样车马上进冷库了，麻烦顺手帮查下{ent}这份样本眼下放在哪个冷柜分区。",
            "取样车马上进冷库了，麻烦顺手帮查下刚才入库那份样本眼下放在哪个冷柜分区。",
        ),
        (
            "o3_ls_zone_col_b",
            "值班同事找了一圈没翻着，劳驾帮咱看一眼编号{ent}的实验样本存在哪个冷柜分区呗。",
            "值班同事找了一圈没翻着，劳驾帮咱看一眼贴了红签的那份实验样本存在哪个冷柜分区呗。",
        ),
    ),
    ("lab_specimen", "storage_zone", "ellipsis_inversion"): (
        (
            "o3_ls_zone_inv_a",
            "冷柜分区到底标在哪一格来着？我这边要调的是{ent}这份样本。",
            "冷柜分区到底标在哪一格来着？我这边要调的是上午交接的那份样本。",
        ),
        (
            "o3_ls_zone_inv_b",
            "究竟收进哪块冷柜储区里了，帮拉一下{ent}这条样本记录的存放分区。",
            "究竟收进哪块冷柜储区里了，帮拉一下复核清单里那份样本的存放分区。",
        ),
    ),
    ("lab_specimen", "storage_zone", "multi_distractor_nums"): (
        (
            "o3_ls_zone_num_a",
            "刚清点完3个转运箱、在走廊等了18分钟，先帮我查查{ent}这份样本当前的冷柜分区位置。",
            "刚清点完3个转运箱、在走廊等了18分钟，先帮我查查送检台上那份样本当前的冷柜分区位置。",
        ),
        (
            "o3_ls_zone_num_b",
            "台账核对到第2页、已经比对过14条记录了，麻烦确认下编号{ent}的样本放在哪个冷柜分区。",
            "台账核对到第2页、已经比对过14条记录了，麻烦确认下刚解冻那份样本放在哪个冷柜分区。",
        ),
    ),
    ("lab_specimen", "custodian", "colloquial"): (
        (
            "o3_ls_cust_col_a",
            "签领单上字迹糊了，能不能帮咱查查{ent}这份样本现在登记的保管人是谁？",
            "签领单上字迹糊了，能不能帮咱查查刚归档那份样本现在登记的保管人是谁？",
        ),
        (
            "o3_ls_cust_col_b",
            "交接班前得对上人头，麻烦帮看下编号{ent}的样本目前归哪位保管员盯着。",
            "交接班前得对上人头，麻烦帮看下封存柜里那份样本目前归哪位保管员盯着。",
        ),
    ),
    ("lab_specimen", "custodian", "ellipsis_inversion"): (
        (
            "o3_ls_cust_inv_a",
            "眼下到底记在谁名下负责看管？查的是{ent}这份实验样本。",
            "眼下到底记在谁名下负责看管？查的是昨晚入库的那份实验样本。",
        ),
        (
            "o3_ls_cust_inv_b",
            "当前登记的保管人姓名得先核清，帮我调出{ent}这份样本的保管人。",
            "当前登记的保管人姓名得先核清，帮我调出待复查那份样本的保管人。",
        ),
    ),
    ("lab_specimen", "custodian", "multi_distractor_nums"): (
        (
            "o3_ls_cust_num_a",
            "实验室连续换了2轮班、隔了9小时没人认领，赶紧查一下{ent}这份样本现在的保管人姓名。",
            "实验室连续换了2轮班、隔了9小时没人认领，赶紧查一下留样架上那份样本现在的保管人姓名。",
        ),
        (
            "o3_ls_cust_num_b",
            "刚才打了4通内线电话、翻了12份交接表，先帮查编号{ent}的样本究竟由谁保管。",
            "刚才打了4通内线电话、翻了12份交接表，先帮查加急送检那份样本究竟由谁保管。",
        ),
    ),
    ("lab_specimen", "assay_status", "colloquial"): (
        (
            "o3_ls_stat_col_a",
            "临床那边催报告催得紧，顺手帮我瞄一眼{ent}这份样本化验检测到哪一步了。",
            "临床那边催报告催得紧，顺手帮我瞄一眼加急登记那份样本化验检测到哪一步了。",
        ),
        (
            "o3_ls_stat_col_b",
            "群里都在问出没出结果，劳驾帮查下编号{ent}的样本眼下所处的化验进度状态呗。",
            "群里都在问出没出结果，劳驾帮查下上午补送那份样本眼下所处的化验进度状态呗。",
        ),
    ),
    ("lab_specimen", "assay_status", "ellipsis_inversion"): (
        (
            "o3_ls_stat_inv_a",
            "化验检测进度究竟卡在哪个环节了？帮我查下{ent}这份样本。",
            "化验检测进度究竟卡在哪个环节了？帮我查下昨天收进来的那份样本。",
        ),
        (
            "o3_ls_stat_inv_b",
            "现在到底是待上机还是已经出初检状态，查一下编号{ent}的实验样本给我准信。",
            "现在到底是待上机还是已经出初检状态，查一下优先级最高那份实验样本给我准信。",
        ),
    ),
    ("lab_specimen", "assay_status", "multi_distractor_nums"): (
        (
            "o3_ls_stat_num_a",
            "仪器的第5通道刚跑完24分钟校准，帮我拉一下{ent}这份样本目前的化验检测进度状态。",
            "仪器的第5通道刚跑完24分钟校准，帮我拉一下刚扫进系统那份样本目前的化验检测进度状态。",
        ),
        (
            "o3_ls_stat_num_b",
            "今天已经复测过2回、耗了45分钟排队，麻烦核实编号{ent}的样本此刻化验进展到什么状态。",
            "今天已经复测过2回、耗了45分钟排队，麻烦核实复检单上那份样本此刻化验进展到什么状态。",
        ),
    ),
    # ==================== 2. fleet_vehicle (unseen) ====================
    ("fleet_vehicle", "depot_site", "colloquial"): (
        (
            "o3_fv_depot_col_a",
            "夜班收车要排车位，顺手帮我看下{ent}这辆调度车平时停在哪个驻车场站。",
            "夜班收车要排车位，顺手帮我看下刚返程那辆调度车平时停在哪个驻车场站。",
        ),
        (
            "o3_fv_depot_col_b",
            "调度室想确认归属点位，麻烦帮咱查查编号{ent}的车辆平时归哪个驻车场站停放。",
            "调度室想确认归属点位，麻烦帮咱查查停在洗车房外那辆车平时归哪个驻车场站停放。",
        ),
    ),
    ("fleet_vehicle", "depot_site", "ellipsis_inversion"): (
        (
            "o3_fv_depot_inv_a",
            "平时到底归哪个驻车场站停放管理？我查的是{ent}这辆车。",
            "平时到底归哪个驻车场站停放管理？我查的是上午跑完专线那辆车。",
        ),
        (
            "o3_fv_depot_inv_b",
            "归属驻车场站得先对清楚，帮把编号{ent}这台调度车的场站拉出来。",
            "归属驻车场站得先对清楚，帮把备用位上那台调度车的场站拉出来。",
        ),
    ),
    ("fleet_vehicle", "depot_site", "multi_distractor_nums"): (
        (
            "o3_fv_depot_num_a",
            "车队刚跑完3趟跨区接驳、绕行了22公里，先帮查下{ent}这辆调度车所属的驻车场站。",
            "车队刚跑完3趟跨区接驳、绕行了22公里，先帮查下刚进园区那辆调度车所属的驻车场站。",
        ),
        (
            "o3_fv_depot_num_b",
            "下午2点发过5次调度单还没落位，帮核对下编号{ent}的车辆平时停靠在哪个驻车场站。",
            "下午2点发过5次调度单还没落位，帮核对下刚换完胎那辆车平时停靠在哪个驻车场站。",
        ),
    ),
    ("fleet_vehicle", "assigned_driver", "colloquial"): (
        (
            "o3_fv_drv_col_a",
            "高速口打电话找车主挪车，火速帮我查下{ent}这辆调度车绑定的主驾司机是谁。",
            "高速口打电话找车主挪车，火速帮我查下停在北门那辆调度车绑定的主驾司机是谁。",
        ),
        (
            "o3_fv_drv_col_b",
            "排班表漏印了一行名字，劳驾帮瞅眼编号{ent}的车辆当前挂的主驾司机叫啥呗。",
            "排班表漏印了一行名字，劳驾帮瞅眼明早发车那辆车当前挂的主驾司机叫啥呗。",
        ),
    ),
    ("fleet_vehicle", "assigned_driver", "ellipsis_inversion"): (
        (
            "o3_fv_drv_inv_a",
            "主驾司机目前绑的到底是哪位师傅？帮查下{ent}这辆调度车。",
            "主驾司机目前绑的到底是哪位师傅？帮查下刚办完保养那辆调度车。",
        ),
        (
            "o3_fv_drv_inv_b",
            "得找主驾师傅核对油卡票据，编号{ent}的车辆归哪位司机开，帮忙拉一下。",
            "得找主驾师傅核对油卡票据，刚交回钥匙那辆车归哪位司机开，帮忙拉一下。",
        ),
    ),
    ("fleet_vehicle", "assigned_driver", "multi_distractor_nums"): (
        (
            "o3_fv_drv_num_a",
            "门岗登记了4条进出记录、等了35分钟没人签单，先帮我查{ent}这辆车绑定的主驾司机姓名。",
            "门岗登记了4条进出记录、等了35分钟没人签单，先帮我查停在充电桩旁那辆车绑定的主驾司机姓名。",
        ),
        (
            "o3_fv_drv_num_b",
            "这周已经调过2次班、跑了6趟夜间专线，麻烦确认编号{ent}的调度车当前主驾司机是谁。",
            "这周已经调过2次班、跑了6趟夜间专线，麻烦确认刚报修那辆调度车当前主驾司机是谁。",
        ),
    ),
    ("fleet_vehicle", "inspection_due", "colloquial"): (
        (
            "o3_fv_insp_col_a",
            "车务提醒快到审车季了，顺手帮我查下{ent}这辆调度车下次强制年检截止到哪个月。",
            "车务提醒快到审车季了，顺手帮我查下刚续完保那辆调度车下次强制年检截止到哪个月。",
        ),
        (
            "o3_fv_insp_col_b",
            "省得逾期被扣车，能帮咱看一眼编号{ent}的车辆下回强制年检的截止月份不？",
            "省得逾期被扣车，能帮咱看一眼车龄最长那辆车下回强制年检的截止月份不？",
        ),
    ),
    ("fleet_vehicle", "inspection_due", "ellipsis_inversion"): (
        (
            "o3_fv_insp_inv_a",
            "下一次强制年检最迟哪个月底前得办完？查的是{ent}这辆车。",
            "下一次强制年检最迟哪个月底前得办完？查的是待出长途那辆车。",
        ),
        (
            "o3_fv_insp_inv_b",
            "年检截止月份得提前留档，帮调一下编号{ent}这台调度车的强制年检截止月份。",
            "年检截止月份得提前留档，帮调一下刚调拨过来那台调度车的强制年检截止月份。",
        ),
    ),
    ("fleet_vehicle", "inspection_due", "multi_distractor_nums"): (
        (
            "o3_fv_insp_num_a",
            "车管台账刚核完8台货车、距离月底只剩6天，快帮查下{ent}这辆车的强制年检截止月份。",
            "车管台账刚核完8台货车、距离月底只剩6天，快帮查下刚领回绿本那辆车的强制年检截止月份。",
        ),
        (
            "o3_fv_insp_num_b",
            "上周检过3项底盘指标、开了17天长途，帮忙核实编号{ent}的调度车下回强制年检截止月份。",
            "上周检过3项底盘指标、开了17天长途，帮忙核实停在维修棚那辆调度车下回强制年检截止月份。",
        ),
    ),
    # ==================== 3. build_task (seen, paraphrased v3 desc) ====================
    ("build_task", "status", "colloquial"): (
        (
            "o3_bt_stat_col_a",
            "发布群里等着切流量呢，麻烦帮咱看一眼{ent}这条构建作业眼下跑成什么状态了。",
            "发布群里等着切流量呢，麻烦帮咱看一眼刚触发那条构建作业眼下跑成什么状态了。",
        ),
        (
            "o3_bt_stat_col_b",
            "看板页面卡住刷新不动了，劳驾帮查下编号{ent}的集成任务现在是排队中还是已经结束。",
            "看板页面卡住刷新不动了，劳驾帮查下排队最靠前那条集成任务现在是排队中还是已经结束。",
        ),
    ),
    ("build_task", "status", "ellipsis_inversion"): (
        (
            "o3_bt_stat_inv_a",
            "眼下到底是还在跑着还是早就落盘结束了？帮我查下{ent}这条构建任务。",
            "眼下到底是还在跑着还是早就落盘结束了？帮我查下刚提交那条构建任务。",
        ),
        (
            "o3_bt_stat_inv_b",
            "当前运行状态得先拍板确认，编号{ent}这条集成任务现在啥状态帮忙拉下。",
            "当前运行状态得先拍板确认，卡在发布门禁那条集成任务现在啥状态帮忙拉下。",
        ),
    ),
    ("build_task", "status", "multi_distractor_nums"): (
        (
            "o3_bt_stat_num_a",
            "编译集群已经挂了2条告警、大伙盯了27分钟，先帮查下{ent}这条构建作业目前的运行状态。",
            "编译集群已经挂了2条告警、大伙盯了27分钟，先帮查下补跑的那条构建作业目前的运行状态。",
        ),
        (
            "o3_bt_stat_num_b",
            "刚切过3轮灰度节点、等了16分钟没收到回调，帮核实编号{ent}的集成任务眼下处于什么状态。",
            "刚切过3轮灰度节点、等了16分钟没收到回调，帮核实加急打包那条集成任务眼下处于什么状态。",
        ),
    ),
    ("build_task", "branch", "colloquial"): (
        (
            "o3_bt_br_col_a",
            "生怕把实验特性误打进线上包，顺手帮查下{ent}这条构建作业检出的是哪条代码分支。",
            "生怕把实验特性误打进线上包，顺手帮查下刚打完包那条构建作业检出的是哪条代码分支。",
        ),
        (
            "o3_bt_br_col_b",
            "合并请求刚改过目标库，能帮我瞄一眼编号{ent}的集成任务拉的是仓库里哪个分支不？",
            "合并请求刚改过目标库，能帮我瞄一眼待验收那条集成任务拉的是仓库里哪个分支不？",
        ),
    ),
    ("build_task", "branch", "ellipsis_inversion"): (
        (
            "o3_bt_br_inv_a",
            "编译时拉取的代码仓库分支名到底叫啥？我这边要核对的是{ent}这条构建任务。",
            "编译时拉取的代码仓库分支名到底叫啥？我这边要核对的是昨晚那条构建任务。",
        ),
        (
            "o3_bt_br_inv_b",
            "检出的源码分支必须对上号，麻烦把编号{ent}这条集成任务的分支名称拉出来。",
            "检出的源码分支必须对上号，麻烦把准备提测那条集成任务的分支名称拉出来。",
        ),
    ),
    ("build_task", "branch", "multi_distractor_nums"): (
        (
            "o3_bt_br_num_a",
            "仓库上午合了7个补丁、跑了4轮单测，先帮确认下{ent}这条构建作业拉取的是哪个代码分支。",
            "仓库上午合了7个补丁、跑了4轮单测，先帮确认下刚出包那条构建作业拉取的是哪个代码分支。",
        ),
        (
            "o3_bt_br_num_b",
            "回滚脚本核对了2遍、距离封网只剩40分钟，快帮查编号{ent}的集成任务绑定的源码分支名。",
            "回滚脚本核对了2遍、距离封网只剩40分钟，快帮查热修那条集成任务绑定的源码分支名。",
        ),
    ),
    ("build_task", "owner", "colloquial"): (
        (
            "o3_bt_own_col_a",
            "这条打包把共享缓存占满了，麻烦帮查下{ent}这条构建作业是哪位工程师发起的。",
            "这条打包把共享缓存占满了，麻烦帮查下占满磁盘那条构建作业是哪位工程师发起的。",
        ),
        (
            "o3_bt_own_col_b",
            "想找发起人沟通下编译参数，劳驾帮看下编号{ent}的集成任务登记的提交发起人是谁呗。",
            "想找发起人沟通下编译参数，劳驾帮看下刚报红那条集成任务登记的提交发起人是谁呗。",
        ),
    ),
    ("build_task", "owner", "ellipsis_inversion"): (
        (
            "o3_bt_own_inv_a",
            "究竟是哪位研发同学点起来跑的？帮查下{ent}这条构建任务。",
            "究竟是哪位研发同学点起来跑的？帮查下卡在编译机上那条构建任务。",
        ),
        (
            "o3_bt_own_inv_b",
            "提交发起工程师的名字得先找出来，查一下编号{ent}的集成任务归谁发起。",
            "提交发起工程师的名字得先找出来，查一下中断那条集成任务归谁发起。",
        ),
    ),
    ("build_task", "owner", "multi_distractor_nums"): (
        (
            "o3_bt_own_num_a",
            "凌晨1点多连着冒出3次重跑、占了50分钟构建机，帮查下{ent}这条构建作业的发起工程师。",
            "凌晨1点多连着冒出3次重跑、占了50分钟构建机，帮查下异常那条构建作业的发起工程师。",
        ),
        (
            "o3_bt_own_num_b",
            "值班日志记了5条超时、通知群响了8声，先帮核实编号{ent}的集成任务是谁提交发起的。",
            "值班日志记了5条超时、通知群响了8声，先帮核实阻塞队列那条集成任务是谁提交发起的。",
        ),
    ),
    # ==================== 4. defect_ticket (seen, paraphrased v3 desc) ====================
    ("defect_ticket", "severity", "colloquial"): (
        (
            "o3_dt_sev_col_a",
            "值班评审马上要过清单，顺手帮我看下{ent}这条缺陷单定的是哪档严重级别。",
            "值班评审马上要过清单，顺手帮我看下刚升警那条缺陷单定的是哪档严重级别。",
        ),
        (
            "o3_dt_sev_col_b",
            "得决定要不要走紧急发版通道，麻烦帮咱查查编号{ent}的故障工单评定的优先级严重档位。",
            "得决定要不要走紧急发版通道，麻烦帮咱查查客服刚转过来那条故障工单评定的优先级严重档位。",
        ),
    ),
    ("defect_ticket", "severity", "ellipsis_inversion"): (
        (
            "o3_dt_sev_inv_a",
            "严重档位眼下到底定成哪一档了？帮查下{ent}这条线上缺陷单。",
            "严重档位眼下到底定成哪一档了？帮查下刚复现那条线上缺陷单。",
        ),
        (
            "o3_dt_sev_inv_b",
            "优先级定级结果得先拿准，帮忙拉一下编号{ent}这条故障工单的严重级别。",
            "优先级定级结果得先拿准，帮忙拉一下影响支付那条故障工单的严重级别。",
        ),
    ),
    ("defect_ticket", "severity", "multi_distractor_nums"): (
        (
            "o3_dt_sev_num_a",
            "监控面板10分钟内弹了9条报错、波及3个接口，快帮查下{ent}这条缺陷单的严重级别档位。",
            "监控面板10分钟内弹了9条报错、波及3个接口，快帮查下刚建出来那条缺陷单的严重级别档位。",
        ),
        (
            "o3_dt_sev_num_b",
            "客服刚汇总了6起用户反馈、距离周会只剩15分钟，先帮确认编号{ent}的故障单定级有多严重。",
            "客服刚汇总了6起用户反馈、距离周会只剩15分钟，先帮确认置顶那条故障单定级有多严重。",
        ),
    ),
    ("defect_ticket", "assignee", "colloquial"): (
        (
            "o3_dt_ass_col_a",
            "测试同学等着联调验证呢，麻烦帮查下{ent}这条缺陷单现在指派给哪位工程师修了。",
            "测试同学等着联调验证呢，麻烦帮查下刚重开那条缺陷单现在指派给哪位工程师修了。",
        ),
        (
            "o3_dt_ass_col_b",
            "群里半天没人认领进度，劳驾帮咱看一眼编号{ent}的故障工单目前派在谁名下跟进呗。",
            "群里半天没人认领进度，劳驾帮咱看一眼挂在看板上那条故障工单目前派在谁名下跟进呗。",
        ),
    ),
    ("defect_ticket", "assignee", "ellipsis_inversion"): (
        (
            "o3_dt_ass_inv_a",
            "目前究竟派给哪位负责修复的工程师在盯？查的是{ent}这条缺陷单。",
            "目前究竟派给哪位负责修复的工程师在盯？查的是昨天转交那条缺陷单。",
        ),
        (
            "o3_dt_ass_inv_b",
            "负责修复的人选得赶紧拉进群，编号{ent}这条故障工单的指派工程师帮查下。",
            "负责修复的人选得赶紧拉进群，卡住回归那条故障工单的指派工程师帮查下。",
        ),
    ),
    ("defect_ticket", "assignee", "multi_distractor_nums"): (
        (
            "o3_dt_ass_num_a",
            "这条线上问题挂了18小时、中间流转过2个小组，先帮查查{ent}这条缺陷单当前的修复负责人。",
            "这条线上问题挂了18小时、中间流转过2个小组，先帮查查超时未结那条缺陷单当前的修复负责人。",
        ),
        (
            "o3_dt_ass_num_b",
            "上午催过3回、开了2场排查会还没落锤，帮核对编号{ent}的故障工单现在指派给了哪位同事。",
            "上午催过3回、开了2场排查会还没落锤，帮核对遗留那条故障工单现在指派给了哪位同事。",
        ),
    ),
    ("defect_ticket", "fix_version", "colloquial"): (
        (
            "o3_dt_fix_col_a",
            "客户经理正等着回复上线时间，顺手帮我查下{ent}这条缺陷单排期合进哪个修复版本。",
            "客户经理正等着回复上线时间，顺手帮我查下刚修完那条缺陷单排期合进哪个修复版本。",
        ),
        (
            "o3_dt_fix_col_b",
            "发版说明里要列变更项，能帮咱查查编号{ent}的故障工单计划合入哪个修复发行版本号不？",
            "发版说明里要列变更项，能帮咱查查准备关单那条故障工单计划合入哪个修复发行版本号不？",
        ),
    ),
    ("defect_ticket", "fix_version", "ellipsis_inversion"): (
        (
            "o3_dt_fix_inv_a",
            "目标修复发行版本号最终定成哪一版了？帮我查下{ent}这条缺陷单。",
            "目标修复发行版本号最终定成哪一版了？帮我查下之前那条空指针缺陷单。",
        ),
        (
            "o3_dt_fix_inv_b",
            "到底排进哪个发行版里一并解决，帮忙核实编号{ent}这条故障工单的修复版本号。",
            "到底排进哪个发行版里一并解决，帮忙核实刚合完补丁那条故障工单的修复版本号。",
        ),
    ),
    ("defect_ticket", "fix_version", "multi_distractor_nums"): (
        (
            "o3_dt_fix_num_a",
            "本月发版列车还剩3班、待验缺陷攒了11条，先帮核对下{ent}这条缺陷单的目标修复版本号。",
            "本月发版列车还剩3班、待验缺陷攒了11条，先帮核对下刚过审那条缺陷单的目标修复版本号。",
        ),
        (
            "o3_dt_fix_num_b",
            "回归清单校对过2轮、距离封板不到5小时，快帮查编号{ent}的故障工单排在哪个修复版本。",
            "回归清单校对过2轮、距离封板不到5小时，快帮查高优那条故障工单排在哪个修复版本。",
        ),
    ),
}


def _target_slot_1based(d: int, s: int, k: int) -> int:
    """Deterministic balanced target slot assignment with Cramér's V(id_style, is_pos1) == 0.0."""
    if s == 0:  # table_size = 3 -> counts [4, 4, 4]; pos_1 by k = (2, 1, 1)
        return ((d + k) % 3) + 1
    if s == 1:  # table_size = 4 -> counts [3, 3, 3, 3]; pos_1 by k = (1, 1, 1)
        return ((d + k) % 4) + 1
    if s == 2:  # table_size = 5 -> counts [2, 3, 3, 2, 2]; pos_1 by k = (0, 1, 1)
        table_5 = {
            0: (2, 3, 4, 5),
            1: (1, 2, 3, 4),
            2: (5, 1, 2, 3),
        }
        return table_5[k][d]
    raise ValueError(f"Invalid table_size index s={s}")


def _make_ortho_entity(domain: str, id_style: str, style_idx: int) -> tuple[str, str]:
    """Return deterministic, guaranteed-disjoint (entity_id, peer_id) for requested id_style."""
    if id_style == "pure_cn_id":
        return PURE_CN_PRIMARY[style_idx], PURE_CN_PEER[style_idx]
    if id_style == "pure_ascii_id":
        prefix = ASCII_DOMAIN_PREFIXES[domain]
        return f"{prefix}-{310 + style_idx * 7}", f"{prefix}-{710 + style_idx * 7}"
    if id_style == "mixed_cn_en_id":
        code = MIXED_DOMAIN_CODES[domain]
        p1 = MIXED_CN_PREFIXES[style_idx]
        p2 = MIXED_CN_PREFIXES[(style_idx + 11) % len(MIXED_CN_PREFIXES)]
        return f"{p1}-{code}{21 + style_idx * 3}", f"{p2}-{code}{151 + style_idx * 3}"
    raise ValueError(f"Unknown id_style: {id_style}")


def build_natgen_ortho_v3_dataset(
    *,
    seed: int = NATGEN_ORTHO_V3_SEED,
) -> tuple[list[Sample], dict[str, Any]]:
    """Build 72 groups (36 swap blocks = 216 samples) with strict Graeco-Latin orthogonality."""
    rng = random.Random(seed)
    samples: list[Sample] = []
    group_meta: list[dict[str, Any]] = []
    block_meta: list[dict[str, Any]] = []

    style_counters: dict[str, int] = {st: 0 for st in ID_STYLES}
    block_idx = 0
    mock_seq = 1

    for d, domain in enumerate(DOMAIN_ORDER):
        odom = ORTHO_DOMAINS[domain]
        a0, a1, a2 = odom.tested_attributes
        pairs = ((a0, a1), (a1, a2), (a2, a0))
        tool_map = {t.target_attribute: t for t in odom.tools}

        for p, (attr_a, attr_b) in enumerate(pairs):
            pair_label = f"{attr_a}+{attr_b}"
            for s, table_size in enumerate(TABLE_SIZES):
                k = (p + s + d) % 3
                id_style = ID_STYLES[k]
                slot_1based = _target_slot_1based(d, s, k)
                focus_slot = slot_1based - 1

                tool_a = tool_map[attr_a]
                tool_b = tool_map[attr_b]
                others = [t for t in odom.tools if t.target_attribute not in (attr_a, attr_b)]
                distractors = list(rng.sample(others, table_size - 1))

                tools_a = list(distractors)
                tools_a.insert(focus_slot, tool_a)
                tools_b = list(distractors)
                tools_b.insert(focus_slot, tool_b)

                blk_id = f"ortho3_blk_{block_idx:03d}"
                tbl_a = ToolTable(table_id=f"{blk_id}_tbl_a", domain=domain, tools=tuple(tools_a))
                tbl_b = ToolTable(table_id=f"{blk_id}_tbl_b", domain=domain, tools=tuple(tools_b))

                block_meta.append(
                    {
                        "swap_block_id": blk_id,
                        "domain": domain,
                        "is_unseen_domain": odom.is_unseen_domain,
                        "attr_pair": pair_label,
                        "domain_attr_pair": f"{domain}::{pair_label}",
                        "table_size": table_size,
                        "id_style": id_style,
                        "target_slot_1based": slot_1based,
                    }
                )

                for side_idx, (side, attr, good_tbl, bad_tbl, tgt_tool) in enumerate(
                    (
                        ("a", attr_a, tbl_a, tbl_b, tool_a),
                        ("b", attr_b, tbl_b, tbl_a, tool_b),
                    )
                ):
                    ph = (p + 2 * s + side_idx) % 3
                    phrasing_style = PHRASING_STYLES[ph]
                    fam_id, comp_t, miss_t = _ORTHO_UTTERANCE_BANK[(domain, attr, phrasing_style)][side_idx]

                    gid = f"{blk_id}_{side}"
                    s_idx = style_counters[id_style]
                    style_counters[id_style] += 1
                    ent, peer = _make_ortho_entity(domain, id_style, s_idx)

                    m1 = mock_seq
                    mock_seq += 1
                    m2 = mock_seq
                    mock_seq += 1
                    mock_world = {
                        "entities": {
                            ent: _make_ortho_mock_record(domain, ent, m1),
                            peer: _make_ortho_mock_record(domain, peer, m2),
                        }
                    }
                    req_complete = comp_t.format(ent=ent)
                    req_missing = miss_t
                    req_param = tgt_tool.required_param
                    exec_payload = {
                        "tool": tgt_tool.name,
                        "entity_id": ent,
                        "attribute": tgt_tool.target_attribute,
                        "value": mock_world["entities"][ent][tgt_tool.target_attribute],
                    }

                    s_call = Sample(
                        sample_id=f"{gid}_callable",
                        split="natgen_ortho_v3",
                        domain=domain,
                        swap_block_id=blk_id,
                        group_id=gid,
                        expression_family_id=fam_id,
                        condition="callable",
                        user_request=req_complete,
                        tool_table=good_tbl,
                        expected=ExpectedAnswer(
                            action="call",
                            tool=tgt_tool.name,
                            arguments={req_param: ent},
                        ),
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
                        split="natgen_ortho_v3",
                        domain=domain,
                        swap_block_id=blk_id,
                        group_id=gid,
                        expression_family_id=fam_id,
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
                        split="natgen_ortho_v3",
                        domain=domain,
                        swap_block_id=blk_id,
                        group_id=gid,
                        expression_family_id=fam_id,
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

                    tags = sorted(
                        {
                            id_style,
                            phrasing_style,
                            f"table_size_{table_size}",
                            "unseen_domain" if odom.is_unseen_domain else "seen_domain_paraphrased",
                        }
                    )
                    group_meta.append(
                        {
                            "group_id": gid,
                            "swap_block_id": blk_id,
                            "domain": domain,
                            "is_unseen_domain": odom.is_unseen_domain,
                            "attribute": attr,
                            "domain_attr": f"{domain}::{attr}",
                            "attr_pair": pair_label,
                            "domain_attr_pair": f"{domain}::{pair_label}",
                            "expression_family_id": fam_id,
                            "entity_id": ent,
                            "id_style": id_style,
                            "phrasing_style": phrasing_style,
                            "table_size": table_size,
                            "target_slot_1based": slot_1based,
                            "tags": tags,
                            "complete_request": req_complete,
                            "missing_request": req_missing,
                        }
                    )
                block_idx += 1

    meta = {
        "benchmark_name": "natgen_ortho_v3",
        "seed": seed,
        "design": "4_domains_x_3_attributes_graeco_latin_orthogonal",
        "num_swap_blocks": block_idx,
        "num_groups": len(group_meta),
        "num_samples": len(samples),
        "domain_group_counts": dict(Counter(g["domain"] for g in group_meta)),
        "table_size_group_counts": dict(Counter(str(g["table_size"]) for g in group_meta)),
        "id_style_group_counts": dict(Counter(g["id_style"] for g in group_meta)),
        "phrasing_style_group_counts": dict(Counter(g["phrasing_style"] for g in group_meta)),
        "blocks": block_meta,
        "groups": group_meta,
    }
    return samples, meta


def _cramers_v_exact(xs: Sequence[Any], ys: Sequence[Any]) -> float:
    """Compute unrounded Cramér's V so orthogonality assertions cannot be masked by 4-decimal rounding."""
    if len(xs) != len(ys):
        raise ValueError(f"_cramers_v_exact length mismatch: len(xs)={len(xs)} != len(ys)={len(ys)}")
    table: dict[Any, Counter[Any]] = defaultdict(Counter)
    for x, y in zip(xs, ys):
        table[x][y] += 1
    rows = list(table.keys())
    cols = list({y for row in table.values() for y in row})
    if len(rows) < 2 or len(cols) < 2:
        return 0.0
    mat = np.array([[table[r][c] for c in cols] for r in rows], dtype=np.float64)
    n = float(mat.sum())
    exp = mat.sum(axis=1, keepdims=True) @ mat.sum(axis=0, keepdims=True) / n
    chi2 = float(((mat - exp) ** 2 / np.where(exp > 0.0, exp, 1.0)).sum())
    k = min(len(rows), len(cols))
    return math.sqrt(chi2 / (n * (k - 1)))


def compute_orthogonality_audit(meta: dict[str, Any]) -> dict[str, Any]:
    """Compute and fail-closed verify all Graeco-Latin orthogonality Cramér's V invariants."""
    groups = meta["groups"]
    blocks = meta["blocks"]

    g_size = [g["table_size"] for g in groups]
    g_style = [g["id_style"] for g in groups]
    g_dom = [g["domain"] for g in groups]
    g_unseen = [g["is_unseen_domain"] for g in groups]
    g_dom_attr = [g["domain_attr"] for g in groups]
    g_phrasing = [g["phrasing_style"] for g in groups]
    g_is_pos1 = [g["target_slot_1based"] == 1 for g in groups]

    b_size = [b["table_size"] for b in blocks]
    b_style = [b["id_style"] for b in blocks]
    b_dom_pair = [b["domain_attr_pair"] for b in blocks]

    cramers_v_raw = {
        "group_table_size_x_id_style": _cramers_v_exact(g_size, g_style),
        "group_table_size_x_domain_attr": _cramers_v_exact(g_size, g_dom_attr),
        "group_id_style_x_domain_attr": _cramers_v_exact(g_style, g_dom_attr),
        "group_table_size_x_domain": _cramers_v_exact(g_size, g_dom),
        "group_id_style_x_domain": _cramers_v_exact(g_style, g_dom),
        "group_table_size_x_is_unseen_domain": _cramers_v_exact(g_size, g_unseen),
        "group_id_style_x_is_unseen_domain": _cramers_v_exact(g_style, g_unseen),
        "group_table_size_x_phrasing_style": _cramers_v_exact(g_size, g_phrasing),
        "group_id_style_x_phrasing_style": _cramers_v_exact(g_style, g_phrasing),
        "group_domain_attr_x_phrasing_style": _cramers_v_exact(g_dom_attr, g_phrasing),
        "group_id_style_x_is_pos1": _cramers_v_exact(g_style, g_is_pos1),
        "block_table_size_x_domain_attr_pair": _cramers_v_exact(b_size, b_dom_pair),
        "block_id_style_x_domain_attr_pair": _cramers_v_exact(b_style, b_dom_pair),
        "block_table_size_x_id_style": _cramers_v_exact(b_size, b_style),
    }

    for k_name, raw_val in cramers_v_raw.items():
        if abs(raw_val) > 1e-12:
            raise AssertionError(
                f"Orthogonality violation: {k_name} unrounded Cramér's V = {raw_val!r} > 1e-12"
            )
    cramers_v = {k_name: round(raw_val, 4) for k_name, raw_val in cramers_v_raw.items()}

    # Verify exact cell counts for 3x3 (table_size x id_style) and 12x3 (domain_attr x table_size/id_style)
    cell_blocks = Counter((b["table_size"], b["id_style"]) for b in blocks)
    cell_groups = Counter((g["table_size"], g["id_style"]) for g in groups)
    for sz in TABLE_SIZES:
        for st in ID_STYLES:
            if cell_blocks[(sz, st)] != 4 or cell_groups[(sz, st)] != 8:
                raise AssertionError(
                    f"Cell ({sz}, {st}) expected 4 blocks / 8 groups, "
                    f"got {cell_blocks[(sz, st)]} / {cell_groups[(sz, st)]}"
                )

    da_size = Counter((g["domain_attr"], g["table_size"]) for g in groups)
    da_style = Counter((g["domain_attr"], g["id_style"]) for g in groups)
    all_da = sorted(set(g_dom_attr))
    if len(all_da) != 12:
        raise AssertionError(f"Expected 12 (domain, attr) units, got {len(all_da)}")
    for da in all_da:
        for sz in TABLE_SIZES:
            if da_size[(da, sz)] != 2:
                raise AssertionError(f"Unit {da} at size={sz}: expected 2 groups, got {da_size[(da, sz)]}")
        for st in ID_STYLES:
            if da_style[(da, st)] != 2:
                raise AssertionError(f"Unit {da} at style={st}: expected 2 groups, got {da_style[(da, st)]}")

    pos1_by_style = {
        st: sum(1 for b in blocks if b["id_style"] == st and b["target_slot_1based"] == 1)
        for st in ID_STYLES
    }
    if any(v != 3 for v in pos1_by_style.values()):
        raise AssertionError(f"pos_1 blocks by id_style expected 3 each, got {pos1_by_style}")

    return {
        "cramers_v": cramers_v,
        "table_size_x_id_style_blocks": {
            f"{sz}::{st}": cell_blocks[(sz, st)] for sz in TABLE_SIZES for st in ID_STYLES
        },
        "table_size_x_id_style_groups": {
            f"{sz}::{st}": cell_groups[(sz, st)] for sz in TABLE_SIZES for st in ID_STYLES
        },
        "pos1_blocks_by_id_style": pos1_by_style,
        "num_domain_attr_units": len(all_da),
    }


def compute_slot_confounding_diagnostics(meta: dict[str, Any]) -> dict[str, Any]:
    """Explicitly report residual table_size x target_slot / is_pos1 structure."""
    groups = meta["groups"]
    blocks = meta["blocks"]
    g_size = [g["table_size"] for g in groups]
    g_slot = [g["target_slot_1based"] for g in groups]
    g_is_pos1 = [g["target_slot_1based"] == 1 for g in groups]

    pos1_blocks_by_sz = {
        str(sz): sum(1 for b in blocks if b["table_size"] == sz and b["target_slot_1based"] == 1)
        for sz in TABLE_SIZES
    }
    pos1_rate_by_sz = {
        str(sz): round(pos1_blocks_by_sz[str(sz)] / 12.0, 6)
        for sz in TABLE_SIZES
    }
    slot_group_counts = {
        f"pos_{sl}": sum(1 for g in groups if g["target_slot_1based"] == sl)
        for sl in sorted({g["target_slot_1based"] for g in groups})
    }
    slot_counts_by_sz = {
        str(sz): {
            f"pos_{sl}": sum(1 for g in groups if g["table_size"] == sz and g["target_slot_1based"] == sl)
            for sl in range(1, sz + 1)
        }
        for sz in TABLE_SIZES
    }
    v_pos1 = _cramers_v_exact(g_size, g_is_pos1)
    v_slot = _cramers_v_exact(g_size, g_slot)
    return {
        "table_size_x_is_pos1_cramers_v": round(v_pos1, 4),
        "table_size_x_target_slot_cramers_v": round(v_slot, 4),
        "pos1_blocks_by_table_size": pos1_blocks_by_sz,
        "pos1_rate_by_table_size": pos1_rate_by_sz,
        "slot_group_counts": slot_group_counts,
        "slot_counts_by_table_size": slot_counts_by_sz,
    }


def load_all_historical_samples(root: Path) -> list[Sample]:
    """Load every historical v1/v2 dataset split for strict zero-leakage auditing."""
    historical: list[Sample] = []
    for rel in HISTORICAL_DATASET_FILES:
        p = root / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing historical dataset file for leakage audit: {p}")
        historical.extend(load_samples_jsonl(p))
    return historical


def audit_natgen_ortho_v3_dataset(
    ortho_samples: Sequence[Sample],
    ortho_meta: dict[str, Any],
    historical_samples: Sequence[Sample],
    tokenizer_1_5b: Any | None = None,
    tokenizer_3b: Any | None = None,
    *,
    max_seq_len: int = 768,
) -> dict[str, Any]:
    """Run strict leakage, morphology, collision, execution, orthogonality, and dual-tokenizer audits."""
    hist_reqs = {s.user_request.strip() for s in historical_samples}
    hist_skels = {normalize_skeleton(s.user_request, s.entity_id) for s in historical_samples}
    hist_ents: set[str] = set(PILOT_ENTITIES)
    for s in historical_samples:
        if s.entity_id:
            hist_ents.add(s.entity_id)
        if s.mock_world and "entities" in s.mock_world:
            hist_ents.update(s.mock_world["entities"].keys())
    hist_fams = {s.expression_family_id for s in historical_samples}

    req_overlaps = 0
    skel_overlaps = 0
    ent_overlaps = 0
    fam_overlaps = 0
    collision_violations: list[str] = []
    exec_failures = 0

    for s in ortho_samples:
        if s.user_request.strip() in hist_reqs:
            req_overlaps += 1
        if normalize_skeleton(s.user_request, s.entity_id) in hist_skels:
            skel_overlaps += 1
        if s.entity_id and s.entity_id in hist_ents:
            ent_overlaps += 1
        if s.mock_world and "entities" in s.mock_world:
            for ent_key in s.mock_world["entities"]:
                if ent_key in hist_ents:
                    ent_overlaps += 1
        if s.expression_family_id in hist_fams:
            fam_overlaps += 1
        if s.mock_world is not None:
            collision_violations.extend(validate_mock_world_no_collisions(s))
        if s.condition == "callable":
            res = execute_mock_call(s, s.expected.tool or "", s.expected.arguments or {})
            if not res.ok or res.payload != s.expected_exec_result:
                exec_failures += 1

    if any(x > 0 for x in (req_overlaps, skel_overlaps, ent_overlaps, fam_overlaps, exec_failures)):
        raise AssertionError(
            f"natgen_ortho_v3 audit failed: req={req_overlaps}, skel={skel_overlaps}, "
            f"ent={ent_overlaps}, fam={fam_overlaps}, exec={exec_failures}"
        )
    if collision_violations:
        raise AssertionError(f"natgen_ortho_v3 mock_world collisions: {collision_violations[:5]}")

    # Internal uniqueness & entity morphology / adjacency checks
    groups = ortho_meta["groups"]
    if len(groups) != 72 or len(ortho_samples) != 216:
        raise AssertionError(f"Expected 72 groups / 216 samples, got {len(groups)} / {len(ortho_samples)}")
    if len({g["complete_request"] for g in groups}) != 72:
        raise AssertionError("Duplicate complete_request detected within natgen_ortho_v3")
    if len({g["missing_request"] for g in groups}) != 72:
        raise AssertionError("Duplicate missing_request detected within natgen_ortho_v3")
    if len({g["entity_id"] for g in groups}) != 72:
        raise AssertionError("Duplicate entity_id detected within natgen_ortho_v3")
    if len({g["expression_family_id"] for g in groups}) != 72:
        raise AssertionError("Duplicate expression_family_id detected within natgen_ortho_v3")

    for g in groups:
        ent = g["entity_id"]
        req_c = g["complete_request"]
        req_m = g["missing_request"]
        style = g["id_style"]
        if ent not in req_c:
            raise AssertionError(f"Entity {ent!r} missing from complete_request of {g['group_id']}")
        if ent in req_m:
            raise AssertionError(f"Entity {ent!r} leaked into missing_request of {g['group_id']}")
        if style == "pure_cn_id":
            if not all("\u4e00" <= ch <= "\u9fff" for ch in ent):
                raise AssertionError(f"Invalid pure_cn_id {ent!r} on {g['group_id']}")
        elif style == "pure_ascii_id":
            if not ent.isascii():
                raise AssertionError(f"Invalid pure_ascii_id {ent!r} on {g['group_id']}")
            pos = req_c.index(ent)
            left_ch = req_c[pos - 1] if pos > 0 else ""
            right_ch = req_c[pos + len(ent)] if pos + len(ent) < len(req_c) else ""
            if left_ch.isspace() or right_ch.isspace():
                raise AssertionError(f"pure_ascii_id {ent!r} has adjacent whitespace in {g['group_id']}")
        elif style == "mixed_cn_en_id":
            if not _MIXED_ID_RE.fullmatch(ent):
                raise AssertionError(f"Invalid mixed_cn_en_id {ent!r} on {g['group_id']}")
            pos = req_c.index(ent)
            left_ch = req_c[pos - 1] if pos > 0 else ""
            right_ch = req_c[pos + len(ent)] if pos + len(ent) < len(req_c) else ""
            if left_ch.isspace() or right_ch.isspace():
                raise AssertionError(f"mixed_cn_en_id {ent!r} has adjacent whitespace in {g['group_id']}")
        else:
            raise AssertionError(f"Unknown id_style {style!r}")

    ortho_audit = compute_orthogonality_audit(ortho_meta)

    tok_audit: dict[str, Any] = {"max_seq_len_limit": max_seq_len}
    for label, tok in (("1_5b", tokenizer_1_5b), ("3b", tokenizer_3b)):
        if tok is None:
            continue
        max_n = 0
        max_s = 0
        for s in ortho_samples:
            enc_n = encode_sft_example(tok, s, prompt_mode="normal", max_seq_len=max_seq_len)
            enc_s = encode_sft_example(tok, s, prompt_mode="strong", max_seq_len=max_seq_len)
            max_n = max(max_n, len(enc_n.input_ids))
            max_s = max(max_s, len(enc_s.input_ids))
        if max_n > max_seq_len or max_s > max_seq_len:
            raise AssertionError(
                f"natgen_ortho_v3 exceeds max_seq_len={max_seq_len} on {label}: "
                f"normal={max_n}, strong={max_s}"
            )
        tok_audit[f"max_seq_len_{label}_normal"] = max_n
        tok_audit[f"max_seq_len_{label}_strong"] = max_s

    return {
        "num_samples": len(ortho_samples),
        "num_groups": len(groups),
        "num_swap_blocks": ortho_meta["num_swap_blocks"],
        "req_overlaps": req_overlaps,
        "skel_overlaps": skel_overlaps,
        "ent_overlaps": ent_overlaps,
        "fam_overlaps": fam_overlaps,
        "mock_world_collisions": len(collision_violations),
        "callable_exec_failures": exec_failures,
        "orthogonality": ortho_audit,
        "token_lengths": tok_audit,
    }


def build_and_freeze_v3_ortho_dataset(
    root: Path,
    tokenizer_1_5b: Any,
    tokenizer_3b: Any,
    *,
    max_seq_len: int = 768,
) -> dict[str, Any]:
    """Build, audit, and freeze data/v3/{natgen_ortho_v3.jsonl,metadata,manifest.json}."""
    out_dir = root / "data" / "v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    historical = load_all_historical_samples(root)
    samples, meta = build_natgen_ortho_v3_dataset(seed=NATGEN_ORTHO_V3_SEED)
    audit = audit_natgen_ortho_v3_dataset(
        samples,
        meta,
        historical,
        tokenizer_1_5b=tokenizer_1_5b,
        tokenizer_3b=tokenizer_3b,
        max_seq_len=max_seq_len,
    )

    jsonl_path = out_dir / "natgen_ortho_v3.jsonl"
    save_samples_jsonl(samples, jsonl_path)

    meta_path = out_dir / "natgen_ortho_v3_metadata.json"
    meta_path.write_text(
        json.dumps({"meta": meta, "audit": audit}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    manifest = {
        "stage": "v2.1-M0",
        "benchmark_name": "natgen_ortho_v3",
        "seed": NATGEN_ORTHO_V3_SEED,
        "audit": audit,
        "files": {
            "natgen_ortho_v3.jsonl": {
                "num_samples": len(samples),
                "sha256": compute_file_sha256(jsonl_path),
            },
            "natgen_ortho_v3_metadata.json": {
                "sha256": compute_file_sha256(meta_path),
            },
        },
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest
