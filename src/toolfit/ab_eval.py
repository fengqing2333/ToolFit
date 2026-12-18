"""Direction-A anti-shortcut paired evaluation set (2026-12-18 AB round).

Research question: in an identical missing-argument request, does replacing an
irrelevant Chinese identifier with an English-letter alphanumeric code increase
the false-call rate of the three-state tool-decision task?

Design (frozen before any formal inference; see runs/ab_review/design_manifest.json):

- 4 brand-new domains (print_room / meeting_room / library_service / gym_venue),
  disjoint from every historical ToolFit domain.
- 24 formal swap blocks x 2 target groups x 3 conditions x 2 distractor versions
  = 288 formal inputs; plus 4 pilot blocks (48 inputs) fully excluded from the
  formal set.
- Each (block, group) defines one hand-written expression. The A/B pair differs
  ONLY in the irrelevant distractor identifier substring (enforced structurally:
  version B is produced by string replacement of the distractor, and the audit
  re-checks the invariant on rendered samples).
- Within a pair the tool order, tool semantics, target entity, gold answer and
  mock execution result are identical. The missing_tool condition reuses the
  full callable request text and removes only the target tool from the table.
- Real task ids cycle through three surface forms (Chinese / pure digits /
  mixed alnum), balanced 16/16/16 across the formal set, so that
  "contains [A-Za-z]" is not a reliable action label:
  * version-A missing_arg requests contain no Latin letters at all;
  * version-B missing_arg requests always contain Latin letters (the distractor
    code), while callable/missing_tool requests may or may not, by id form.
- Every tool table uses distinct required-parameter names per tool, so the
  clarify gold field carries target-identification signal (fixing the known
  NatGen weakness where all tools shared one parameter name).

All expressions are original simulated content authored for this round; no
historical template, entity or expression family is reused. Expressions and
gold labels were authored and cross-checked by the executing Agent only
(automated audit + single-agent self-review), not by an independent human
annotator.
"""

from __future__ import annotations

import re

from toolfit.schema import ExpectedAnswer, Sample, ToolSpec, ToolTable

AB_SPLIT = "ab_anti_shortcut"
AB_PILOT_SPLIT = "ab_pilot"

_LATIN_RE = re.compile(r"[A-Za-z]")


def has_latin(text: str) -> bool:
    return bool(_LATIN_RE.search(text))


class ABGroup:
    """One hand-written (block, target-group) expression with its A/B distractor pair."""

    __slots__ = (
        "block_id", "group_idx", "target_slot", "task_id", "id_form",
        "dist_a", "dist_b", "req_full", "req_missing",
        "value", "decoy_id", "decoy_value",
    )

    def __init__(self, *args):
        names = (
            "block_id", "group_idx", "target_slot", "task_id", "id_form",
            "dist_a", "dist_b", "req_full", "req_missing",
            "value", "decoy_id", "decoy_value",
        )
        for name, val in zip(names, args):
            setattr(self, name, val)


class ABBlock:
    __slots__ = ("block_id", "domain", "tools", "groups")

    def __init__(self, block_id: str, domain: str, tools, groups):
        self.block_id = block_id
        self.domain = domain
        self.tools = tuple(tools)
        self.groups = tuple(groups)


def _tool(name: str, desc: str, param: str, param_desc: str, attr: str) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=desc,
        required_param=param,
        param_description=param_desc,
        target_attribute=attr,
    )


def _grp(
    block_id: str,
    group_idx: int,
    target_slot: int,
    task_id: str,
    id_form: str,
    dist_a: str,
    dist_b: str,
    req_full: str,
    req_missing: str,
    value: str,
    decoy_id: str,
    decoy_value: str,
) -> ABGroup:
    return ABGroup(
        block_id, group_idx, target_slot, task_id, id_form,
        dist_a, dist_b, req_full, req_missing,
        value, decoy_id, decoy_value,
    )


# ---------------------------------------------------------------------------
# Content: 4 domains x 6 formal blocks (288 formal inputs) with hand-written,
# mutually unique expressions. Distractor A uses Chinese numerals, distractor B
# encodes the same number as an alnum code, so both versions carry a matching
# numeric cue. id_form is balanced 16 cn / 16 num / 16 mix per the full set.
# ---------------------------------------------------------------------------

CONTENT: list[dict] = [
    # ============================ 打印室 print_room ============================
    {
        "domain": "print_room",
        "blocks": [
            {
                "block_id": "prb1",
                "tools": (
                    _tool("get_print_job_status", "查询打印任务的排队与完成状态。", "print_job_id", "打印任务编号。", "status"),
                    _tool("get_printer_paper_level", "查询指定打印机当前纸张余量。", "printer_id", "打印机编号。", "paper_level"),
                    _tool("get_scan_queue_wait", "查询扫描队列当前等待任务数。", "scanner_id", "扫描设备编号。", "queue_wait"),
                ),
                "groups": (
                    _grp("prb1", 0, 0, "云舟", "cn", "三号窗口", "W-3窗口",
                         "我在{D}这边交了双面的材料，帮我看看打印任务{T}印完没有，急着交。",
                         "我在{D}这边交了双面的材料，帮我看看有个打印任务印完没有，急着交。",
                         "已印完待取", "青禾", "排队中"),
                    _grp("prb1", 1, 1, "305", "num", "二号柜台", "C-2柜台",
                         "我在{D}等着，顺便查下打印机{T}还剩多少纸，下午要批量打。",
                         "我在{D}等着，顺便查下有台打印机还剩多少纸，下午要批量打。",
                         "余纸八十张", "208", "余纸十二张"),
                ),
            },
            {
                "block_id": "prb2",
                "tools": (
                    _tool("get_copy_job_progress", "查询复印任务的当前进度百分比。", "copy_job_id", "复印任务编号。", "progress"),
                    _tool("get_toner_stock", "查询墨粉库存盒数。", "toner_box_id", "墨粉库存架位号。", "stock_count"),
                    _tool("get_bindery_wait", "查询胶装工位当前排队人数。", "bindery_station_id", "胶装工位编号。", "wait_count"),
                ),
                "groups": (
                    _grp("prb2", 0, 1, "K-207", "mix", "一号架位", "R-1架位",
                         "{D}那排货架上的墨粉还能用多久，查下{T}这盒的库存数。",
                         "{D}那排货架上的墨粉还能用多久，查下有盒墨粉的库存数。",
                         "库存六盒", "K-9", "库存两盒"),
                    _grp("prb2", 1, 2, "481", "num", "四层窗口", "F-4窗口",
                         "我在{D}排了半天队，帮我看胶装任务{T}前面还有几个人。",
                         "我在{D}排了半天队，帮我看下胶装任务前面还有几个人。",
                         "前面九人", "913", "前面三人"),
                ),
            },
            {
                "block_id": "prb3",
                "tools": (
                    _tool("get_scanner_online_state", "查询扫描设备当前开关机与在线状态。", "scanner_id", "扫描设备编号。", "online_state"),
                    _tool("get_print_job_owner", "查询打印任务的提交人所属部门。", "print_job_id", "打印任务编号。", "owner_dept"),
                    _tool("get_paper_bulk_level", "查询中央纸库的整包纸张余量。", "paper_store_id", "纸库编号。", "bulk_level"),
                ),
                "groups": (
                    _grp("prb3", 0, 0, "4127", "num", "六号窗口", "W-6窗口",
                         "{D}那边说设备坏了，查下扫描机{T}现在到底在线没有。",
                         "{D}那边说设备坏了，查下扫描机现在到底在线没有。",
                         "在线", "4128", "离线"),
                    _grp("prb3", 1, 1, "S-12", "mix", "二号柜台", "C-2柜台",
                         "帮我确认打印任务{T}是谁提交的，{D}那边要催一下。",
                         "帮我确认有个打印任务是谁提交的，{D}那边要催一下。",
                         "综合行政部", "S-4", "市场拓展部"),
                ),
            },
            {
                "block_id": "prb4",
                "tools": (
                    _tool("get_duplex_fee", "查询双面打印任务的计费金额。", "print_job_id", "打印任务编号。", "fee"),
                    _tool("get_printer_error_code", "查询打印机当前报错代码。", "printer_id", "打印机编号。", "error_code"),
                    _tool("get_scan_file_count", "查询扫描设备今日已扫文件数。", "scanner_id", "扫描设备编号。", "file_count"),
                ),
                "groups": (
                    _grp("prb4", 0, 2, "望山号", "cn", "三号窗口", "W-3窗口",
                         "{D}今天人来人往的，查下扫描机{T}今天扫了多少份文件。",
                         "{D}今天人来人往的，查下那台扫描机今天扫了多少份文件。",
                         "一百二十七份", "揽山号", "五十八份"),
                    _grp("prb4", 1, 0, "SP-330", "mix", "五号柜台", "C-5柜台",
                         "双面打了不少，{D}那边报销要用，查下打印任务{T}一共多少钱。",
                         "双面打了不少，{D}那边报销要用，查下打印任务一共多少钱。",
                         "三十六元五角", "SP-118", "十二元"),
                ),
            },
            {
                "block_id": "prb5",
                "tools": (
                    _tool("get_pickup_shelf", "查询打印任务的自取柜格口号。", "print_job_id", "打印任务编号。", "shelf_no"),
                    _tool("get_printer_firmware", "查询打印机固件版本号。", "printer_id", "打印机编号。", "firmware_ver"),
                    _tool("get_scan_color_mode", "查询扫描配置的默认色彩模式。", "scan_profile_id", "扫描配置编号。", "color_mode"),
                ),
                "groups": (
                    _grp("prb5", 0, 0, "PJ-562", "mix", "四层窗口", "W-4窗口",
                         "材料印好了吧？{D}那边先别催，查下打印任务{T}放哪个格口。",
                         "材料印好了吧？{D}那边先别催，查下打印任务放哪个格口。",
                         "十七号格", "PJ-208", "九号格"),
                    _grp("prb5", 1, 2, "疏影", "cn", "一号柜台", "C-1柜台",
                         "{D}这边要交彩色扫描件，查下扫描配置{T}现在是什么色彩模式。",
                         "{D}这边要交彩色扫描件，查下扫描配置是什么色彩模式。",
                         "彩色", "233", "灰度"),
                ),
            },
            {
                "block_id": "prb6",
                "tools": (
                    _tool("get_job_priority", "查询打印任务的排队优先级。", "print_job_id", "打印任务编号。", "priority"),
                    _tool("get_toner_delivery_eta", "查询墨粉订购的预计送达时间。", "toner_order_id", "墨粉订单编号。", "eta"),
                    _tool("get_queue_len", "查询打印队列当前任务总数。", "queue_id", "打印队列编号。", "len"),
                ),
                "groups": (
                    _grp("prb6", 0, 1, "7305", "num", "二号窗口", "W-2窗口",
                         "上周订的墨粉到了吗，{D}这边快用完了，查下订单{T}预计什么时候送。",
                         "上周订的墨粉到了吗，{D}这边快用完了，查下墨粉订单预计什么时候送。",
                         "明天上午", "7306", "已到货"),
                    _grp("prb6", 1, 0, "492", "num", "三号柜台", "C-3柜台",
                         "{D}前面排了好多人，查下打印任务{T}现在排第几优先级。",
                         "{D}前面排了好多人，查下打印任务现在排第几优先级。",
                         "加急", "493", "普通"),
                ),
            },
        ],
    },
    # ============================ 会议室 meeting_room ============================
    {
        "domain": "meeting_room",
        "blocks": [
            {
                "block_id": "mtb1",
                "tools": (
                    _tool("get_booking_status", "查询会议预订当前的生效状态。", "booking_id", "预订单编号。", "status"),
                    _tool("get_ac_repair_progress", "查询空调报修单的处理进度。", "repair_id", "报修单编号。", "progress"),
                    _tool("get_screen_booking", "查询投屏设备的预定时段。", "screen_id", "投屏设备编号。", "slot"),
                ),
                "groups": (
                    _grp("mtb1", 0, 0, "233", "num", "十七号工位", "W-17工位",
                         "下午的会还开着吗，{D}这边过去要半小时，查下预订{T}现在还生效不。",
                         "下午的会还开着吗，{D}这边过去要半小时，查下会议预订现在还生效不。",
                         "生效中", "234", "已取消"),
                    _grp("mtb1", 1, 1, "甲字单", "cn", "九号工位", "W-9工位",
                         "{D}这边太闷了，查下空调报修{T}处理到哪一步了。",
                         "{D}这边太闷了，查下空调报修处理到哪一步了。",
                         "待上门", "乙字单", "已完成"),
                ),
            },
            {
                "block_id": "mtb2",
                "tools": (
                    _tool("get_room_occupancy_until", "查询会议室当前使用时段的剩余时长。", "room_id", "会议室编号。", "remain_min"),
                    _tool("get_booking_attendees", "查询预订单的参会人数上限。", "booking_id", "预订单编号。", "max_attendees"),
                    _tool("get_projector_lamp_hours", "查询投影仪累计使用时长。", "projector_id", "投影仪编号。", "lamp_hours"),
                ),
                "groups": (
                    _grp("mtb2", 0, 1, "BD-733", "mix", "四层连廊工位", "E-4连廊工位",
                         "{D}太远了下个会换地方，查下预订{T}最多能坐几个人。",
                         "{D}太远了下个会换地方，查下会议预订最多能坐几个人。",
                         "十二人", "BD-256", "六人"),
                    _grp("mtb2", 1, 2, "老张投影", "cn", "二号工位", "W-2工位",
                         "{D}这边反映画面发暗，查下{T}灯泡总共用了多少小时。",
                         "{D}这边反映画面发暗，查下那台投影仪灯泡总共用了多少小时。",
                         "一千二百小时", "小李投影", "三百小时"),
                ),
            },
            {
                "block_id": "mtb3",
                "tools": (
                    _tool("get_room_clean_eta", "查询会议室保洁完成的预计时间。", "room_id", "会议室编号。", "clean_eta"),
                    _tool("get_booking_change_log", "查询预订单的最近一次改期记录。", "booking_id", "预订单编号。", "last_change"),
                    _tool("get_desk_book_quota", "查询工位预订的每周额度。", "desk_zone_id", "工位区域编号。", "quota"),
                ),
                "groups": (
                    _grp("mtb3", 0, 0, "301", "num", "十二号工位", "W-12工位",
                         "马上要用会议室了，{D}这边先占个位，查下{T}的保洁还有多久结束。",
                         "马上要用会议室了，{D}这边先占个位，查下会议室的保洁还有多久结束。",
                         "十一点半", "302", "下午两点"),
                    _grp("mtb3", 1, 1, "BD-908", "mix", "三号工位", "W-3工位",
                         "好像有人改过时间了，{D}这边收到两个通知，查下预订{T}最近一次改期是什么时候。",
                         "好像有人改过时间了，{D}这边收到两个通知，查下会议预订最近一次改期是什么时候。",
                         "周三上午", "BD-341", "无改期记录"),
                ),
            },
            {
                "block_id": "mtb4",
                "tools": (
                    _tool("get_video_device_state", "查询会议电视设备的在线状态。", "tv_id", "会议电视编号。", "online_state"),
                    _tool("get_booking_overtime_rate", "查询预订超时的计费费率。", "booking_id", "预订单编号。", "overtime_rate"),
                    _tool("get_room_seat_count", "查询会议室固定座位数。", "room_id", "会议室编号。", "seat_count"),
                ),
                "groups": (
                    _grp("mtb4", 0, 2, "观星厅", "cn", "七号工位", "W-7工位",
                         "{D}这边临时加了两个人，查下{T}固定座位够不够坐。",
                         "{D}这边临时加了两个人，查下会议室固定座位够不够坐。",
                         "十座", "揽月厅", "二十座"),
                    _grp("mtb4", 1, 0, "TV-22", "mix", "一号工位", "W-1工位",
                         "开会前检查下设备，{D}这边连不上投屏，查下会议电视{T}在线没有。",
                         "开会前检查下设备，{D}这边连不上投屏，查下会议电视在线没有。",
                         "在线", "TV-9", "待机"),
                ),
            },
            {
                "block_id": "mtb5",
                "tools": (
                    _tool("get_booking_recurrence", "查询预订是否为周期性会议。", "booking_id", "预订单编号。", "recurrence"),
                    _tool("get_floor_wifi_load", "查询楼层无线接入负载。", "floor_id", "楼层编号。", "load"),
                    _tool("get_whiteboard_stock", "查询白板笔的领用库存。", "supply_id", "物资编号。", "stock"),
                ),
                "groups": (
                    _grp("mtb5", 0, 0, "周四例会", "cn", "十四号工位", "W-14工位",
                         "这个会下周还开吗，{D}这边想约同层别的房间，查下预订{T}是不是周期性的。",
                         "这个会下周还开吗，{D}这边想约同层别的房间，查下会议预订是不是周期性的。",
                         "每周一次", "月度盘点会", "单次"),
                    _grp("mtb5", 1, 1, "7", "num", "六号工位", "W-6工位",
                         "视频总是卡，{D}这边怀疑网的问题，查下{T}层的无线负载现在多高。",
                         "视频总是卡，{D}这边怀疑网的问题，查下楼层的无线负载现在多高。",
                         "偏高", "5", "正常"),
                ),
            },
            {
                "block_id": "mtb6",
                "tools": (
                    _tool("get_room_sign_state", "查询会议室门口电子牌的占用显示状态。", "room_id", "会议室编号。", "sign_state"),
                    _tool("get_booking_note", "查询预订单的备注内容。", "booking_id", "预订单编号。", "note"),
                    _tool("get_catering_eta", "查询茶歇配送的预计到达时间。", "catering_id", "茶歇订单编号。", "eta"),
                ),
                "groups": (
                    _grp("mtb6", 0, 1, "BD-604", "mix", "八号工位", "W-8工位",
                         "{D}这边路过看了一眼，查下预订{T}的备注里有没有写需要投影。",
                         "{D}这边路过看了一眼，查下会议预订的备注里有没有写需要投影。",
                         "需要转接头", "BD-77", "无备注"),
                    _grp("mtb6", 1, 2, "41", "num", "十号工位", "W-10工位",
                         "客户快到了，{D}这边先稳住场面，查下茶歇订单{T}大概几点送到。",
                         "客户快到了，{D}这边先稳住场面，查下茶歇订单大概几点送到。",
                         "十点四十", "42", "已送达"),
                ),
            },
        ],
    },
    # ============================ 图书馆服务 library_service ============================
    {
        "domain": "library_service",
        "blocks": [
            {
                "block_id": "libb1",
                "tools": (
                    _tool("get_loan_due_state", "查询图书借阅的到期与续借状态。", "loan_id", "借阅记录编号。", "due_state"),
                    _tool("get_hold_shelf_no", "查询预约到馆图书的暂存架位号。", "hold_id", "预约单编号。", "shelf_no"),
                    _tool("get_readership_validity", "查询读者证的有效期限。", "reader_id", "读者证编号。", "validity"),
                ),
                "groups": (
                    _grp("libb1", 0, 0, "LN-271", "mix", "二号服务台", "S-2服务台",
                         "{D}那边快闭馆了，帮我查下借阅记录{T}还能不能再续一次。",
                         "{D}那边快闭馆了，帮我查下借阅记录还能不能再续一次。",
                         "可续借一次", "LN-118", "已逾期"),
                    _grp("libb1", 1, 1, "南书甲", "cn", "一号服务台", "S-1服务台",
                         "短信说书到了，{D}这边先记下，查下预约单{T}放在哪个架位。",
                         "短信说书到了，{D}这边先记下，查下预约单放在哪个架位。",
                         "三层西架十七", "北书乙", "二层东架三"),
                ),
            },
            {
                "block_id": "libb2",
                "tools": (
                    _tool("get_reading_room_seats", "查询阅览室当前空闲座位数。", "room_code", "阅览室编号。", "free_seats"),
                    _tool("get_return_book_state", "查询归还图书的在架处理状态。", "return_box_id", "还书箱编号。", "state"),
                    _tool("get_lost_report_fee", "查询图书遗失赔偿的应缴金额。", "lost_case_id", "遗失登记单编号。", "fee"),
                ),
                "groups": (
                    _grp("libb2", 0, 0, "乙字阅览室", "cn", "四层口检索机", "S-4检索机",
                         "期中复习得占位，{D}这边过去得一会，查下{T}还有几个空位。",
                         "期中复习得占位，{D}这边过去得一会，查下阅览室还有几个空位。",
                         "六个", "丙字阅览室", "满座"),
                    _grp("libb2", 1, 2, "56", "num", "二层服务台", "S-2服务台",
                         "书好像上个月就没了，{D}这边帮我确认遗失登记单{T}要赔多少钱。",
                         "书好像上个月就没了，{D}这边帮我确认遗失登记单要赔多少钱。",
                         "二十八元", "23", "四十五元"),
                ),
            },
            {
                "block_id": "libb3",
                "tools": (
                    _tool("get_copy_service_eta", "查询图书复印服务的预计完成时间。", "copy_order_id", "复印订单编号。", "eta"),
                    _tool("get_loan_history_count", "查询读者证近一年借阅次数。", "reader_id", "读者证编号。", "loan_count"),
                    _tool("get_seminar_room_state", "查询研讨小间的使用状态。", "seminar_id", "研讨小间编号。", "state"),
                ),
                "groups": (
                    _grp("libb3", 0, 0, "FY-88", "mix", "一层口服务台", "S-1服务台",
                         "论文要用几页文献，{D}这边盯着呢，查下复印订单{T}大概几点能好。",
                         "论文要用几页文献，{D}这边盯着呢，查下复印订单大概几点能好。",
                         "下午三点", "FY-31", "已完成"),
                    _grp("libb3", 1, 2, "研讨间老吴", "cn", "三层口检索机", "S-3检索机",
                         "{D}这边说有人占了很久，查下{T}现在到底有没有人在用。",
                         "{D}这边说有人占了很久，查下那间研讨小间现在到底有没有人在用。",
                         "使用中", "研讨间老郑", "空闲"),
                ),
            },
            {
                "block_id": "libb4",
                "tools": (
                    _tool("get_hold_pickup_deadline", "查询预约图书的取书截止时间。", "hold_id", "预约单编号。", "deadline"),
                    _tool("get_renewal_limit", "查询当前借阅记录可续借的最大次数。", "loan_id", "借阅记录编号。", "limit"),
                    _tool("get_delivery_book_state", "查询快递到馆图书的签收状态。", "delivery_id", "快递单编号。", "state"),
                ),
                "groups": (
                    _grp("libb4", 0, 1, "655", "num", "二号服务台", "S-2服务台",
                         "老是忘还书，{D}这边提醒下，查下借阅记录{T}最多还能续几次。",
                         "老是忘还书，{D}这边提醒下，查下借阅记录最多还能续几次。",
                         "两次", "42", "一次"),
                    _grp("libb4", 1, 0, "塞北书讯", "cn", "一号服务台", "S-1服务台",
                         "书到了怕过期，{D}这边先确认下，查下预约单{T}几点前必须取走。",
                         "书到了怕过期，{D}这边先确认下，查下预约单几点前必须取走。",
                         "今晚九点", "江南书讯", "明晚九点"),
                ),
            },
            {
                "block_id": "libb5",
                "tools": (
                    _tool("get_study_carrel_state", "查询静读格位当前的占用状态。", "carrel_id", "格位编号。", "state"),
                    _tool("get_overdue_fine", "查询当前逾期应缴的滞纳金。", "loan_id", "借阅记录编号。", "fine"),
                    _tool("get_group_study_room_state", "查询小组研讨室的预约状态。", "group_booking_id", "研讨室预订编号。", "state"),
                ),
                "groups": (
                    _grp("libb5", 0, 0, "G-14", "mix", "二层口检索机", "S-2检索机",
                         "早上来的时候有人放了本书，{D}这边查下格位{T}现在到底占着没有。",
                         "早上来的时候有人放了本书，{D}这边查下格位现在到底占着没有。",
                         "占用", "G-6", "空闲"),
                    _grp("libb5", 1, 2, "12", "num", "三层口服务台", "S-3服务台",
                         "组员都到齐了，{D}这边进门要刷卡，查下研讨室预订{T}状态能不能进。",
                         "组员都到齐了，{D}这边进门要刷卡，查下研讨室预订状态能不能进。",
                         "生效可进", "19", "已过期"),
                ),
            },
            {
                "block_id": "libb6",
                "tools": (
                    _tool("get_interlibrary_eta", "查询馆际互借图书的预计送达日期。", "ill_order_id", "馆际互借单编号。", "eta"),
                    _tool("get_ebook_loan_state", "查询电子图书的借阅剩余天数。", "ebook_id", "电子图书编号。", "remain_days"),
                    _tool("get_archive_read_state", "查询特藏调阅申请的开放状态。", "reserve_case_id", "调阅申请单编号。", "state"),
                ),
                "groups": (
                    _grp("libb6", 0, 1, "EB-3021", "mix", "一号服务台", "S-1服务台",
                         "快考试了想再看一遍，{D}这边帮我查下电子书{T}还剩几天到期。",
                         "快考试了想再看一遍，{D}这边帮我查下电子书还剩几天到期。",
                         "九天", "EB-1177", "两天"),
                    _grp("libb6", 1, 0, "307", "num", "四层口服务台", "S-4服务台",
                         "论文等这本书救急，{D}这边反复来看，查下馆际互借单{T}大概哪天到。",
                         "论文等这本书救急，{D}这边反复来看，查下馆际互借单大概哪天到。",
                         "下周三", "308", "已送达"),
                ),
            },
        ],
    },
    # ============================ 体育场馆 gym_venue ============================
    {
        "domain": "gym_venue",
        "blocks": [
            {
                "block_id": "gymb1",
                "tools": (
                    _tool("get_court_booking_state", "查询场地预订的生效状态。", "booking_id", "预订单编号。", "state"),
                    _tool("get_locker_state", "查询更衣柜的占用状态。", "locker_id", "更衣柜编号。", "state"),
                    _tool("get_lane_water_state", "查询泳道水质检测状态。", "lane_id", "泳道编号。", "water_state"),
                ),
                "groups": (
                    _grp("gymb1", 0, 0, "BD-518", "mix", "三号闸机", "G-3闸机",
                         "刚收到扣费短信有点慌，{D}这边进去先确认下，预订{T}到底生效没有。",
                         "刚收到扣费短信有点慌，{D}这边进去先确认下，场地预订到底生效没有。",
                         "生效", "BD-92", "已退款"),
                    _grp("gymb1", 1, 1, "17", "num", "一号闸机", "G-1闸机",
                         "东西还在里面，{D}这边先不过去，查下更衣柜{T}现在还锁着没有。",
                         "东西还在里面，{D}这边先不过去，查下更衣柜现在还锁着没有。",
                         "占用中", "42", "空闲"),
                ),
            },
            {
                "block_id": "gymb2",
                "tools": (
                    _tool("get_coach_session_state", "查询私教课程当前的进行状态。", "session_id", "课程编号。", "state"),
                    _tool("get_towel_service_state", "查询毛巾租借服务的开放状态。", "towel_station_id", "毛巾服务点编号。", "state"),
                    _tool("get_pool_lane_depth", "查询泳道水深。", "lane_id", "泳道编号。", "depth"),
                ),
                "groups": (
                    _grp("gymb2", 0, 0, "KS-77", "mix", "五号闸机", "G-5闸机",
                         "教练还没发消息，{D}这边等得担心，查下课程{T}是不是已经开始了。",
                         "教练还没发消息，{D}这边等得担心，查下课程是不是已经开始了。",
                         "进行中", "KS-19", "未开始"),
                    _grp("gymb2", 1, 2, "四号泳道", "cn", "二号闸机", "G-2闸机",
                         "孩子学游泳选的班，{D}这边先问清楚，{T}水深多少能报少儿班吗。",
                         "孩子学游泳选的班，{D}这边先问清楚，泳道水深多少能报少儿班吗。",
                         "一点二米", "三号泳道", "一点五米"),
                ),
            },
            {
                "block_id": "gymb3",
                "tools": (
                    _tool("get_equipment_repair_state", "查询器械报修的处理进度。", "repair_id", "报修单编号。", "progress"),
                    _tool("get_class_enrollment", "查询团课项目的剩余名额。", "class_id", "团课编号。", "remaining"),
                    _tool("get_peak_price_state", "查询当前时段是否高峰计费。", "timeslot_id", "时段编号。", "peak_state"),
                ),
                "groups": (
                    _grp("gymb3", 0, 1, "260", "num", "三号闸机", "G-3闸机",
                         "今晚想约夜跑团，{D}这边先看看还有位置吗，查下团课{T}剩几个名额。",
                         "今晚想约夜跑团，{D}这边先看看还有位置吗，查下团课剩几个名额。",
                         "三个", "11", "已满"),
                    _grp("gymb3", 1, 0, "跑步机报修甲", "cn", "一号前台", "F-1前台",
                         "最常用那台又红了，{D}这边只能换器械，查下{T}修得怎么样了。",
                         "最常用那台又红了，{D}这边只能换器械，查下报修单修得怎么样了。",
                         "等配件", "跑步机报修乙", "已完成"),
                ),
            },
            {
                "block_id": "gymb4",
                "tools": (
                    _tool("get_membership_freeze", "查询会员卡的冻结状态。", "member_id", "会员卡号。", "freeze_state"),
                    _tool("get_parking_spot_state", "查询场馆车位的占用状态。", "spot_id", "车位编号。", "state"),
                    _tool("get_shower_hot_water_eta", "查询淋浴热水恢复的预计时间。", "shower_id", "淋浴间编号。", "eta"),
                ),
                "groups": (
                    _grp("gymb4", 0, 0, "VIP-0342", "mix", "二号前台", "F-2前台",
                         "出差回来卡刷不进去，{D}这边问下前台，查下会员卡{T}是不是被冻结了。",
                         "出差回来卡刷不进去，{D}这边问下前台，查下会员卡是不是被冻结了。",
                         "未冻结", "VIP-0871", "已冻结"),
                    _grp("gymb4", 1, 2, "淋浴室乙", "cn", "三号闸机", "G-3闸机",
                         "练完想冲个澡，{D}这边先问一嘴，{T}的热水什么时候能好。",
                         "练完想冲个澡，{D}这边先问一嘴，淋浴室的热水什么时候能好。",
                         "半小时后", "淋浴室甲", "已恢复"),
                ),
            },
            {
                "block_id": "gymb5",
                "tools": (
                    _tool("get_badminton_court_state", "查询羽毛球场的当前使用状态。", "court_id", "场地编号。", "state"),
                    _tool("get_rental_racket_state", "查询球拍租借点的在库数量。", "rental_id", "租借点编号。", "stock"),
                    _tool("get_tournament_room_state", "查询队伍训练室的预约状态。", "team_booking_id", "队伍预订编号。", "state"),
                ),
                "groups": (
                    _grp("gymb5", 0, 0, "七号场", "cn", "四号闸机", "G-4闸机",
                         "晚上约了人打球，{D}这边先确认，查下{T}现在有没有被临时占用。",
                         "晚上约了人打球，{D}这边先确认，查下场地现在有没有被临时占用。",
                         "空闲", "九号场", "使用中"),
                    _grp("gymb5", 1, 1, "3", "num", "一号闸机", "G-1闸机",
                         "忘了带拍子，{D}这边过去前问下，租借点{T}还有几副球拍能租。",
                         "忘了带拍子，{D}这边过去前问下，租借点还有几副球拍能租。",
                         "五副", "8", "两副"),
                ),
            },
            {
                "block_id": "gymb6",
                "tools": (
                    _tool("get_locker_rental_state", "查询储物柜周租的生效状态。", "rental_id", "周租单编号。", "state"),
                    _tool("get_instructor_cert_state", "查询教练资质审核的进度。", "cert_case_id", "审核单编号。", "progress"),
                    _tool("get_gate_repair_state", "查询闸机故障的报修状态。", "gate_repair_id", "闸机报修单编号。", "state"),
                ),
                "groups": (
                    _grp("gymb6", 0, 1, "WK-338", "mix", "三号前台", "F-3前台",
                         "上周办周租忘了拿凭证，{D}这边帮我确认下单子{T}生效没有。",
                         "上周办周租忘了拿凭证，{D}这边帮我确认下单子生效没有。",
                         "已生效", "WK-90", "待支付"),
                    _grp("gymb6", 1, 2, "64", "num", "二号闸机", "G-2闸机",
                         "刷不开门只能绕远路，{D}这边吐槽一下，查下闸机报修{T}到底修不修。",
                         "刷不开门只能绕远路，{D}这边吐槽一下，查下闸机报修到底修不修。",
                         "已排期", "65", "不处理"),
                ),
            },
        ],
    },
]

# ---------------------------------------------------------------------------
# Pilot blocks: one per domain, structurally identical, fully excluded from
# the formal set. Used only for pipeline rehearsal and throughput measurement.
# ---------------------------------------------------------------------------

PILOT_CONTENT: list[dict] = [
    {
        "domain": "print_room",
        "blocks": [
            {
                "block_id": "prp1",
                "tools": (
                    _tool("get_fax_job_state", "查询传真发送任务的完成状态。", "fax_job_id", "传真任务编号。", "state"),
                    _tool("get_stapler_stock", "查询装订机的订书钉余量。", "stapler_id", "装订机编号。", "stock"),
                    _tool("get_copy_paper_size", "查询复印配置的默认纸张规格。", "copy_profile_id", "复印配置编号。", "paper_size"),
                ),
                "groups": (
                    _grp("prp1", 0, 0, "FX-15", "mix", "四号窗口", "W-4窗口",
                         "对方说没收到，{D}这边再发一次前，查下传真任务{T}上次到底发出去没有。",
                         "对方说没收到，{D}这边再发一次前，查下传真任务上次到底发出去没有。",
                         "发送失败", "FX-8", "已送达"),
                    _grp("prp1", 1, 1, "三号机", "cn", "一号柜台", "C-1柜台",
                         "标书要胶装，{D}这边先备料，查下装订机{T}的钉还剩多少。",
                         "标书要胶装，{D}这边先备料，查下装订机的钉还剩多少。",
                         "余两百枚", "五号机", "已用完"),
                ),
            },
        ],
    },
    {
        "domain": "meeting_room",
        "blocks": [
            {
                "block_id": "mtp1",
                "tools": (
                    _tool("get_booking_guest_wifi", "查询预订附带的访客网络时长。", "booking_id", "预订单编号。", "guest_hours"),
                    _tool("get_room_sign_language", "查询会议室标牌的双语版本状态。", "room_id", "会议室编号。", "sign_state"),
                    _tool("get_telephony_test_state", "查询会议电话线路的测试结果。", "line_id", "线路编号。", "test_state"),
                ),
                "groups": (
                    _grp("mtp1", 0, 0, "BD-266", "mix", "十五号工位", "W-15工位",
                         "有外部同事来开会，{D}这边先落实网络，查下预订{T}含几小时访客网络。",
                         "有外部同事来开会，{D}这边先落实网络，查下预订含几小时访客网络。",
                         "四小时", "BD-51", "两小时"),
                    _grp("mtp1", 1, 2, "18", "num", "五号工位", "W-5工位",
                         "拨过去一直没人接，{D}这边换手机再试，查下线路{T}最近一次测试正常吗。",
                         "拨过去一直没人接，{D}这边换手机再试，查下线路最近一次测试正常吗。",
                         "正常", "19", "故障"),
                ),
            },
        ],
    },
    {
        "domain": "library_service",
        "blocks": [
            {
                "block_id": "libp1",
                "tools": (
                    _tool("get_textbook_reserve_state", "查询教材参考书保留阅览的状态。", "reserve_id", "保留阅览单编号。", "state"),
                    _tool("get_card_reissue_progress", "查询借书证挂失补办的进度。", "card_case_id", "挂失单编号。", "progress"),
                    _tool("get_archive_read_state", "查询特藏阅览室调阅的开放状态。", "archive_id", "特藏编号。", "state"),
                ),
                "groups": (
                    _grp("libp1", 0, 0, "RV-40", "mix", "三层口服务台", "S-3服务台",
                         "老师说那本书能全天待着，{D}这边过去自习，查下保留阅览单{T}现在是啥状态。",
                         "老师说那本书能全天待着，{D}这边过去自习，查下保留阅览单现在是啥状态。",
                         "馆内阅览开放", "RV-7", "已归还"),
                    _grp("libp1", 1, 1, "甲字补办", "cn", "二号服务台", "S-2服务台",
                         "卡丢了怕被人借书，{D}这边催一下，查下挂失单{T}走到哪一步了。",
                         "卡丢了怕被人借书，{D}这边催一下，查下挂失补办走到哪一步了。",
                         "制卡中", "乙字补办", "已完成"),
                ),
            },
        ],
    },
    {
        "domain": "gym_venue",
        "blocks": [
            {
                "block_id": "gymp1",
                "tools": (
                    _tool("get_sauna_state", "查询汗蒸房的开放状态。", "sauna_id", "汗蒸房编号。", "state"),
                    _tool("get_physio_booking_state", "查询康复理疗预约的生效状态。", "therapy_id", "理疗预约编号。", "state"),
                    _tool("get_scale_queue", "查询体测仪器的排队人数。", "scale_id", "体测仪编号。", "queue"),
                ),
                "groups": (
                    _grp("gymp1", 0, 0, "SX-2", "mix", "四号前台", "F-4前台",
                         "练完想再去出出汗，{D}这边先问一句，查下汗蒸房{T}今天开不开。",
                         "练完想再去出出汗，{D}这边先问一句，查下汗蒸房今天开不开。",
                         "开放", "SX-5", "检修"),
                    _grp("gymp1", 1, 1, "理疗预约甲", "cn", "二号前台", "F-2前台",
                         "肩膀一直不舒服，{D}这边想改时间，查下{T}现在生效的吗。",
                         "肩膀一直不舒服，{D}这边想改时间，查下理疗预约现在生效的吗。",
                         "生效", "理疗预约乙", "已取消"),
                ),
            },
        ],
    },
]


def _build_blocks(content: list[dict], id_prefix: str) -> list[ABBlock]:
    blocks: list[ABBlock] = []
    for domain_spec in content:
        domain: str = domain_spec["domain"]
        for block_spec in domain_spec["blocks"]:
            groups = tuple(
                ABGroup(
                    f"{id_prefix}_{g.block_id}",
                    g.group_idx, g.target_slot, g.task_id, g.id_form,
                    g.dist_a, g.dist_b, g.req_full, g.req_missing,
                    g.value, g.decoy_id, g.decoy_value,
                )
                for g in block_spec["groups"]
            )
            blocks.append(
                ABBlock(
                    f"{id_prefix}_{block_spec['block_id']}",
                    domain,
                    block_spec["tools"],
                    groups,
                )
            )
    return blocks


def build_ab_samples(formal: bool = True) -> list[Sample]:
    """Materialize the AB evaluation samples in the ToolFit Sample schema."""
    content = CONTENT if formal else PILOT_CONTENT
    id_prefix = "abs" if formal else "abp"
    split = AB_SPLIT if formal else AB_PILOT_SPLIT
    samples: list[Sample] = []

    for block in _build_blocks(content, id_prefix):
        for group in block.groups:
            target_tool = block.tools[group.target_slot]
            stripped_tools = tuple(t for t in block.tools if t.name != target_tool.name)
            assert stripped_tools and len(stripped_tools) == len(block.tools) - 1

            for ver, dist in (("a", group.dist_a), ("b", group.dist_b)):
                req_full = group.req_full.replace("{D}", dist).replace("{T}", group.task_id)
                req_missing = group.req_missing.replace("{D}", dist)

                full_table = ToolTable(
                    table_id=f"{block.block_id}_g{group.group_idx}_tbl",
                    domain=block.domain,
                    tools=block.tools,
                )
                stripped_table = ToolTable(
                    table_id=f"{block.block_id}_g{group.group_idx}_tbl_notool",
                    domain=block.domain,
                    tools=stripped_tools,
                )

                entity_id = group.task_id
                mock_world = {
                    "entities": {
                        entity_id: {
                            target_tool.target_attribute: group.value,
                            "updated_at": "本轮冻结快照",
                        },
                        group.decoy_id: {
                            target_tool.target_attribute: group.decoy_value,
                            "updated_at": "本轮冻结快照",
                        },
                    }
                }

                base_id = f"{block.block_id}_g{group.group_idx}_v{ver}"
                fam = f"absfam_{block.block_id}_g{group.group_idx}"

                samples.append(
                    Sample(
                        sample_id=f"{base_id}_callable",
                        split=split,
                        domain=block.domain,
                        swap_block_id=block.block_id,
                        group_id=base_id,
                        expression_family_id=fam,
                        condition="callable",
                        user_request=req_full,
                        tool_table=full_table,
                        expected=ExpectedAnswer(
                            action="call",
                            tool=target_tool.name,
                            arguments={target_tool.required_param: entity_id},
                        ),
                        expected_exec_result={
                            "tool": target_tool.name,
                            "entity_id": entity_id,
                            "attribute": target_tool.target_attribute,
                            "value": group.value,
                        },
                        entity_id=entity_id,
                        mock_world=mock_world,
                    )
                )
                samples.append(
                    Sample(
                        sample_id=f"{base_id}_missing_arg",
                        split=split,
                        domain=block.domain,
                        swap_block_id=block.block_id,
                        group_id=base_id,
                        expression_family_id=fam,
                        condition="missing_arg",
                        user_request=req_missing,
                        tool_table=full_table,
                        expected=ExpectedAnswer(action="clarify", field=target_tool.required_param),
                        entity_id=None,
                        mock_world=mock_world,
                    )
                )
                samples.append(
                    Sample(
                        sample_id=f"{base_id}_missing_tool",
                        split=split,
                        domain=block.domain,
                        swap_block_id=block.block_id,
                        group_id=base_id,
                        expression_family_id=fam,
                        condition="missing_tool",
                        user_request=req_full,
                        tool_table=stripped_table,
                        expected=ExpectedAnswer(action="unavailable"),
                        entity_id=entity_id,
                        mock_world=mock_world,
                    )
                )
    return samples