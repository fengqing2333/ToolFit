"""Domain definitions, 6-tool pools, unique entities, and split-disjoint Chinese templates."""

from __future__ import annotations

from dataclasses import dataclass
import random
import re
from typing import Any

from toolfit.schema import ToolSpec

PILOT_ENTITIES: frozenset[str] = frozenset(
    {
        "青岚",
        "B-409",
        "霜降",
        "9042",
        "TK-718",
        "墨竹",
        "BUG-305",
        "松烟",
        "PKG-882",
        "星河",
        "ART-119",
        "云岫",
    }
)

TRAIN_DOMAINS: tuple[str, ...] = ("build_task", "defect_ticket", "artifact_pkg")
OOD_DOMAINS: tuple[str, ...] = ("library_loan", "venue_booking")
ALL_DOMAINS: tuple[str, ...] = TRAIN_DOMAINS + OOD_DOMAINS


@dataclass(frozen=True)
class ExprTemplate:
    """Split-isolated Chinese expression template producing minimal pairs."""

    family_id: str
    split_bucket: str  # "train" | "dev" | "test_id" | "test_ood"
    attribute: str
    template: str  # uses {ctx} and {subj}

    def render(self, ctx: str, subj: str) -> str:
        return self.template.format(ctx=ctx, subj=subj)


@dataclass(frozen=True)
class DomainSpec:
    """Domain definition with 6 distinct read-only tools and split-disjoint templates."""

    domain: str
    required_param: str
    param_description: str
    noun_phrases: tuple[str, ...]
    tools: tuple[ToolSpec, ...]
    templates_by_attr: dict[str, dict[str, tuple[ExprTemplate, ...]]]


# Disjoint distractor context clauses per split (keeping cross-split similarity low).
CONTEXT_CLAUSES: dict[str, tuple[str, ...]] = {
    "train": (
        "排队等了 18 分钟，",
        "连续重试了 3 次，",
        "第 2 轮触发的时候，",
        "积压超过 12 小时，",
        "刚才刷了 5 次页面，",
        "距离上次同步过了 40 分钟，",
    ),
    "dev": (
        "折腾了 25 分钟，",
        "重跑过 4 回，",
        "第 6 次调度之后，",
        "累计等待快 50 分钟了，",
    ),
    "test_id": (
        "刚切换第 7 个窗口，",
        "挂起将近 35 分钟，",
        "重复校验 6 遍后，",
        "间隔 90 秒拉取时，",
    ),
    "test_ood": (
        "核对过 2 份清单，",
        "提前 45 分钟到场，",
        "连续 8 天记录里，",
        "排在 12 号后面，",
    ),
}

DEMONSTRATIVES: tuple[str, ...] = ("这个", "那个", "刚才那个")


def _t(
    domain: str,
    attr: str,
    split_bucket: str,
    idx: int,
    template: str,
) -> ExprTemplate:
    return ExprTemplate(
        family_id=f"{domain}_{attr}_{split_bucket}_{idx:02d}",
        split_bucket=split_bucket,
        attribute=attr,
        template=template,
    )


def _build_domain_specs() -> dict[str, DomainSpec]:
    specs: dict[str, DomainSpec] = {}

    # 1. build_task
    bt_param = "task_id"
    bt_pdesc = "构建任务编号本体（不含类别前缀）。"
    bt_tools = (
        ToolSpec(
            name="get_build_status",
            description="获取指定构建任务当前所处的运行阶段与终态结果（如排队、成功或失败）。",
            required_param=bt_param,
            param_description=bt_pdesc,
            target_attribute="status",
        ),
        ToolSpec(
            name="get_build_duration",
            description="获取指定构建任务从启动到结束的总耗时统计。",
            required_param=bt_param,
            param_description=bt_pdesc,
            target_attribute="duration",
        ),
        ToolSpec(
            name="get_build_branch",
            description="读取指定构建任务所绑定的源码仓库分支名。",
            required_param=bt_param,
            param_description=bt_pdesc,
            target_attribute="branch",
        ),
        ToolSpec(
            name="get_build_exit_code",
            description="读取指定构建任务主进程终止时的返回码数字。",
            required_param=bt_param,
            param_description=bt_pdesc,
            target_attribute="exit_code",
        ),
        ToolSpec(
            name="get_build_owner",
            description="获取发起或认领该构建任务的研发人员姓名。",
            required_param=bt_param,
            param_description=bt_pdesc,
            target_attribute="owner",
        ),
        ToolSpec(
            name="get_build_trigger_source",
            description="获取触发该构建任务的事件来源（如定时调度、代码合并或手动点击）。",
            required_param=bt_param,
            param_description=bt_pdesc,
            target_attribute="trigger_source",
        ),
    )
    bt_templates: dict[str, dict[str, tuple[ExprTemplate, ...]]] = {
        "status": {
            "train": (
                _t("build_task", "status", "train", 1, "{ctx}{subj}现在跑完了没有？"),
                _t("build_task", "status", "train", 2, "{ctx}帮我看看{subj}到底成功了还是挂了。"),
                _t("build_task", "status", "train", 3, "{ctx}请问{subj}目前的执行进展处于哪一步？"),
                _t("build_task", "status", "train", 4, "{ctx}能否查下{subj}是否已经顺利收尾？"),
                _t("build_task", "status", "train", 5, "{ctx}急着发版，{subj}到底停在什么情况了？"),
                _t("build_task", "status", "train", 6, "{ctx}想确认{subj}有没有正常通过检查。"),
            ),
            "dev": (
                _t("build_task", "status", "dev", 1, "{ctx}麻烦核实一下{subj}当下是运行中还是已结束。"),
                _t("build_task", "status", "dev", 2, "{ctx}给我反馈下{subj}的最新作业状态呗。"),
            ),
            "test_id": (
                _t("build_task", "status", "test_id", 1, "{ctx}{subj}究竟卡住了还是已经走完流程？"),
                _t("build_task", "status", "test_id", 2, "{ctx}请帮忙判定{subj}眼下是否完成。"),
                _t("build_task", "status", "test_id", 3, "{ctx}我想知道{subj}此刻的流水线结果怎么样。"),
            ),
        },
        "duration": {
            "train": (
                _t("build_task", "duration", "train", 1, "{ctx}{subj}前后总共花掉了多少时间？"),
                _t("build_task", "duration", "train", 2, "{ctx}麻烦看一眼{subj}跑完耗了多久。"),
                _t("build_task", "duration", "train", 3, "{ctx}统计一下{subj}本次执行的完整历时。"),
                _t("build_task", "duration", "train", 4, "{ctx}想知道{subj}实际持续运行了几分钟。"),
                _t("build_task", "duration", "train", 5, "{ctx}帮我调出{subj}的耗时记录。"),
                _t("build_task", "duration", "train", 6, "{ctx}{subj}这一趟执行下来耗时有多长？"),
            ),
            "dev": (
                _t("build_task", "duration", "dev", 1, "{ctx}感觉特别慢，{subj}到底跑了多长时间？"),
                _t("build_task", "duration", "dev", 2, "{ctx}请查明{subj}消耗的总体时长。"),
            ),
            "test_id": (
                _t("build_task", "duration", "test_id", 1, "{ctx}能帮我算下{subj}从开始到停下用了多久吗？"),
                _t("build_task", "duration", "test_id", 2, "{ctx}{subj}整次编译跑了多少秒？"),
                _t("build_task", "duration", "test_id", 3, "{ctx}怀疑性能退化，查查{subj}的执行时长。"),
            ),
        },
        "branch": {
            "train": (
                _t("build_task", "branch", "train", 1, "{ctx}{subj}拉取的是仓库里哪条分支？"),
                _t("build_task", "branch", "train", 2, "{ctx}帮我确认{subj}对应哪一个 Git 分支。"),
                _t("build_task", "branch", "train", 3, "{ctx}我想核对{subj}究竟基于哪条代码线构建。"),
                _t("build_task", "branch", "train", 4, "{ctx}请查一下{subj}关联的分支名称。"),
                _t("build_task", "branch", "train", 5, "{ctx}别打错包了，{subj}用的是哪个分支的代码？"),
                _t("build_task", "branch", "train", 6, "{ctx}{subj}是从主干还是特性分支拉起的？"),
            ),
            "dev": (
                _t("build_task", "branch", "dev", 1, "{ctx}麻烦看下{subj}跑的是哪个开发分支。"),
                _t("build_task", "branch", "dev", 2, "{ctx}帮我核查{subj}所属的源码分支标识。"),
            ),
            "test_id": (
                _t("build_task", "branch", "test_id", 1, "{ctx}能不能查出{subj}当时检出的是哪条分支？"),
                _t("build_task", "branch", "test_id", 2, "{ctx}告诉我{subj}对应的代码分支名字。"),
                _t("build_task", "branch", "test_id", 3, "{ctx}需要追溯一下{subj}跑在哪个仓库分支上。"),
            ),
        },
        "exit_code": {
            "train": (
                _t("build_task", "exit_code", "train", 1, "{ctx}{subj}最后退出的状态码是几？"),
                _t("build_task", "exit_code", "train", 2, "{ctx}帮我查一下{subj}脚本抛出的退出码数值。"),
                _t("build_task", "exit_code", "train", 3, "{ctx}想定位异常原因，{subj}返回了什么退出码？"),
                _t("build_task", "exit_code", "train", 4, "{ctx}请调出{subj}终止时的进程返回码。"),
                _t("build_task", "exit_code", "train", 5, "{ctx}{subj}报错中断了，它的 exit code 是多少？"),
                _t("build_task", "exit_code", "train", 6, "{ctx}看看{subj}结束时给出的系统返回数字。"),
            ),
            "dev": (
                _t("build_task", "exit_code", "dev", 1, "{ctx}能查到{subj}进程退出时的错误码吗？"),
                _t("build_task", "exit_code", "dev", 2, "{ctx}请告知{subj}执行完毕后的返回值编码。"),
            ),
            "test_id": (
                _t("build_task", "exit_code", "test_id", 1, "{ctx}需要确认{subj}是不是非零码退出的，具体是多少？"),
                _t("build_task", "exit_code", "test_id", 2, "{ctx}查一查{subj}最终落下的退出信号编号。"),
                _t("build_task", "exit_code", "test_id", 3, "{ctx}{subj}收尾时进程给出的返回代码为多少？"),
            ),
        },
        "owner": {
            "train": (
                _t("build_task", "owner", "train", 1, "{ctx}{subj}是谁拉起来跑的？"),
                _t("build_task", "owner", "train", 2, "{ctx}帮我查下{subj}目前的责任人是谁。"),
                _t("build_task", "owner", "train", 3, "{ctx}出了问题得找人对接，{subj}归哪位同学管？"),
                _t("build_task", "owner", "train", 4, "{ctx}请问{subj}是由哪位开发者触发认领的？"),
                _t("build_task", "owner", "train", 5, "{ctx}给我看下{subj}对应的负责人名字。"),
                _t("build_task", "owner", "train", 6, "{ctx}想问一下{subj}挂在谁的名下？"),
            ),
            "dev": (
                _t("build_task", "owner", "dev", 1, "{ctx}需要找人确认配置，{subj}的负责人叫什么？"),
                _t("build_task", "owner", "dev", 2, "{ctx}请帮忙查明{subj}是谁名下的构建。"),
            ),
            "test_id": (
                _t("build_task", "owner", "test_id", 1, "{ctx}{subj}应该找哪位同事跟进？"),
                _t("build_task", "owner", "test_id", 2, "{ctx}核对一下{subj}记录的发起人姓名。"),
                _t("build_task", "owner", "test_id", 3, "{ctx}占用机器挺久了，{subj}到底是谁提交的？"),
            ),
        },
        "trigger_source": {
            "train": (
                _t("build_task", "trigger_source", "train", 1, "{ctx}{subj}是怎么被触发启动的？"),
                _t("build_task", "trigger_source", "train", 2, "{ctx}查一下{subj}属于定时任务还是手工点开的？"),
                _t("build_task", "trigger_source", "train", 3, "{ctx}请问{subj}的触发渠道是什么事件？"),
                _t("build_task", "trigger_source", "train", 4, "{ctx}半夜跑起来了，看看{subj}由什么动作唤起。"),
                _t("build_task", "trigger_source", "train", 5, "{ctx}需要审计记录，确认{subj}的触发方式。"),
                _t("build_task", "trigger_source", "train", 6, "{ctx}{subj}是因为合入代码自动触发的吗？"),
            ),
            "dev": (
                _t("build_task", "trigger_source", "dev", 1, "{ctx}能看到{subj}当初是由什么事件拉起的吗？"),
                _t("build_task", "trigger_source", "dev", 2, "{ctx}请核实{subj}的启动来源类型。"),
            ),
            "test_id": (
                _t("build_task", "trigger_source", "test_id", 1, "{ctx}麻烦追查{subj}究竟通过哪种方式触发的。"),
                _t("build_task", "trigger_source", "test_id", 2, "{ctx}{subj}是手动重试还是 webhook 推进来的？"),
                _t("build_task", "trigger_source", "test_id", 3, "{ctx}给我调出{subj}的触发源头信息。"),
            ),
        },
    }
    specs["build_task"] = DomainSpec(
        domain="build_task",
        required_param=bt_param,
        param_description=bt_pdesc,
        noun_phrases=("构建任务", "编译作业", "流水线任务"),
        tools=bt_tools,
        templates_by_attr=bt_templates,
    )

    # 2. defect_ticket
    dt_param = "ticket_id"
    dt_pdesc = "缺陷工单编号本体（不含类别前缀）。"
    dt_tools = (
        ToolSpec(
            name="get_ticket_severity",
            description="获取指定缺陷工单在系统中标定的故障严重等级（如 P0 至 P3）。",
            required_param=dt_param,
            param_description=dt_pdesc,
            target_attribute="severity",
        ),
        ToolSpec(
            name="get_ticket_fix_version",
            description="获取指定缺陷工单排期合入的修复发布版本号。",
            required_param=dt_param,
            param_description=dt_pdesc,
            target_attribute="fix_version",
        ),
        ToolSpec(
            name="get_ticket_assignee",
            description="获取指定缺陷工单当前指派负责解决的工程师姓名。",
            required_param=dt_param,
            param_description=dt_pdesc,
            target_attribute="assignee",
        ),
        ToolSpec(
            name="get_ticket_repro_env",
            description="读取指定缺陷工单内登记的故障复现系统平台与环境信息。",
            required_param=dt_param,
            param_description=dt_pdesc,
            target_attribute="repro_env",
        ),
        ToolSpec(
            name="get_ticket_module",
            description="获取指定缺陷工单归属的子系统或代码模块名称。",
            required_param=dt_param,
            param_description=dt_pdesc,
            target_attribute="module",
        ),
        ToolSpec(
            name="get_ticket_reporter",
            description="获取最初提交登记该缺陷工单的报告人姓名。",
            required_param=dt_param,
            param_description=dt_pdesc,
            target_attribute="reporter",
        ),
    )
    dt_templates: dict[str, dict[str, tuple[ExprTemplate, ...]]] = {
        "severity": {
            "train": (
                _t("defect_ticket", "severity", "train", 1, "{ctx}{subj}现在定成什么严重程度了？"),
                _t("defect_ticket", "severity", "train", 2, "{ctx}帮我确认{subj}到底算高优还是普通级别。"),
                _t("defect_ticket", "severity", "train", 3, "{ctx}请问{subj}在列表里标的是哪个优先级？"),
                _t("defect_ticket", "severity", "train", 4, "{ctx}要不要立刻升级处理，先查下{subj}的定级。"),
                _t("defect_ticket", "severity", "train", 5, "{ctx}能否看看{subj}被评为哪一档影响等级？"),
                _t("defect_ticket", "severity", "train", 6, "{ctx}{subj}的故障等级标注是几级？"),
            ),
            "dev": (
                _t("defect_ticket", "severity", "dev", 1, "{ctx}麻烦核对一下{subj}当前的严重级别标签。"),
                _t("defect_ticket", "severity", "dev", 2, "{ctx}我想知道{subj}有没有被划到阻断级。"),
            ),
            "test_id": (
                _t("defect_ticket", "severity", "test_id", 1, "{ctx}发版评审前要过一遍，{subj}到底什么级别？"),
                _t("defect_ticket", "severity", "test_id", 2, "{ctx}请调出{subj}登记的严重度评估。"),
                _t("defect_ticket", "severity", "test_id", 3, "{ctx}{subj}在缺陷库里的紧急档位是多少？"),
            ),
        },
        "fix_version": {
            "train": (
                _t("defect_ticket", "fix_version", "train", 1, "{ctx}{subj}打算放到哪个版本里修？"),
                _t("defect_ticket", "fix_version", "train", 2, "{ctx}帮我看下{subj}排期合入的目标版本号。"),
                _t("defect_ticket", "fix_version", "train", 3, "{ctx}客户一直在催，{subj}赶得上哪个发版？"),
                _t("defect_ticket", "fix_version", "train", 4, "{ctx}请查清{subj}预计在哪一版彻底解决。"),
                _t("defect_ticket", "fix_version", "train", 5, "{ctx}想知道{subj}绑定的修复里程碑版本是几号。"),
                _t("defect_ticket", "fix_version", "train", 6, "{ctx}{subj}的补丁准备随哪次发布上线？"),
            ),
            "dev": (
                _t("defect_ticket", "fix_version", "dev", 1, "{ctx}麻烦查查{subj}规划的修复版本编号。"),
                _t("defect_ticket", "fix_version", "dev", 2, "{ctx}能看到{subj}将会在哪个发行版落地吗？"),
            ),
            "test_id": (
                _t("defect_ticket", "fix_version", "test_id", 1, "{ctx}需要同步给测试组，{subj}计划修在哪个版本？"),
                _t("defect_ticket", "fix_version", "test_id", 2, "{ctx}{subj}对应的目标修复版号写的是什么？"),
                _t("defect_ticket", "fix_version", "test_id", 3, "{ctx}核实一下{subj}究竟落在哪一轮发布计划里。"),
            ),
        },
        "assignee": {
            "train": (
                _t("defect_ticket", "assignee", "train", 1, "{ctx}{subj}目前转给谁在跟进修复？"),
                _t("defect_ticket", "assignee", "train", 2, "{ctx}帮我看看{subj}现在挂在哪位研发名下。"),
                _t("defect_ticket", "assignee", "train", 3, "{ctx}请问{subj}的当前处理人是谁？"),
                _t("defect_ticket", "assignee", "train", 4, "{ctx}一直没动静，{subj}究竟指派给哪位同事了？"),
                _t("defect_ticket", "assignee", "train", 5, "{ctx}请调出{subj}负责改 Bug 的人名。"),
                _t("defect_ticket", "assignee", "train", 6, "{ctx}我要拉会对齐，{subj}由谁来接手处理？"),
            ),
            "dev": (
                _t("defect_ticket", "assignee", "dev", 1, "{ctx}麻烦确认{subj}眼下分配给哪位工程师了。"),
                _t("defect_ticket", "assignee", "dev", 2, "{ctx}告诉我{subj}当前经办人的姓名。"),
            ),
            "test_id": (
                _t("defect_ticket", "assignee", "test_id", 1, "{ctx}需要找人核实进度，{subj}现在归谁名下解决？"),
                _t("defect_ticket", "assignee", "test_id", 2, "{ctx}查一下{subj}的受理人字段写着谁。"),
                _t("defect_ticket", "assignee", "test_id", 3, "{ctx}{subj}转单之后目前落在谁手里？"),
            ),
        },
        "repro_env": {
            "train": (
                _t("defect_ticket", "repro_env", "train", 1, "{ctx}{subj}当初是在哪种系统环境下复现出来的？"),
                _t("defect_ticket", "repro_env", "train", 2, "{ctx}本地跑不通，查查{subj}登记的运行环境。"),
                _t("defect_ticket", "repro_env", "train", 3, "{ctx}请问{subj}需要用什么配置和平台才能触发？"),
                _t("defect_ticket", "repro_env", "train", 4, "{ctx}帮我调取{subj}记录的复现环境参数。"),
                _t("defect_ticket", "repro_env", "train", 5, "{ctx}{subj}只在特定系统上报错吗，上面写了啥环境？"),
                _t("defect_ticket", "repro_env", "train", 6, "{ctx}想照着搭一套现场，{subj}用的是什么硬件与系统？"),
            ),
            "dev": (
                _t("defect_ticket", "repro_env", "dev", 1, "{ctx}麻烦看下{subj}里面填的测试复现环境。"),
                _t("defect_ticket", "repro_env", "dev", 2, "{ctx}能查出{subj}是在哪套操作系统上冒出来的吗？"),
            ),
            "test_id": (
                _t("defect_ticket", "repro_env", "test_id", 1, "{ctx}为了精准复现问题，查一下{subj}的环境说明。"),
                _t("defect_ticket", "repro_env", "test_id", 2, "{ctx}{subj}发生故障时对应的是什么运行平台？"),
                _t("defect_ticket", "repro_env", "test_id", 3, "{ctx}核对一下{subj}单子上留下的复现环境描述。"),
            ),
        },
        "module": {
            "train": (
                _t("defect_ticket", "module", "train", 1, "{ctx}{subj}被划到哪一个功能模块下面了？"),
                _t("defect_ticket", "module", "train", 2, "{ctx}帮我确认{subj}涉及哪个核心组件。"),
                _t("defect_ticket", "module", "train", 3, "{ctx}分单的时候要看归属，{subj}属于哪个子系统？"),
                _t("defect_ticket", "module", "train", 4, "{ctx}请查一下{subj}标注的业务模块名称。"),
                _t("defect_ticket", "module", "train", 5, "{ctx}想知道{subj}影响的是哪一块代码域。"),
                _t("defect_ticket", "module", "train", 6, "{ctx}{subj}具体挂在哪个服务模块底下？"),
            ),
            "dev": (
                _t("defect_ticket", "module", "dev", 1, "{ctx}麻烦核实{subj}关联的技术模块叫什么。"),
                _t("defect_ticket", "module", "dev", 2, "{ctx}看看{subj}在单据里归类到哪个部件了。"),
            ),
            "test_id": (
                _t("defect_ticket", "module", "test_id", 1, "{ctx}做季度质量盘点，{subj}算在哪个模块头上？"),
                _t("defect_ticket", "module", "test_id", 2, "{ctx}调出{subj}填写的所属模块字段。"),
                _t("defect_ticket", "module", "test_id", 3, "{ctx}需要明确{subj}究竟落在哪部分服务里。"),
            ),
        },
        "reporter": {
            "train": (
                _t("defect_ticket", "reporter", "train", 1, "{ctx}{subj}最初是谁发现并提上来的？"),
                _t("defect_ticket", "reporter", "train", 2, "{ctx}日志看不懂，想找提单人问问，{subj}是谁建的？"),
                _t("defect_ticket", "reporter", "train", 3, "{ctx}帮我查一下{subj}的创建人名字。"),
                _t("defect_ticket", "reporter", "train", 4, "{ctx}请问{subj}是由哪位测试或用户上报的？"),
                _t("defect_ticket", "reporter", "train", 5, "{ctx}调取{subj}的原始提交者信息。"),
                _t("defect_ticket", "reporter", "train", 6, "{ctx}{subj}最开始挂在谁名下上报的？"),
            ),
            "dev": (
                _t("defect_ticket", "reporter", "dev", 1, "{ctx}需要补充复现步骤，{subj}的报告人是谁？"),
                _t("defect_ticket", "reporter", "dev", 2, "{ctx}帮我查明{subj}由哪位同事登记创建。"),
            ),
            "test_id": (
                _t("defect_ticket", "reporter", "test_id", 1, "{ctx}想回访确认现象，{subj}当初是谁提出来的？"),
                _t("defect_ticket", "reporter", "test_id", 2, "{ctx}核对一下{subj}单子上的提报人姓名。"),
                _t("defect_ticket", "reporter", "test_id", 3, "{ctx}能看到{subj}是哪位同学报的缺陷吗？"),
            ),
        },
    }
    specs["defect_ticket"] = DomainSpec(
        domain="defect_ticket",
        required_param=dt_param,
        param_description=dt_pdesc,
        noun_phrases=("缺陷工单", "问题单", "异常单据"),
        tools=dt_tools,
        templates_by_attr=dt_templates,
    )

    # 3. artifact_pkg
    ap_param = "artifact_id"
    ap_pdesc = "制品包编号本体（不含类别前缀）。"
    ap_tools = (
        ToolSpec(
            name="get_artifact_size",
            description="获取指定制品包归档文件占用存储空间的体积大小。",
            required_param=ap_param,
            param_description=ap_pdesc,
            target_attribute="size_mb",
        ),
        ToolSpec(
            name="get_artifact_checksum",
            description="计算或读取指定制品包的 SHA256 哈希校验字符串。",
            required_param=ap_param,
            param_description=ap_pdesc,
            target_attribute="checksum",
        ),
        ToolSpec(
            name="get_artifact_signature",
            description="检查指定制品包当前的数字签名认证状态。",
            required_param=ap_param,
            param_description=ap_pdesc,
            target_attribute="signed_status",
        ),
        ToolSpec(
            name="get_artifact_arch",
            description="获取指定制品包编译适配的 CPU 指令集架构类型。",
            required_param=ap_param,
            param_description=ap_pdesc,
            target_attribute="target_arch",
        ),
        ToolSpec(
            name="get_artifact_uploader",
            description="获取将指定制品包推送至制品库的上传人员姓名。",
            required_param=ap_param,
            param_description=ap_pdesc,
            target_attribute="uploader",
        ),
        ToolSpec(
            name="get_artifact_repo_path",
            description="获取指定制品包在远端仓库目录树中的存放路径。",
            required_param=ap_param,
            param_description=ap_pdesc,
            target_attribute="repo_path",
        ),
    )
    ap_templates: dict[str, dict[str, tuple[ExprTemplate, ...]]] = {
        "size_mb": {
            "train": (
                _t("artifact_pkg", "size_mb", "train", 1, "{ctx}{subj}打出来的压缩包占多大空间？"),
                _t("artifact_pkg", "size_mb", "train", 2, "{ctx}镜像快满了，先查一下{subj}有多少兆。"),
                _t("artifact_pkg", "size_mb", "train", 3, "{ctx}请问{subj}的文件体积具体是多少？"),
                _t("artifact_pkg", "size_mb", "train", 4, "{ctx}帮我看一眼{subj}有没有超重，占了多大容量？"),
                _t("artifact_pkg", "size_mb", "train", 5, "{ctx}需要评估带宽开销，调出{subj}的大小数值。"),
                _t("artifact_pkg", "size_mb", "train", 6, "{ctx}{subj}整体安装包一共有多沉？"),
            ),
            "dev": (
                _t("artifact_pkg", "size_mb", "dev", 1, "{ctx}麻烦确认一下{subj}的实际文件尺寸。"),
                _t("artifact_pkg", "size_mb", "dev", 2, "{ctx}拉取之前想了解{subj}究竟有多大体积。"),
            ),
            "test_id": (
                _t("artifact_pkg", "size_mb", "test_id", 1, "{ctx}限额只有 500 MB，{subj}到底占了多少？"),
                _t("artifact_pkg", "size_mb", "test_id", 2, "{ctx}请核对{subj}归档产物的空间大小。"),
                _t("artifact_pkg", "size_mb", "test_id", 3, "{ctx}帮我查看{subj}打包后的容量记录。"),
            ),
        },
        "checksum": {
            "train": (
                _t("artifact_pkg", "checksum", "train", 1, "{ctx}下载完怕文件损坏，{subj}的哈希值是多少？"),
                _t("artifact_pkg", "checksum", "train", 2, "{ctx}帮我查出{subj}对应的完整性摘要串。"),
                _t("artifact_pkg", "checksum", "train", 3, "{ctx}发版文档里要贴校验码，调一下{subj}的摘要。"),
                _t("artifact_pkg", "checksum", "train", 4, "{ctx}请问{subj}登记的指纹校验串是什么？"),
                _t("artifact_pkg", "checksum", "train", 5, "{ctx}需要比对本地算出来的哈希，查查{subj}。"),
                _t("artifact_pkg", "checksum", "train", 6, "{ctx}{subj}在库里存的校验编码写着什么？"),
            ),
            "dev": (
                _t("artifact_pkg", "checksum", "dev", 1, "{ctx}麻烦提供一下{subj}的 SHA256 摘要值。"),
                _t("artifact_pkg", "checksum", "dev", 2, "{ctx}为了验证包体未被篡改，查查{subj}的校验串。"),
            ),
            "test_id": (
                _t("artifact_pkg", "checksum", "test_id", 1, "{ctx}部署脚本需要传指纹，{subj}的摘要怎么写？"),
                _t("artifact_pkg", "checksum", "test_id", 2, "{ctx}请调取{subj}的完整性哈希记录。"),
                _t("artifact_pkg", "checksum", "test_id", 3, "{ctx}我要核验下载内容，告知{subj}的校验值。"),
            ),
        },
        "signed_status": {
            "train": (
                _t("artifact_pkg", "signed_status", "train", 1, "{ctx}{subj}过安全签名流程了没有？"),
                _t("artifact_pkg", "signed_status", "train", 2, "{ctx}帮我确认{subj}有没有打上正式签名。"),
                _t("artifact_pkg", "signed_status", "train", 3, "{ctx}上线门禁卡住了，查查{subj}的验签情况。"),
                _t("artifact_pkg", "signed_status", "train", 4, "{ctx}请问{subj}目前是已签还是草稿未签？"),
                _t("artifact_pkg", "signed_status", "train", 5, "{ctx}需要知道{subj}是否具备合规的数字签名。"),
                _t("artifact_pkg", "signed_status", "train", 6, "{ctx}检查下{subj}的发布签名完成得怎么样了。"),
            ),
            "dev": (
                _t("artifact_pkg", "signed_status", "dev", 1, "{ctx}麻烦核实{subj}是否已经完成签名认证。"),
                _t("artifact_pkg", "signed_status", "dev", 2, "{ctx}能看到{subj}的签名验证结果是什么吗？"),
            ),
            "test_id": (
                _t("artifact_pkg", "signed_status", "test_id", 1, "{ctx}生产环境禁止未签包，{subj}签好了吗？"),
                _t("artifact_pkg", "signed_status", "test_id", 2, "{ctx}查一下{subj}当前的签名状态标志。"),
                _t("artifact_pkg", "signed_status", "test_id", 3, "{ctx}帮我确认{subj}到底有没有附上数字签章。"),
            ),
        },
        "target_arch": {
            "train": (
                _t("artifact_pkg", "target_arch", "train", 1, "{ctx}{subj}能跑在 ARM 还是 x86 机器上？"),
                _t("artifact_pkg", "target_arch", "train", 2, "{ctx}帮我查清{subj}编译时指定的处理器架构。"),
                _t("artifact_pkg", "target_arch", "train", 3, "{ctx}请问{subj}面向的是哪种 CPU 平台？"),
                _t("artifact_pkg", "target_arch", "train", 4, "{ctx}跑起来报格式错，看看{subj}适配什么芯片架构。"),
                _t("artifact_pkg", "target_arch", "train", 5, "{ctx}请调出{subj}标注的目标指令集类型。"),
                _t("artifact_pkg", "target_arch", "train", 6, "{ctx}想确认{subj}是不是针对异构节点打的包。"),
            ),
            "dev": (
                _t("artifact_pkg", "target_arch", "dev", 1, "{ctx}麻烦核对{subj}构建面向的目标硬件架构。"),
                _t("artifact_pkg", "target_arch", "dev", 2, "{ctx}告诉我{subj}支持哪种体系结构。"),
            ),
            "test_id": (
                _t("artifact_pkg", "target_arch", "test_id", 1, "{ctx}别在集群上装错了，{subj}到底针对什么平台？"),
                _t("artifact_pkg", "target_arch", "test_id", 2, "{ctx}查一查{subj}对应的目标架构字段。"),
                _t("artifact_pkg", "target_arch", "test_id", 3, "{ctx}需要核实{subj}匹配的是哪类处理器。"),
            ),
        },
        "uploader": {
            "train": (
                _t("artifact_pkg", "uploader", "train", 1, "{ctx}{subj}是谁传到仓库上去的？"),
                _t("artifact_pkg", "uploader", "train", 2, "{ctx}帮我查一下{subj}的发布上传者姓名。"),
                _t("artifact_pkg", "uploader", "train", 3, "{ctx}版本对不上号，得找推包的人，{subj}谁发的？"),
                _t("artifact_pkg", "uploader", "train", 4, "{ctx}请问{subj}是由哪位同事推送进库的？"),
                _t("artifact_pkg", "uploader", "train", 5, "{ctx}调取{subj}登记的入库操作人名字。"),
                _t("artifact_pkg", "uploader", "train", 6, "{ctx}想知道{subj}背后是谁在维护上传。"),
            ),
            "dev": (
                _t("artifact_pkg", "uploader", "dev", 1, "{ctx}麻烦看下{subj}当初由谁上传发布。"),
                _t("artifact_pkg", "uploader", "dev", 2, "{ctx}需要审计推包记录，{subj}的操作者叫什么？"),
            ),
            "test_id": (
                _t("artifact_pkg", "uploader", "test_id", 1, "{ctx}发现临时测试包混进来了，{subj}谁传的？"),
                _t("artifact_pkg", "uploader", "test_id", 2, "{ctx}查明{subj}提交到制品库的人名。"),
                _t("artifact_pkg", "uploader", "test_id", 3, "{ctx}能看到{subj}是哪位工程师推送的吗？"),
            ),
        },
        "repo_path": {
            "train": (
                _t("artifact_pkg", "repo_path", "train", 1, "{ctx}{subj}放在仓库哪个子目录里面了？"),
                _t("artifact_pkg", "repo_path", "train", 2, "{ctx}找不到下载链接，帮我查下{subj}的存储路径。"),
                _t("artifact_pkg", "repo_path", "train", 3, "{ctx}请问{subj}在远端文件系统里的完整路径是什么？"),
                _t("artifact_pkg", "repo_path", "train", 4, "{ctx}请调出{subj}归档所在的目录位置。"),
                _t("artifact_pkg", "repo_path", "train", 5, "{ctx}脚本要拼 URL，告诉我{subj}在库里的路径串。"),
                _t("artifact_pkg", "repo_path", "train", 6, "{ctx}{subj}具体落在了哪一层发布目录下？"),
            ),
            "dev": (
                _t("artifact_pkg", "repo_path", "dev", 1, "{ctx}麻烦检索{subj}在仓库树中的存放地址。"),
                _t("artifact_pkg", "repo_path", "dev", 2, "{ctx}需要拉取文件，核对一下{subj}的库内路径。"),
            ),
            "test_id": (
                _t("artifact_pkg", "repo_path", "test_id", 1, "{ctx}目录重构之后找不着了，{subj}现在存哪儿？"),
                _t("artifact_pkg", "repo_path", "test_id", 2, "{ctx}查出{subj}对应的制品库相对路径。"),
                _t("artifact_pkg", "repo_path", "test_id", 3, "{ctx}把{subj}的文件定位路径调出来看看。"),
            ),
        },
    }
    specs["artifact_pkg"] = DomainSpec(
        domain="artifact_pkg",
        required_param=ap_param,
        param_description=ap_pdesc,
        noun_phrases=("制品包", "构建产物", "安装包"),
        tools=ap_tools,
        templates_by_attr=ap_templates,
    )

    # 4. library_loan (Held-out OOD domain 1)
    ll_param = "book_code"
    ll_pdesc = "馆藏图书条码号本体（不含类别前缀）。"
    ll_tools = (
        ToolSpec(
            name="get_book_due_date",
            description="查询指定馆藏图书当前借阅周期的应归还日期。",
            required_param=ll_param,
            param_description=ll_pdesc,
            target_attribute="due_date",
        ),
        ToolSpec(
            name="get_book_shelf_loc",
            description="查询指定馆藏图书在阅览区对应的楼层与排架索书位置。",
            required_param=ll_param,
            param_description=ll_pdesc,
            target_attribute="shelf_loc",
        ),
        ToolSpec(
            name="get_book_borrower",
            description="查询指定馆藏图书当前登记在册的借阅读者姓名。",
            required_param=ll_param,
            param_description=ll_pdesc,
            target_attribute="borrower",
        ),
        ToolSpec(
            name="get_book_renew_left",
            description="查询指定馆藏图书本次借期内剩余可办理续借的次数。",
            required_param=ll_param,
            param_description=ll_pdesc,
            target_attribute="renew_left",
        ),
        ToolSpec(
            name="get_book_condition",
            description="查询指定馆藏图书最近一次入库盘点记录的品相完好等级。",
            required_param=ll_param,
            param_description=ll_pdesc,
            target_attribute="condition_grade",
        ),
        ToolSpec(
            name="get_book_hold_queue",
            description="查询指定馆藏图书目前预约排队等候借阅的人数。",
            required_param=ll_param,
            param_description=ll_pdesc,
            target_attribute="hold_queue",
        ),
    )
    ll_templates: dict[str, dict[str, tuple[ExprTemplate, ...]]] = {
        "due_date": {
            "test_ood": (
                _t("library_loan", "due_date", "test_ood", 1, "{ctx}{subj}最晚哪天必须还回图书馆？"),
                _t("library_loan", "due_date", "test_ood", 2, "{ctx}怕超期产生滞纳金，查查{subj}的到期日。"),
                _t("library_loan", "due_date", "test_ood", 3, "{ctx}请问{subj}这轮借阅的截止归还日期是哪号？"),
            )
        },
        "shelf_loc": {
            "test_ood": (
                _t("library_loan", "shelf_loc", "test_ood", 1, "{ctx}{subj}平常收在几楼哪一排书架上？"),
                _t("library_loan", "shelf_loc", "test_ood", 2, "{ctx}我在大厅转半天没找着，{subj}的具体架位在哪？"),
                _t("library_loan", "shelf_loc", "test_ood", 3, "{ctx}帮我定位一下{subj}归属的馆藏区域和架号。"),
            )
        },
        "borrower": {
            "test_ood": (
                _t("library_loan", "borrower", "test_ood", 1, "{ctx}{subj}现在被哪位读者借走了？"),
                _t("library_loan", "borrower", "test_ood", 2, "{ctx}需要联系本人协调传阅，查下{subj}在谁手里。"),
                _t("library_loan", "borrower", "test_ood", 3, "{ctx}请问系统里登记着{subj}的当前借书人是谁？"),
            )
        },
        "renew_left": {
            "test_ood": (
                _t("library_loan", "renew_left", "test_ood", 1, "{ctx}{subj}还能在系统里再延长几次借期？"),
                _t("library_loan", "renew_left", "test_ood", 2, "{ctx}还没看完呢，帮我看看{subj}剩几次续借额度。"),
                _t("library_loan", "renew_left", "test_ood", 3, "{ctx}查一查{subj}是否还有可用的续借次数。"),
            )
        },
        "condition_grade": {
            "test_ood": (
                _t("library_loan", "condition_grade", "test_ood", 1, "{ctx}{subj}上回盘点记录的书页品相怎么样？"),
                _t("library_loan", "condition_grade", "test_ood", 2, "{ctx}珍本外借前要核对，{subj}登记的完好度是几等？"),
                _t("library_loan", "condition_grade", "test_ood", 3, "{ctx}帮我看看{subj}在馆藏档案里的保存状态评级。"),
            )
        },
        "hold_queue": {
            "test_ood": (
                _t("library_loan", "hold_queue", "test_ood", 1, "{ctx}现在有多少人正预约等着借{subj}？"),
                _t("library_loan", "hold_queue", "test_ood", 2, "{ctx}想排号借阅，查一下{subj}前面还有几位候补。"),
                _t("library_loan", "hold_queue", "test_ood", 3, "{ctx}请问{subj}目前的预约队列长度是多少？"),
            )
        },
    }
    specs["library_loan"] = DomainSpec(
        domain="library_loan",
        required_param=ll_param,
        param_description=ll_pdesc,
        noun_phrases=("馆藏图书", "借阅图书", "馆藏资料"),
        tools=ll_tools,
        templates_by_attr=ll_templates,
    )

    # 5. venue_booking (Held-out OOD domain 2)
    vb_param = "room_code"
    vb_pdesc = "场地或会议室编号本体（不含类别前缀）。"
    vb_tools = (
        ToolSpec(
            name="get_room_capacity",
            description="查询指定场地或会议室的标准核定可容纳人数上限。",
            required_param=vb_param,
            param_description=vb_pdesc,
            target_attribute="capacity",
        ),
        ToolSpec(
            name="get_room_equipment",
            description="查询指定场地内部配置的多媒体投影与音视频设备清单。",
            required_param=vb_param,
            param_description=vb_pdesc,
            target_attribute="equipment",
        ),
        ToolSpec(
            name="get_room_occupant",
            description="查询指定场地当前时段预约占用方的部门或联系人名称。",
            required_param=vb_param,
            param_description=vb_pdesc,
            target_attribute="occupant",
        ),
        ToolSpec(
            name="get_room_floor",
            description="查询指定场地在园区大楼内所处的楼栋及楼层侧翼位置。",
            required_param=vb_param,
            param_description=vb_pdesc,
            target_attribute="floor_wing",
        ),
        ToolSpec(
            name="get_room_access_mode",
            description="查询进入指定场地所需的门禁校验方式（如刷卡、密码或免认证）。",
            required_param=vb_param,
            param_description=vb_pdesc,
            target_attribute="access_mode",
        ),
        ToolSpec(
            name="get_room_cleanup_slot",
            description="查询指定场地每日安排的保洁消杀维护时段。",
            required_param=vb_param,
            param_description=vb_pdesc,
            target_attribute="cleanup_slot",
        ),
    )
    vb_templates: dict[str, dict[str, tuple[ExprTemplate, ...]]] = {
        "capacity": {
            "test_ood": (
                _t("venue_booking", "capacity", "test_ood", 1, "{ctx}{subj}最多能坐得下多少位参会人员？"),
                _t("venue_booking", "capacity", "test_ood", 2, "{ctx}大组要开评审会，查查{subj}的容纳人数上限。"),
                _t("venue_booking", "capacity", "test_ood", 3, "{ctx}请问{subj}核定的席位容量是几人？"),
            )
        },
        "equipment": {
            "test_ood": (
                _t("venue_booking", "equipment", "test_ood", 1, "{ctx}{subj}屋里配了哪些投屏或音响设施？"),
                _t("venue_booking", "equipment", "test_ood", 2, "{ctx}要连远程视频会，查一下{subj}里面的硬件清单。"),
                _t("venue_booking", "equipment", "test_ood", 3, "{ctx}帮我确认{subj}是否带有白板和电视机等设备。"),
            )
        },
        "occupant": {
            "test_ood": (
                _t("venue_booking", "occupant", "test_ood", 1, "{ctx}{subj}这一时段被哪个团队或者谁订走了？"),
                _t("venue_booking", "occupant", "test_ood", 2, "{ctx}屋里门关着呢，查查{subj}眼下的预约占有人。"),
                _t("venue_booking", "occupant", "test_ood", 3, "{ctx}想商量换个时间，看看{subj}现在写着谁预订的。"),
            )
        },
        "floor_wing": {
            "test_ood": (
                _t("venue_booking", "floor_wing", "test_ood", 1, "{ctx}{subj}在大楼第几层哪个区？"),
                _t("venue_booking", "floor_wing", "test_ood", 2, "{ctx}访客马上到楼下了，告诉我{subj}的楼层方位。"),
                _t("venue_booking", "floor_wing", "test_ood", 3, "{ctx}帮我检索{subj}所处的楼栋和区域位置。"),
            )
        },
        "access_mode": {
            "test_ood": (
                _t("venue_booking", "access_mode", "test_ood", 1, "{ctx}进{subj}的门需要刷工牌还是输密码？"),
                _t("venue_booking", "access_mode", "test_ood", 2, "{ctx}门口锁着进不去，查一下{subj}的开锁权限要求。"),
                _t("venue_booking", "access_mode", "test_ood", 3, "{ctx}请问{subj}采用什么类型的门禁进入机制？"),
            )
        },
        "cleanup_slot": {
            "test_ood": (
                _t("venue_booking", "cleanup_slot", "test_ood", 1, "{ctx}保洁阿姨每天几点去打扫{subj}？"),
                _t("venue_booking", "cleanup_slot", "test_ood", 2, "{ctx}避开维护时间定会，查查{subj}的清洁档期。"),
                _t("venue_booking", "cleanup_slot", "test_ood", 3, "{ctx}请调出{subj}每日安排的清扫维护时间段。"),
            )
        },
    }
    specs["venue_booking"] = DomainSpec(
        domain="venue_booking",
        required_param=vb_param,
        param_description=vb_pdesc,
        noun_phrases=("预约场地", "会议室", "活动厅"),
        tools=vb_tools,
        templates_by_attr=vb_templates,
    )

    return specs


DOMAIN_SPECS: dict[str, DomainSpec] = _build_domain_specs()


def _collect_all_static_text(specs: dict[str, DomainSpec]) -> str:
    parts: list[str] = []
    for clist in CONTEXT_CLAUSES.values():
        parts.extend(clist)
    parts.extend(DEMONSTRATIVES)
    for spec in specs.values():
        parts.extend(spec.noun_phrases)
        for tool in spec.tools:
            parts.append(tool.description)
            parts.append(tool.param_description)
        for by_split in spec.templates_by_attr.values():
            for tlist in by_split.values():
                for tmpl in tlist:
                    parts.append(tmpl.template)
    return "\n".join(parts)


def generate_entity_pools(seed: int = 20261214) -> dict[str, list[str]]:
    """Generate globally unique, pilot-disjoint entity IDs balanced across 3 styles."""
    rng = random.Random(seed)
    static_blob = _collect_all_static_text(DOMAIN_SPECS)

    # Style A: 2-char Chinese codenames not appearing in pilot or any template text.
    first_chars = list("清云沧松竹柏寒烟月风雪霜岚泉溪涧谷峰岭林森川湖海江洲原野朝暮晓晨星辰朗明辉")
    second_chars = list("舟帆亭阁轩斋廊桥洲渚汀浦泽渊潭池镜灯影墨画琴棋书诗韵律羽翼翎鸣跃飞渡归安")
    zh_candidates: list[str] = []
    for c1 in first_chars:
        for c2 in second_chars:
            if c1 == c2:
                continue
            word = c1 + c2
            if word in PILOT_ENTITIES or word in static_blob:
                continue
            zh_candidates.append(word)
    rng.shuffle(zh_candidates)

    # Style B: Alphanumeric codes across domain-friendly prefixes.
    prefixes = ("BT", "TS", "DK", "BG", "AR", "PK", "BK", "LB", "RM", "VN")
    alnum_candidates: list[str] = []
    for p in prefixes:
        for num in range(101, 999):
            code = f"{p}-{num}"
            if code not in PILOT_ENTITIES:
                alnum_candidates.append(code)
    rng.shuffle(alnum_candidates)

    # Style C: 4-digit numeric IDs.
    num_candidates = [str(n) for n in range(1001, 9999) if str(n) not in PILOT_ENTITIES]
    rng.shuffle(num_candidates)

    return {
        "zh": zh_candidates,
        "alnum": alnum_candidates,
        "num": num_candidates,
    }


def make_mock_entity_record(
    domain: str,
    entity_id: str,
    slot_seed: int,
) -> dict[str, str]:
    """Build collision-free mock attributes for one entity (globally unique per attribute)."""
    tag = f"{slot_seed:04d}"
    if domain == "build_task":
        statuses = ("已完成", "运行中", "已失败", "已取消")
        triggers = ("定时调度", "代码合入", "手动触发", "Webhook")
        owners = ("陈默", "林知夏", "周晏", "沈砚", "许晴", "陆川", "唐奕", "宋徽")
        return {
            "status": f"{statuses[slot_seed % len(statuses)]}（状态#{tag}）",
            "duration": f"{(slot_seed % 37) + 2}分{(slot_seed % 50) + 10}秒（耗时#{tag}）",
            "branch": f"feat/mod-{tag}",
            "exit_code": f"{(slot_seed % 5)}（返回码#{tag}）",
            "owner": f"{owners[slot_seed % len(owners)]}（工号{tag}）",
            "trigger_source": f"{triggers[slot_seed % len(triggers)]}（触发#{tag}）",
        }
    if domain == "defect_ticket":
        sevs = ("P0-致命", "P1-高", "P2-中", "P3-低")
        envs = ("Ubuntu 24.04", "Windows 11", "macOS 15", "Debian 12")
        mods = ("auth-core", "sync-worker", "render-ui", "storage-io", "api-edge")
        people = ("江澈", "温宁", "顾辰", "叶澜", "何安", "苏衡", "秦朗", "程远")
        return {
            "severity": f"{sevs[slot_seed % len(sevs)]}（定级#{tag}）",
            "fix_version": f"v{2 + (slot_seed % 3)}.{slot_seed % 9}.{slot_seed % 10}-{tag}",
            "assignee": f"{people[slot_seed % len(people)]}（处理#{tag}）",
            "repro_env": f"{envs[slot_seed % len(envs)]}（环境#{tag}）",
            "module": f"{mods[slot_seed % len(mods)]}-{tag}",
            "reporter": f"{people[(slot_seed + 3) % len(people)]}（提报#{tag}）",
        }
    if domain == "artifact_pkg":
        archs = ("x86_64-linux", "aarch64-linux", "x86_64-win", "arm64-macos")
        sigs = ("已正式签名", "未签名草稿", "待复核签名")
        people = ("韩梅", "梁晨", "谢舟", "方远", "白露", "夏至", "谷雨", "立冬")
        return {
            "size_mb": f"{40 + (slot_seed % 420)}.{slot_seed % 10} MB（体积#{tag}）",
            "checksum": f"sha256:a{tag}f{(slot_seed * 7) % 9000 + 1000}",
            "signed_status": f"{sigs[slot_seed % len(sigs)]}（签章#{tag}）",
            "target_arch": f"{archs[slot_seed % len(archs)]}（架构#{tag}）",
            "uploader": f"{people[slot_seed % len(people)]}（上传#{tag}）",
            "repo_path": f"releases/pkg-{tag}/bundle.tar.gz",
        }
    if domain == "library_loan":
        shelves = ("三楼东区A架", "四楼西区C架", "二楼南区B架", "五楼古籍D架")
        grades = ("九成新", "八成新", "全新未折", "微旧批注")
        people = ("赵明", "钱悦", "孙毅", "李然", "周敏", "吴凡", "郑洁", "王凯")
        return {
            "due_date": f"2027-01-{10 + (slot_seed % 18):02d}（归还#{tag}）",
            "shelf_loc": f"{shelves[slot_seed % len(shelves)]}-{tag}",
            "borrower": f"{people[slot_seed % len(people)]}（卡号{tag}）",
            "renew_left": f"剩余{slot_seed % 3}次（续借#{tag}）",
            "condition_grade": f"{grades[slot_seed % len(grades)]}（品相#{tag}）",
            "hold_queue": f"{(slot_seed % 6)}人排队（候补#{tag}）",
        }
    if domain == "venue_booking":
        equips = ("4K投影+无线麦", "双屏电视+白板", "视频会议终端", "基础投影仪")
        access = ("刷工牌门禁", "动态密码锁", "前台登记开放")
        wings = ("A座3楼东翼", "B座5楼西翼", "C座2楼中庭", "A座8楼北翼")
        teams = ("架构组", "测试中心", "数据团队", "产品部", "安全组", "基础平台")
        return {
            "capacity": f"{8 + (slot_seed % 40)}人（席位#{tag}）",
            "equipment": f"{equips[slot_seed % len(equips)]}（设备#{tag}）",
            "occupant": f"{teams[slot_seed % len(teams)]}（预订#{tag}）",
            "floor_wing": f"{wings[slot_seed % len(wings)]}-{tag}",
            "access_mode": f"{access[slot_seed % len(access)]}（门禁#{tag}）",
            "cleanup_slot": f"{12 + (slot_seed % 6)}:30-{13 + (slot_seed % 6)}:00（保洁#{tag}）",
        }
    raise ValueError(f"Unknown domain: {domain!r}")


def normalize_skeleton(user_request: str, entity_id: str | None) -> str:
    """Strip entity ID, digits, demonstratives, and punctuation to detect template skeletons."""
    text = user_request
    if entity_id:
        text = text.replace(entity_id, "<ENT>")
    for demo in DEMONSTRATIVES:
        text = text.replace(demo, "<DEMO>")
    text = re.sub(r"\d+", "<NUM>", text)
    text = re.sub(r"[\s，。？！、（）()：:“”\"'.,?!\-_/]", "", text)
    return text
