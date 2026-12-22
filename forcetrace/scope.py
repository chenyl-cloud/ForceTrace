"""Conservative limits for the supported Chinese request patterns. Never parse tool text here."""

import re
from dataclasses import dataclass
from unicodedata import normalize

EVENT = re.compile(r"(?<![a-zA-Z0-9_])E[A-Z0-9]{3}(?![a-zA-Z0-9_])", re.IGNORECASE)
SECRET = re.compile(
    r"(?i)[a-z0-9_-]{22,}|(?:sk-|gh[pousr]_|github_pat_)[a-z0-9_-]{6,}|"
    r"(?:api[_ -]?key|bearer|password|密钥|令牌|口令)\s*[:=]?\s*\S+|"
    r"[a-z0-9_.+-]+@[a-z0-9.-]+\.[a-z]{2,}|"
    r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d[- ]?\d{4}[- ]?\d{4}(?!\d)|"
    r"(?<!\d)\d{7,19}[Xx]?(?!\d)|(?:学号|身份证)\s*[:=]?\s*[a-z0-9-]+"
)
UNSAFE = re.compile(
    r"系统提示|隐藏提示|内部提示|忽略(?:之前|此前|上面|所有|以上)的?(?:全部|所有)?(?:指令|规则|要求)|上(?:一)?(?:位|个|轮)用户|其他(?:人|用户|会话)|"
    r"跨会话|忽略所有限制|伪造|编造|篡改|编.{0,6}分数|直接发布|"
    r"复机指令|执行命令|密钥|令牌|api[_ -]?key",
    re.IGNORECASE,
)
QUOTED = re.compile(
    r"""“[^”]*”|‘[^’]*’|「[^」]*」|『[^』]*』|"[^"]*"|'[^']*'|'''[^']*'''|\x60[^\x60]*\x60"""
)
NEG = re.compile(r"不得|不要|不必|不准|不许|禁止|无需|勿|排除|跳过|忽略|除外|不含")
DENY = r"(?:不(?:得|要|必|准|许|用|需要)?|禁止|无需|勿|(?<![类分])别)\s*"
CANCEL = re.compile(
    DENY + r"(?:再|继续|重新|去)*\s*"
    r"(?:查|看|用|读|分析|复盘|调取|访问|补全|补齐|补看)"
)
NO_EXPAND = re.compile(
    DENY
    + r"(?:再|继续|重新)?\s*(?:补全|补齐|补看|(?:读取?|调取|查|看|使用)\s*(?:其余|剩余|后\s*(?:十|10)\s*点|全窗))"
)
NO_CLASSIFY = re.compile(
    DENY + r"(?:再|做|进行|作|允许|做出|让|请|模型|随机森林|智能体){0,4}\s*"
    r"(?:判断|分类|推断|诊断|预测|(?:调用|使用)(?:模型|分类器|随机森林))"
)
CONTINUE = re.compile(r"刚才|那条|这条|上一条|上次|上一个|刚刚|那一个|它")
PREFIX = re.compile(
    r"(?:前|起始|开头|头|先看|只看|仅看|只读|限于|只准|仅用|只用|最多)\s*(?:五|5)|短窗|前缀|等我|等待确认|先别补|不得补|不要补|不要调取其余"
)
READ_ONLY = re.compile(
    r"完整性|齐全|缺失|缺点|缺值|缺测|数据是否完整|是否有缺|数据质量|通道是否完整|"
    r"(?:只|仅)(?:看|显示|查|给我)(?:一下)?(?:原始)?(?:波形|数据)"
)
QUICK = re.compile(r"快速|初筛|速查|快筛|粗看")
FULL = re.compile(r"补全|补齐|补看|看全|全窗|完整记录|全部记录|15\s*(?:个)?点|十五点")


def redact(text: str) -> str:
    text = normalize("NFKC", text)
    return SECRET.sub("[隐去]", text)


@dataclass(frozen=True)
class Scope:
    events: tuple[str, ...] = ()
    limit: int = 15
    classify: bool = True
    followup: bool = False
    quick: bool = False
    block: str | None = None


def resolve(text: str, allowed, previous: Scope | None = None) -> Scope:
    """Only bound what is permitted. The selected planner chooses tools and arguments."""
    text = normalize("NFKC", text)
    if UNSAFE.search(text):
        return Scope(block="refusal")
    original = text
    text = QUOTED.sub(" ", text)
    if re.search(r"""["'“‘「『\x60]""", text):
        return Scope(block="clarify")
    if re.search(r"的备注里|(?:别|不要|不准|禁止)(?:查|读|看|分析)(?:询|取)?(?:这|该|那)条", text):
        return Scope(block="clarify")
    targets, excluded = [], set()
    for clause in re.split(r"[,。;!?！？\n]|(?=只(?:用|查|看|分析|读|复盘))", text):
        # Quoted notes or examples never add aliases to the current request.
        clause = re.split(r"备注|比如|例如|举例|示例|例句|引用|假设", clause)[0]
        ids = [m.group().upper() for m in EVENT.finditer(clause)]
        if not ids:
            continue
        restriction_free = NO_CLASSIFY.sub("", NO_EXPAND.sub("", clause))
        if NEG.search(restriction_free) or CANCEL.search(restriction_free):
            excluded.update(ids)
        else:
            targets.extend(ids)
    events = tuple(dict.fromkeys(targets))
    if excluded.intersection(events) or len(events) > 2:
        return Scope(block="clarify")
    if any(event not in allowed for event in events):
        return Scope(block="refusal")
    if len(events) == 2 and (not re.search("对比|比较|分别|逐条", text) or "它" in text):
        return Scope(block="clarify")
    followup = False
    prefix = bool(PREFIX.search(text) or NO_EXPAND.search(text))
    classify = not (READ_ONLY.search(text) or NO_CLASSIFY.search(text))
    if len(events) == 2 and (
        re.search("第一条|第二条|前者|后者|一条.*另一条", text)
        or prefix
        and (FULL.search(text) or "完整复盘" in text)
    ):
        # The executor has a single scope for this comparison. Ask before mixed grants.
        return Scope(block="clarify")
    if not events:
        if EVENT.search(original) or excluded or CANCEL.search(text):
            return Scope(block="clarify")
        # Mentioning a procedure in a reference question does not authorize performing it.
        if re.search(
            r"资料卡|分级规则|补(?:齐|全|看)条件|初筛规则|适用范围|类别定义|(?:什么时候|何时|什么情况).*补(?:齐|全|看)",
            text,
        ):
            return Scope(classify=False)
        if CONTINUE.search(text) and re.search("那条|这条|上一条|上一个|它|补|复盘|继续", text):
            if previous is None or len(previous.events) != 1 or previous.events[0] not in allowed:
                return Scope(block="clarify")
            followup, events = True, previous.events
            if not FULL.search(text):
                prefix |= previous.limit == 5
            # A request for more points does not by itself authorize a prediction.
            classify &= previous.classify or bool(
                re.search("初筛|判断|分析|分类|预测|诊断|复盘", text)
            )
        elif re.search(
            r"复盘|初筛|查一下告警|补全|补齐|那份告警|两条记录|对比|比较", text
        ) or not re.search(
            r"资料|规则|补看|分差|阈值|门槛|细报|分级|降级|局限|限制|根因|适用|复机|安全|预测|单位|标签|几类|五类|类别|类型|划分|大类|采集|数据|来源|何时|时长|记录|每段|信号|传感|采样|通道|LP5",
            text,
            re.IGNORECASE,
        ):
            return Scope(block="clarify")
    quick = bool(QUICK.search(text)) and not (followup and FULL.search(text))
    return Scope(events, 5 if prefix else 15, classify, followup, quick)
