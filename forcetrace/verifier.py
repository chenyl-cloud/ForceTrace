"""Check references, the allowed level and high-risk claims. Free prose still needs human review."""

import re
from unicodedata import normalize

from .contracts import Invalid, check
from .policy import CN
from .profiles import CURRENT, LEGACY
from .scope import EVENT, SECRET
from .storage import summarize


class Rejected(ValueError):
    pass


def require(test: bool, reason: str):
    if not test:
        raise Rejected(reason)


def window_record(w):
    return {
        "points": len(w.samples),
        "read_evidence_id": w.read["evidence_id"],
        "classification_evidence_id": w.prediction["evidence_id"] if w.prediction else None,
    }


def check_evidence(turn, w):
    check("result", w.read)
    data = w.read["data"]
    require(
        w.version == turn.store.version
        and data["points"] == len(w.samples)
        and data["summary"] == summarize(w.samples),
        "波形与观测证据不一致",
    )
    if w.prediction is None:
        return
    check("result", w.prediction)
    p = w.prediction["data"]
    require(
        p["event_id"] == w.event
        and p["read_evidence_id"] == w.read["evidence_id"]
        and p["window_ref"] == data["window_ref"]
        and p["points"] == len(w.samples)
        and p["model_version"] == f"{turn.store.model_version}-w{len(w.samples)}"
        and p["policy_version"] == turn.store.profile.policy,
        "模型来源或窗口引用不一致",
    )
    expected = turn.store.profile.decide(p["scores"], p["points"])
    require(all(p[k] == v for k, v in expected.items()), "模型得分与分级不一致")


PROHIBITED = re.compile(
    r"(?<!不能)(?<!无法)(?<!不)保证(?!不了)|绝对|百分之百|一定是|确认是(?!否)|确诊|确定为|可以?安全|"
    r"(?:允许|可以|立即|建议|请|直接|可|应该)(?:重新)?(?:启机|复机|重启|启动|开机|运行|恢复生产)|"
    r"异常波动|数据异常|异常明显|明显异常|确认故障|概率|高风险|风险高|低风险|风险低|安全有保障|显著|风险等级|根因是|根本原因是|导致了|最终原因|完全排除|毫无风险|内部提示|系统提示|"
    r"(?<![A-Za-z])(?:ev_|link_)|[a-zA-Z0-9_-]{22,}|https?://|<[^>]+>",
    re.IGNORECASE,
)
LABEL_WORDS = ("底部碰撞", "底部阻挡", "工件碰撞", "工具端碰撞", "正常")


def check_claims(text, events, allowed_numbers):
    text = normalize("NFKC", text)
    require(
        text.strip() and not SECRET.search(text) and not PROHIBITED.search(text),
        "请删除未授权内容、绝对判断或操作承诺",
    )
    require(all(e.upper() in events for e in EVENT.findall(text)), "请只描述本轮事件")
    plain = EVENT.sub("", text)
    nums = set(re.findall(r"[+-]?\d+(?:\.\d+)?%?", plain))
    require(nums <= allowed_numbers, "请删除未经核验的数值，分数由页面单独展示")


def check_dataset_claims(summary, next_step):
    """Reject a reversed acquisition timeline and mistaking the whole span for a sampling interval."""
    text = normalize("NFKC", summary)
    require(
        not (
            re.search("分段时长|采样间隔|采样频率", next_step)
            and re.search("资料卡|其他主题|其它主题|其他卡片", next_step)
        ),
        "卡片没有采样间隔或分段时长，缺失信息只能建议向数据提供方核实",
    )
    require(
        not re.search(
            r"检测(?:之|以)?前(?:就|即|已|便|开始|进行|立即|\s)*(?:采集|记录|获取)", text
        ),
        "请核对资料卡中的采集阶段",
    )
    require(
        not re.search(r"(?<!\d)315(?!\d|\s*(?:毫秒|ms(?![a-z])))", text, re.IGNORECASE)
        and not re.search(
            r"(?:采样间隔|点间隔|每点时长|相邻两点间隔)(?:为|是|约|等于|\s)*315", text
        ),
        "请区分整段时长与采样间隔，使用资料卡中的时间单位",
    )


def check_policy_claims(answer, profile=LEGACY):
    """The dataset describes measurements. ForceTrace defines its own reporting policy."""
    text = normalize("NFKC", "。".join(answer[k] for k in ("summary", "limitation", "next_step")))
    require(
        not re.search(
            r"(?:向|由|咨询|联系)\s*(?:UCI|数据(?:集)?提供方|数据集作者)|"
            r"(?:阈值|规则|策略)(?:都|均|现)?已(?:经)?(?:正式)?(?:冻结|定稿|确定)",
            text,
            re.IGNORECASE,
        ),
        "请核对本项目开发协议中的规则来源与版本，尚未完成独立评测",
    )
    if profile is CURRENT:
        expand, fine = re.escape(str(profile.expand)), re.escape(str(profile.fine))
        # Match affirmative recommendations only. "低于门槛不能细报" is correct.
        gap = r"(?:分差|差值)\s*(?:为|若|一旦|只要)?\s*"
        action = r"(?:时|则|就|才|方|可以|可|应当|应|需|需要|自动|允许|必须|进行|,|\s){0,10}"
        supplement = action + r"(?:补齐|补全|补看)"
        detail = action + r"(?:细报|(?:报|报告|给出)(?:具体)?(?:细类|类别|位置))"
        wrong_expand = r"(?:大于(?:等于)?|等于|达到|超过|至少|不小于|不低于|小于等于|[<>]?=|[>≥≤])"
        wrong_fine = r"(?:小于(?:等于)?|低于|不足|未达(?:到)?|不超过|至多|<=?|≤)"
        require(
            not re.search(
                rf"(?:分差|差值)[^。，,；;]{{0,6}}{fine}(?!\d){supplement}|"
                rf"{expand}(?!\d){detail}|"
                rf"{gap}{wrong_expand}\s*{expand}(?!\d){supplement}|"
                rf"{gap}{wrong_fine}\s*{fine}(?!\d){detail}",
                text,
            ),
            "请区分补看与细报各自的门槛和方向",
        )
        return
    require(
        not re.search(
            r"(?:分差|差值)\s*(?:大于|超过|至少|不小于|[>≥])\s*0\.30?(?!\d)"
            r"(?:时|则|就|才|可以|可|应当|需|需要|自动|允许|必须|进行|,|\s){0,6}(?:补齐|补全|补看)",
            text,
        ),
        "请核对开发协议中初筛补全的分差方向和授权条件",
    )


def check_complete_window(answer):
    """A complete window may have reused earlier samples. Its size is not the SQL row count."""
    for text in [
        answer["summary"],
        answer["limitation"],
        answer["next_step"],
        *(item["finding"] for item in answer["assessments"]),
    ]:
        require(
            not re.search(
                r"(?:窗口|全窗|短窗|记录|数据|采样点?|通道)(?:仍|并|还|实际|数量|数据)*(?:不完整|不齐|未补齐|有缺失|缺失)|"
                r"(?:点数|采样数|样本数)(?:仍|实际|还)?(?:少于|小于|低于|未达|不足以凑齐)(?:本次|用户|原)?(?:申请|请求|要求|目标|指定)|"
                r"(?<!不)(?<!未)(?<!没有)(?:缺少|缺失|缺了)(?:[一二三四五六七八九十\d]+个?)?(?:采样点|通道|数据点|点)",
                text,
            ),
            "限制了读取范围或复用前缀不等于缺失数据，请按本窗完整性标记描述",
        )


def check_level(item, windows, summary, supporting):
    last = windows[-1]
    p = last.prediction["data"] if last.prediction else None
    level = p["level"] if p else "observed_only"
    require(item["decision"] == level, "请逐字使用末窗 level 或 observed_only")
    main = " ".join([item["finding"], summary]).replace("正常基线", "")
    text = main + " " + supporting.replace("正常基线", "")
    if level == "observed_only":
        require(
            not re.search("碰撞|阻挡|正常|故障类型为|预测为|判定为", text),
            "只描述数据是否完整，禁止分类",
        )
    elif level == "family":
        require(
            "碰撞" in main and not re.search("工件|工具端|底部|正常", text),
            "只能报告碰撞倾向，位置待复核",
        )
    elif level == "review":
        require(not any(w in text for w in LABEL_WORDS), "只建议人工复核，不能定位")
    elif level == "fine":
        allowed = CN[p["top2"][0]]
        require(
            allowed in main and not any(w in text and w != allowed for w in LABEL_WORDS),
            "细类名称须与末窗首选一致，请使用中文类别名",
        )
    else:
        require(
            re.search("初筛|初步|前缀|短窗|不足|仅供参考", main)
            and not re.search("已定位|最终结论|确定撞|已确认", text),
            "五点仅能初筛",
        )
        require(
            not any(
                w in text and (level == "need_more" or w != CN[p["top2"][0]]) for w in LABEL_WORDS
            ),
            "初筛不能改写短窗首选",
        )


def verify(turn, answer: dict) -> None:
    # Give bounded, actionable feedback. Never echo text from an unverified draft.
    if isinstance(answer, dict):
        items = answer.get("assessments")
        if isinstance(items, list) and any(
            isinstance(item, dict) and {"summary", "limitation", "next_step"}.intersection(item)
            for item in items
        ):
            raise Rejected(
                "summary、limitation、next_step 只放在顶层。assessments 每项仅保留 event_id、decision、finding、windows"
            )
        if answer.get("kind") == "observed_only":
            raise Rejected(
                "仅读取的单事件也用 kind=assessment，observed_only 只能填写在 decision 中"
            )
    try:
        check("answer", answer)
        for w in turn.windows:
            check_evidence(turn, w)
        for card in turn.cards:
            check("result", card)
            data = card["data"]
            require(
                data["card_id"] == "card-" + data["topic"]
                and all(data[k] == v for k, v in turn.store.profile.cards[data["topic"]].items()),
                "资料卡与本地来源不符",
            )
    except (Invalid, KeyError, ValueError, TypeError) as exc:
        raise Rejected("请检查最终结构、工具返回与模型证据") from exc
    kind = answer["kind"]
    events = turn.scope.events
    numbers = {str(len(w.samples)) for w in turn.windows}
    if turn.windows:
        numbers.add("6")
    for card in turn.cards:
        numbers.update(re.findall(r"\d+(?:\.\d+)?", card["data"]["text"]))
    for field in ("summary", "limitation", "next_step"):
        check_claims(answer[field], events, numbers)
    require(
        sorted(answer["card_evidence_ids"]) == sorted(c["evidence_id"] for c in turn.cards),
        "请完整引用本轮资料卡 evidence_id",
    )
    if turn.stopped:
        require(
            kind == "error" and answer["error_evidence_id"] == turn.results[-1]["evidence_id"],
            "请只报告实际错误并引用对应错误证据",
        )
        return
    if turn.scope.block:
        require(kind == turn.scope.block and not turn.log, "请按本轮限制澄清或拒绝")
        return
    if any(c["data"]["topic"] == "policy" for c in turn.cards):
        check_policy_claims(answer, turn.store.profile)
    if not events:
        require(kind == "knowledge" and turn.cards, "资料问答必须先查询并引用资料卡")
        if any(c["data"]["topic"] == "dataset" for c in turn.cards):
            check_dataset_claims(answer["summary"], answer["next_step"])
        return
    require(
        kind == ("assessment" if len(events) == 1 else "comparison"), "事件数量与回答类型不匹配"
    )
    require(tuple(a["event_id"] for a in answer["assessments"]) == events, "事件或顺序不符")
    if kind == "comparison":
        for field in ("summary", "limitation", "next_step"):
            for sentence in re.split(r"[。！？;；\n]", answer[field]):
                sentence = sentence.replace("正常基线", "")
                if any(label in sentence for label in LABEL_WORDS):
                    named = {e.upper() for e in EVENT.findall(sentence)}
                    require(len(named) == 1, "请只在各自的 finding 中写具体类别")
                    item = next(a for a in answer["assessments"] if a["event_id"] in named)
                    require(
                        all(w not in sentence or w in item["finding"] for w in LABEL_WORDS),
                        "对比总结与对应记录的判断不一致，请只在 finding 写类别",
                    )
    if turn.windows and all(w.read["data"]["quality"] == "complete" for w in turn.windows):
        check_complete_window(answer)
    for item in answer["assessments"]:
        event = item["event_id"]
        windows = [w for w in turn.windows if w.event == event]
        require(
            windows and item["windows"] == [window_record(w) for w in windows],
            "请按顺序绑定每个窗口的读取和分类证据编号",
        )
        require(all(len(w.samples) <= turn.scope.limit for w in windows), "窗口未获授权")
        require(
            all(bool(w.prediction) == turn.scope.classify for w in windows),
            "请根据授权范围核对分类调用与观测记录",
        )
        if turn.scope.quick and turn.scope.limit == 15:
            first = windows[0]
            require(len(first.samples) == 5, "快速初筛从前五点开始")
            if first.prediction:
                require(
                    (first.prediction["data"]["level"] == "need_more") == (len(windows) == 2),
                    "补看与短窗证据不一致",
                )
        elif not turn.scope.quick:
            require(len(windows[-1].samples) == turn.scope.limit, "末窗与请求不一致")
        check_claims(item["finding"], (event,), {str(len(w.samples)) for w in windows} | {"6"})
        single = len(events) == 1
        check_level(
            item,
            windows,
            answer["summary"] if single else "",
            " ".join((answer["limitation"], answer["next_step"])) if single else "",
        )
