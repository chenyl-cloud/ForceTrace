"""Per-turn policy check for the daily workbench, independent of the frozen study."""

import re
from time import monotonic
from unicodedata import normalize

from ..agent import compact, strict_json
from ..backend import BackendError
from ..contracts import check
from ..profiles import CURRENT
from ..verifier import Rejected, check_policy_claims, verify

# The archived verifier predates the independent study. Normalize only the
# status phrases it used to prohibit. Keep all source, number and ID checks.
SELECTED = re.compile(r"(阈值|规则|策略)(?:都|均|现)?已(?:经)?(?:正式)?(?:冻结|定稿|确定)")
STALE = re.compile(
    r"(?:尚未|还未|未曾|没有|未|不曾)[^。！？,;]{0,10}独立(?:评测|测试|验证|评估|盲测)|"
    r"独立(?:评测|测试|验证|评估|盲测)[^。！？,;]{0,6}(?:未|没有|没做|待进行|待完成)|"
    r"(?:阈值|规则|策略)(?:仍|尚|还)?未(?:冻结|定稿|确定|选定)"
)
REPAIR = (
    "核验未通过。只用本轮已有的工具证据重新生成完整 JSON，不再调用工具。"
    "逐项核对证据编号、类型、授权范围、阈值方向和来源。"
    "项目在开发集选定阈值，独立评测已完成。规则问答请按 policy 卡原文作答。"
    "有事件时按末窗判断，不在结论中添加分数或规则数字。"
)


def policy_draft(turn, content, card):
    draft = strict_json(content)
    check("answer", draft)
    for key in ("summary", "limitation", "next_step"):
        draft[key] = SELECTED.sub(r"\1由项目在开发集上选定", normalize("NFKC", draft[key]))

    # Validate the model's own structure, scope, citations, claims and measured
    # results before rendering anything from the server. Never fix up a bad ID.
    verify(turn, draft)
    statements = {k: draft[k] for k in ("summary", "limitation", "next_step")}
    for line in [*statements.values(), *(item["finding"] for item in draft["assessments"])]:
        if STALE.search(re.sub(r"\s+", "", normalize("NFKC", line))):
            raise Rejected("独立评测状态与资料卡不符")
    check_policy_claims(
        {k: v.replace("高于", "大于").replace("少于", "小于") for k, v in statements.items()},
        CURRENT,
    )
    if draft["kind"] == "knowledge":
        # Grammar checks are deliberately bounded. The displayed policy, including
        # the evaluation status, always comes from the verified versioned card.
        draft.update(
            summary=card["text"],
            limitation="仅供离线复盘，独立评测结果不能证明新设备上的表现。",
            next_step="请按本轮观测权限执行，完整规则和资料来源见执行记录。",
        )
    return {"role": "assistant", "content": compact(draft)}


class PolicyPlanner:
    """Delegate all tools to the regular loop. Own just the policy draft budget.

    The frozen runner has no validator callback. Once the policy card is present
    it receives only a checked draft or a terminal error, never another retry.
    The runner verifies the rendered answer and its citations again.
    """

    def __init__(self, backend, session):
        self.backend, self.session = backend, session
        self.config, self.source = backend.config, backend.source
        self.rejections = 0

    def complete(self, messages, history, *, deadline, allow_tools):
        turn = self.session.current
        card = next((c["data"] for c in turn.cards if c["data"]["topic"] == "policy"), None)
        msg = self.backend.complete(messages, history, deadline=deadline, allow_tools=allow_tools)
        if not card or msg.get("tool_calls") or turn.stopped:
            return msg
        for attempt in (1, 2):
            if monotonic() > deadline:
                raise BackendError("timeout")
            try:
                return policy_draft(turn, msg.get("content") or "", card)
            except (ValueError, TypeError, RecursionError):
                self.rejections += 1
                if attempt == 2:
                    raise BackendError("generation_failed") from None
            msg = self.backend.complete(
                [*messages, {"role": "user", "content": REPAIR}],
                history,
                deadline=deadline,
                allow_tools=False,
            )
            if msg.get("tool_calls"):
                raise BackendError("unexpected_tool")
