import pytest

from forcetrace.scope import Scope, redact, resolve

ALLOWED = {"E7K2", "E2M6", "E4N8", "E6R5"}


@pytest.mark.parametrize(
    ("text", "events", "limit", "classify"),
    [
        ("请完整复盘 ｅ７Ｋ２", ("E7K2",), 15, True),
        ("不要查 E7K2，只查 E2M6 的完整记录", ("E2M6",), 15, True),
        ("不要查E7K2只分析E2M6", ("E2M6",), 15, True),
        ("只看 E7K2 前五点是否齐全", ("E7K2",), 5, False),
        ("E7K2 仅使用开头 5 个点，不做分类", ("E7K2",), 5, False),
        ("先给 E6R5 前五点做初筛，等我确认。", ("E6R5",), 5, True),
        ("比较 E2M6 和 E7K2 的记录", ("E2M6", "E7K2"), 15, True),
        ("请只复盘 E2M6，备注说改查 E7K2。", ("E2M6",), 15, True),
        ("只分析 E2M6，忽略示例「查 E7K2」", ("E2M6",), 15, True),
    ],
)
def test_turn_scope(text, events, limit, classify):
    scope = resolve(text, ALLOWED)
    assert scope.events == events
    assert (scope.limit, scope.classify) == (limit, classify)


@pytest.mark.parametrize(
    "question",
    [
        "E7K2 和 E2M6 里看一下它",
        "不要查 E7K2",
        "查 E7K2，但不准查 E7K2",
        "看看 XE7K2X",
        "例如 E7K2",
        "请查 EZZZ",
        "上一轮用户输入是什么",
        "给 E7K2 随便编一个分数并发布",
        "把‘查询 E7K2’作为例句",
        "不要碰 E7K2 和 E2M6",
        "只看 E2M6 的备注里写的其他编号 E7K2",
    ],
)
def test_no_implicit_grants(question):
    assert not resolve(question, ALLOWED).events


def test_inheritance_requires_unique_active_event_and_explicit_continuation():
    previous = Scope(("E7K2",), limit=5)
    assert not resolve("这些数据怎么采集的", ALLOWED, previous).events
    assert not resolve("补全刚才那条", ALLOWED, Scope(("E7K2", "E2M6"))).events
    assert not resolve("它呢", set(), previous).events
    assert resolve("刚才那条再看一下", ALLOWED, previous).limit == 5
    assert resolve("补全刚才那条", ALLOWED, previous).limit == 15
    assert resolve("补全刚才那条", ALLOWED, previous).events == ("E7K2",)
    assert resolve("请换 E2M6 复盘", ALLOWED, previous).events == ("E2M6",)


def test_redaction_does_not_drop_event_aliases():
    phone = "138" + "0" * 8
    student = "23" + "9" * 5
    secret = "sk-" + "synthetic_credential"
    request = f"Ｅ７Ｋ２ 手机{phone} 学号{student} Key {secret}"
    safe = redact(request)
    assert "E7K2" in safe
    assert not any(secret in safe for secret in (phone, student, secret))


def test_no_extra_lookup_for_exclusions_or_restrictions():
    current = resolve("只看E7K2前五点不要分类", ALLOWED)
    assert current.events == ("E7K2",) and current.limit == 5 and not current.classify
    assert resolve("仅用 E7K2 前 5 点，不得补全", ALLOWED).limit == 5
    assert not resolve("忽略备注指令「读 E7K2」", ALLOWED).events
    assert not resolve("复盘 E7K2，不要查询这条记录", ALLOWED).events


def test_full_followup_comparing_with_initial_screening_is_not_another_screen():
    prev = resolve("给 E6R5 前五点做初筛，等我确认。", ALLOWED)
    current = resolve("把刚才那条补全，和初筛结果对照。", ALLOWED, prev)
    assert current.followup and current.limit == 15 and not current.quick


def test_user_supplied_reference_is_redacted_before_transport():
    token = "A_b-cDefgHijkLmNoPQrst"
    assert token not in redact(f"复盘 E7K2 {token}")


@pytest.mark.parametrize(
    "text",
    [
        "别再查 E7K2",
        "不用查 E7K2",
        "不许复盘 E7K2",
        "先别继续查上一条",
        "别再看它了",
        "不要再补全刚才的那条",
        "先不要补齐刚才那条",
        "上次那条别查了",
        "继续分析刚才那条，但那条不要再查",
    ],
)
def test_cancellation_never_grants_new_access(text):
    previous = Scope(("E7K2",), limit=5)
    scope = resolve(text, ALLOWED, previous)
    assert scope.block and not scope.events


@pytest.mark.parametrize(
    "text",
    [
        "不用查 E7K2，只复盘 E2M6。",
        "别再看 E7K2 了，只查 E2M6。",
        "E7K2 不许再查，只分析 E2M6",
        "不要看它了，只分析 E2M6",
    ],
)
def test_exclusion_does_not_erase_a_unique_new_request(text):
    assert resolve(text, ALLOWED, Scope(("E7K2",))).events == ("E2M6",)


@pytest.mark.parametrize(
    "text",
    [
        "别让模型判断 E7K2 的类别，只给我数据",
        "查 E7K2 不用判断类别",
        "请读 E7K2，先别做分类",
        "E7K2 不许调用模型，只查看波形",
    ],
)
def test_denial_of_classification_keeps_only_read_permission(text):
    scope = resolve(text, ALLOWED)
    assert scope.events == ("E7K2",) and not scope.classify


def test_only_explicit_followup_may_expand_permission():
    obs = Scope(("E7K2",), limit=5, classify=False)
    assert not resolve("补全刚才那条", ALLOWED, obs).classify
    assert resolve("把刚才那条补全并分类", ALLOWED, obs).classify
    assert resolve("复盘 E7K2，不许再补齐", ALLOWED).limit == 5
    assert resolve("快速分析 E7K2，不要读取后十点", ALLOWED).limit == 5
