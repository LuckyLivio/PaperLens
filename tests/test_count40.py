"""Constructed language examples. No experiment inputs or model invocations."""

from copy import deepcopy
from decimal import Decimal

import pytest

from research.accuracy.count40 import count_match

ZH = "研究招募了4名大学生。"
EN = "Four university students were recruited."


def card(text):
    return {"paper_id": "p", "kind": "text", "text": text}


@pytest.mark.parametrize(
    ("statement", "source", "value"),
    [
        (ZH, EN, 4),
        ("共招募了４位大学生。", "The sample consisted of four college students.", 4),
        (
            "研究者招募了 4 名大学生。",
            "The task was described. We recruited four university students to complete the task.",
            4,
        ),
        ("受邀者包括1名教师。", "We invited one teacher.", 1),
        (
            "团队请12名标注员完成此任务。",
            "The data were labeled by twelve annotators.",
            12,
        ),
        ("招募了3名女性志愿者。", "We recruited three female volunteers.", 3),
        ("实验组有5名患者。", "The experimental group included five patients.", 5),
        (
            "对照组有3名男学生。",
            "Three male students from the control group were interviewed.",
            3,
        ),
        ("访谈了20位参与者。", "We interviewed twenty participants.", 20),
    ],
)
def test_direct_counts(statement, source, value):
    cards = [card(source)]
    saved = deepcopy(cards)
    assert count_match(statement, cards, Decimal(value))
    assert cards == saved


@pytest.mark.parametrize(
    "source",
    [
        "Four students were recruited.",
        "Four graduate students were recruited.",
        "Four university teachers were recruited.",
        "We recruited four female university students.",
        "We recruited four university students from the treatment group.",
        "Four university students participated in each group.",
        "Four university students were excluded.",
        "We did not recruit four university students.",
        "There were no four university students.",
        "We recruited nearly four university students.",
        "At least four university students were interviewed.",
        "A minimum of four university students participated.",
        "Up to four university students took part.",
        "Between three and four university students were surveyed.",
        "We recruited three to four university students.",
        "Three-four university students volunteered.",
        "Four or five university students participated.",
        "Four university students and teachers were invited.",
        "We surveyed twenty-four university students.",
        "A total of twenty four university students attended.",
        "One hundred and four university students volunteered.",
        "One of four university students enrolled.",
        "Four dozen university students participated.",
        "Four times as many university students enrolled.",
        "We invited the fourth university student.",
        "Four university students were the first to leave.",
        "University students attended for four days.",
        "We recruited university students on May four.",
        "The study lasted four years.",
        "Four percent of university students enrolled.",
        "Four-year university students participated.",
        "We tested four university students per session.",
        "We recruited four. University students were eligible.",
        "We recruited four\nuniversity students.",
        "Four university students aged 19 participated.",
        "Four university students were recruited (two male).",
        "We recruited four university students from the other site.",
        "Five university students participated.",
        "Four university students participated. Four university students left.",
    ],
)
def test_insufficient_witness(source):
    assert not count_match(ZH, [card(source)], Decimal(4))


@pytest.mark.parametrize(
    "statement",
    [
        "约4名大学生参加。",
        "有接近4名大学生参加。",
        "第4名大学生。",
        "排除了4名大学生。",
        "并没有4名大学生。",
        "共3至4名大学生。",
        "四到4名大学生。",
        "4名大学生左右。",
        "4名大学生以上。",
        "4名大学生和教师。",
        "4名大学生每人交卷。",
        "需4名大学生的两倍。",
        "对照组有4名大学生。",
        "4名大学生中有女性。",
        "4名本科生。",
        "4名学生。",
        "4名女大学生。",
        "4名大学生物学教师。",
        "4名大学生参加4次。",
        "4月招募了4名大学生。",
        "4%的大学生。",
        "先招募14名大学生。",
        "招募4.0名大学生。",
        "招募-4名大学生。",
        "4名大学生、三名教师。",
    ],
)
def test_ambiguous_request(statement):
    assert not count_match(statement, [card(EN)], Decimal(4))


def test_binding_and_scope():
    for cards in (
        [],
        [card("We recruited four"), card("university students.")],
        [card(EN) | {"kind": "table"}],
        [card(EN), card("A separate paper.") | {"paper_id": "q"}],
        [card(EN), card(EN)],
    ):
        assert not count_match(ZH, cards, Decimal(4))
    assert not count_match(ZH, [card(EN)], Decimal(5))
    assert count_match("样本由4名大学生组成。", [card(EN)], Decimal(4))
    assert not count_match(
        "对照组已招募。4名大学生参加。",
        [card("The control group included four university students.")],
        Decimal(4),
    )
    for unsafe in ("4名大学生与教师参加。", "4名大学生志愿者参加。", "- 4 名大学生。"):
        assert not count_match(unsafe, [card(EN)], Decimal(4))
    assert not count_match(
        "实验组有4名大学生。",
        [card("The control group included four university students.")],
        Decimal(4),
    )
    assert not count_match(
        "对照组有4名大学生。",
        [card("The control group was contacted. " + EN)],
        Decimal(4),
    )
