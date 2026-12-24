"""A narrow witness for a missing person count, never a support decision."""

import re
import unicodedata

_WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
]
_ROLES = {
    "大学生": ("university student", "college student"),
    "学生": ("student",),
    "本科生": ("undergraduate", "undergraduate student"),
    "研究生": ("graduate student", "postgraduate student"),
    "参与者": ("participant",),
    "受试者": ("subject",),
    "患者": ("patient",),
    "志愿者": ("volunteer",),
    "教师": ("teacher",),
    "标注员": ("annotator",),
}
_GROUPS = {
    "对照组": "control group",
    "实验组": "experimental group",
    "治疗组": "treatment group",
}
_ZH = re.compile(
    r"(?<![a-z0-9._+−\-×≈<>~])([1-9][0-9]?)\s*[名位]\s*(?:(男|女)性?)?("
    + "|".join(_ROLES)
    + r")(?!物|活|命|理|志愿者|患者|左右|以上|以下|或|与|和|及|以及|、|每|各)"
)
_ZH_UNSAFE = re.compile(
    r"不|没|未|无|否|排除|剔除|假设|预计|计划|约|大致|大概|近|至少|至多|超过|多于|少于|"
    r"高于|低于|最多|最少|第|之间|范围|每|各|倍|之一|余|多达|可能|平均|上限|下限|仅需|"
    r"[%‰<>≈~±×–—]|[一二两三四五六七八九十百千万][名位年月日]|"
    r"男性|女性|年龄|健康|成年|儿童|组(?!成|织)|[零一二两三四五六七八九十百千万]\s*(?:到|至|-)"
)
_EN_UNSAFE = re.compile(
    r"\d|[%‰<>≈~±×–—]|n['’]t\b|\b(?:"
    + "|".join(_WORDS)
    + r"|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|dozen|"
    r"no|not|never|without|neither|none|exclude[ds]?|except|failed|planned|expected|would|"
    r"could|might|hypothetical|approximately|about|around|roughly|nearly|almost|over|"
    r"under|least|most|fewer|more|less|between|range|either|or|each|per|every|times|"
    r"mean|average|median|minimum|maximum|instead|rather|up to|plus|minus|at a time|"
    r"fold|first|second|third|fourth|last|respectively|aged?|healthy|adult|male|female|"
    r"men|women|groups?|arms?|cohorts?|baseline|follow-up|controls?|percent|fraction)\b"
)
_HEAD = re.compile(
    r"(?:^|\b(?:by|were|was|with|included|involved|comprised|recruited|selected|"
    r"employed|hired|invited|surveyed|enrolled|interviewed|asked|trained|used|"
    r"consisted of|made up of|total of|sample of|among|from) )$"
)


def _norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def count_match(statement, cards, value):
    """Only for a missing non-% Decimal in a reported statement with bound text cards."""
    if (
        not cards
        or any(c.get("kind") != "text" or not c.get("paper_id") for c in cards)
        or len({c["paper_id"] for c in cards}) != 1
    ):
        return False
    text = _norm(statement)
    match = _ZH.search(text)
    if (
        not match
        or len(re.findall(r"\d+", text)) != 1
        or re.search(r"[。！？!?]|\.(?:\s|$)", text.rstrip("。！？.!?"))
        or re.search(r"[+−-]\s*$", text[: match.start()])
    ):
        return False
    number, gender, role = match.groups()
    n = int(number)
    if n != value or n >= len(_WORDS):
        return False
    rest = text[: match.start()] + " " + text[match.end() :]
    groups = [g for g in _GROUPS if g in rest]
    if len(groups) > 1 or _ZH_UNSAFE.search(
        rest.replace(groups[0], "", 1) if groups else rest
    ):
        return False
    sex = {"男": "male ", "女": "female ", None: ""}[gender]
    names = "|".join(name + ("s" if n != 1 else "") for name in _ROLES[role])
    phrase = re.compile(
        r"\b"
        + _WORDS[n]
        + " "
        + sex
        + "(?:"
        + names
        + r")\b(?![-’']| (?:and|or|out of|short|fewer|more)\b)"
    )
    found = 0
    for card in cards:
        # Never assemble a phrase or group label across sentence or card boundaries.
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", card["text"]):
            sentence = _norm(sentence)
            hit = phrase.search(sentence)
            if not hit:
                continue
            before, after = sentence[: hit.start()], sentence[hit.end() :]
            context = before + " " + after
            if after.startswith(" from ") and not (
                groups
                and re.match(r" from (?:the )?" + _GROUPS[groups[0]] + r"\b", after)
            ):
                return False
            if groups:
                group = _GROUPS[groups[0]]
                if not re.search(r"\b" + group + r"\b", context):
                    return False
                context = context.replace(group, "", 1)
            if not _HEAD.search(before) or _EN_UNSAFE.search(context):
                return False
            found += 1
    return found == 1
