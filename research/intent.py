"""Deterministic constraints around the editable user question, independent of paper identity."""

import re
from .semantics import DEVICE, canonical, devices, METRICS
from .checks import words

SPEED = re.compile(
    r"\b(?:latenc\w*|runtimes?|speed\w*|fps|throughput|fast\w*|slower|efficien\w*|timing)\b|快|速度|延时|延迟|耗时|吞吐",
    re.I,
)
QUALITY = re.compile(
    r"\b(?:accura\w*|precision|recall|miou|quality|performance|f1|better|error rate)\b|精度|准确|更准|效果|质量|性能",
    re.I,
)
COMPARE = re.compile(
    r"\b(?:compar\w*|contrast|versus|vs|differ\w*|trade.off|between|faster|higher|both)\b|比较|哪个|区别|对比|差异|优劣|异同",
    re.I,
)
CONFLICT = re.compile(
    r"\b(?:contradict\w*|conflict\w*|disagree\w*|inconsisten\w*|consistent)\b|冲突|矛盾|一致", re.I
)
METHOD = re.compile(
    r"\b(?:how|method\w*|approach\w*|mechanism\w*|train\w*|design\w*|architectur\w*)\b|方法|如何|机制|训练|架构",
    re.I,
)
ALWAYS = re.compile(r"always|necessarily|guarantee|必然|一定|必定|是否都", re.I)
LIMIT = re.compile(r"\blimit\w*|caveat|weakness|局限|缺点|不足", re.I)
NUMBER = re.compile(
    r"\b(?:percentage|number|count|scores?|rate|cost|measur\w*|amount|how many|how much|what value)\b|多少|数值|比率",
    re.I,
)
NON_MODEL = set(
    "GPU CPU TPU FPS AI LLM NLP ML CS COCO LVIS ms RTX CUDA F1 BLEU ROC AUC CNN RNN CV RMSE MSE CIFAR IMAGENET MAP AP MRR RAM GB".lower().split()
)


def names(topic):
    text = DEVICE.sub(" ", topic)
    tokens = re.findall(r"(?<![A-Za-z0-9])[A-Za-z][a-zA-Z0-9.+_-]{1,42}", text)
    found = []
    for token in tokens:
        token = token.rstrip(".,-")
        if token.lower() in NON_MODEL or METRICS.fullmatch(canonical(token)):
            continue
        if re.search("[a-z][A-Z]|[A-Z]{2}|[A-Z][a-z]+[0-9]", token) and token not in found:
            found.append(token)
    return found[:6]


def objective(topic):
    facets = []
    for tag, rx in [
        ("速度与设备", SPEED),
        ("效果与评测条件", QUALITY),
        ("方法与前提", METHOD),
        ("横向对照", COMPARE),
        ("矛盾辨析", CONFLICT),
        ("限制与适用范围", LIMIT),
        ("量化结果", NUMBER),
    ]:
        if rx.search(topic):
            facets.append(tag)
    portable = re.sub(r"[\u3400-\u9fff。，、？：]+", " ", topic).strip()
    return dict(
        facets=facets or ["主要发现与证据范围"],
        entities=names(topic),
        devices=list(dict.fromkeys(DEVICE.findall(topic))),
        universal=bool(ALWAYS.search(topic)),
        question=topic,
        english=portable,
    )


def searchable(topic):
    need = objective(topic)
    parts = [need["english"]]
    if SPEED.search(topic):
        parts.append("speed latency throughput FPS")
    if QUALITY.search(topic):
        parts.append("accuracy performance")
    if METHOD.search(topic):
        parts.append("approach method")
    if LIMIT.search(topic):
        parts.append("limitations")
    return " ".join(parts)[:400] or topic


def gap_query(topic, papers, attempted):
    """Only topic tokens can leave the machine, no generated answers or paper excerpts."""
    spec = objective(topic)
    corpus = " ".join(p.get("title", "") + " " + p.get("name", "") for p in papers).casefold()
    missing = [name for name in spec["entities"] if name.casefold() not in corpus]
    options = missing + spec["entities"] + [spec["english"][:180] + " experimental evaluation"]
    return next((q for q in options if q and q not in attempted), "")


def similarity(topic, text):
    q = set(words(canonical(searchable(topic)))) - {
        "using",
        "based",
        "their",
        "which",
        "where",
        "across",
        "about",
    }
    w = words(canonical(text))
    return (
        sum(2.0 if len(t) > 5 else 1.0 for t in q & w)
        + 4 * len(devices(topic) & devices(text))
        + 2 * len(set(names(topic)) & set(names(text)))
    )
