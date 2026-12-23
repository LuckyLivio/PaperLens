"""Independent support checks. Exact locations, quantity constraints and NLI are separate tests."""

import re
import unicodedata
from functools import lru_cache

from scripts.agent_nli import NAME

from . import CACHE

NUM = re.compile(
    r"(?<![\w.])(?:[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?)(?:\s?(?:%|ms|milliseconds?|s(?:econds?)?|GB|GiB|MB|hours?|joules?|tokens?/s|fps|×|x))(?!\w)|(?<![\w.])[+-]?\d+(?:\.\d+)?(?!\w)",
    re.IGNORECASE,
)
DEVICE = re.compile(
    r"(?<![a-z0-9_])(?:(?:(?:iphone|pixel|snapdragon|geforce|rtx)\s*|(?:a|v|h|t|mi))-?\d{1,4}(?:\s?(?:ti|pro(?:\s*max)?|max|ultra))?|cpu|gpu|tpu)(?![a-z0-9_])",
    re.IGNORECASE,
)
CONDITION = re.compile(
    r"\b(?:sub[- ]?task|track|split|fold|setting|scenario|group|phase)\b\s*[-:#]?\s*[\w.-]+", re.IGNORECASE
)
# Only explicit labels and known corpora are scopes. A capitalized model is not a dataset.
DATASET = re.compile(
    r"\b(?:coco(?:[- ]?20\d\d)?|lvis|imagenet(?:[- ]?1k)?|cifar[- ]?(?:10|100)|squad|mnist|cityscapes|pascal voc|glue|superglue|ms marco|qasper|beir)\b",
    re.IGNORECASE,
)
LABELED = re.compile(
    r"\bdata ?set\s*[:#-]?\s+(?!(?:is|was|has|with|on|for|in|of|to|and|contains|used|from)\b)([\w.-]+)",
    re.IGNORECASE,
)
RANGE = re.compile(
    r"(?<![\w.])([+-]?\d+(?:\.\d+)?(?:\s?(?:%|ms|fps|s|gb|mb))?) to ([+-]?\d+(?:\.\d+)?(?:\s?(?:%|ms|fps|s|gb|mb))?)(?!\w)",
    re.IGNORECASE,
)
NEG = re.compile(r"\b(?:not|never|neither|cannot|no|without|fails? to|didn't|doesn't)\b", re.IGNORECASE)
HEDGE = re.compile(
    r"\b(?:could|possibly|uncertain|might|may|potentially|suggests?|can be associated|appears?)\b",
    re.IGNORECASE,
)
CAUSE = re.compile(
    r"\b(?:caus(?:e[sd]?|ing|al)|leads? to|results? in|induces?|because of|due to)\b", re.IGNORECASE
)
BOUNDS = re.compile(
    r"\b(?:up to|at most|no more than|at least|no less than|less than|over|more than|approximately|about)\s*(?=\d)",
    re.IGNORECASE,
)
STRONG = re.compile(
    r"\b(?:always|necessarily|proves?|guarantees?|universally|everywhere|all datasets)\b", re.IGNORECASE
)
METRICS = re.compile(
    r"\b(?:(?:macro|micro|weighted) f1|miou|f1|accuracy|latency|throughput|fps|precision|recall|bleu|auc|rmse|mrr)\b",
    re.IGNORECASE,
)


def canonical(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("−", "-")
    text = re.sub(r"\bf[- ]?1[- _]?(macro|micro|weighted)\b", r"\1 f1", text)
    text = re.sub(r"\b(macro|micro|weighted)[ _-]?(?:averaged?[ -]?)?f[- ]?1\b", r"\1 f1", text)
    text = re.sub(r"\bf[- ]?1(?:[ -]score)?\b", "f1", text)
    text = re.sub(r"\b(?:mean (?:iou|intersection over union)|m-iou)\b", "miou", text)
    text = re.sub(r"\bframes (?:per|/) second\b", "fps", text)
    text = re.sub(r"\b(?:milliseconds?)\b", "ms", text)
    text = re.sub(r"\b(?:seconds?)\b", "s", text)
    text = re.sub(r"\b(?:percent(?:age)?)(?!\w)", "%", text)
    text = re.sub(r"(?<=\d)\s*[-–—]\s*(?=\d)", " to ", text)
    return " ".join(text.split())


def numbers(text):
    words = DEVICE.sub(" ", canonical(text))
    return [re.sub(r"\s+", "", m.group(0)) for m in NUM.finditer(words)]


def devices(text):
    return {re.sub(r"[\s-]", "", m.casefold()) for m in DEVICE.findall(text)}


def limits(text):
    return {re.sub(r"[\s\-:#]", "", m.rstrip(".").lower()) for m in CONDITION.findall(text)}


def datasets(text):
    names = DATASET.findall(text) + LABELED.findall(text)
    return {re.sub(r"[\s-]", "", name.rstrip(".").casefold()) for name in names}


def _focus(premise, claim):
    """Apply hedges and bounds to relevant sentences, keeping NLI's full premise intact."""
    sentences = re.split(r"(?<=[.!?;])\s+", premise)
    if len(sentences) == 1:
        return premise
    quantities = set(numbers(claim))
    metrics = set(METRICS.findall(claim))

    def matches(s):
        return bool(quantities & set(numbers(s))) if quantities else bool(metrics & set(METRICS.findall(s)))

    relevant = [s for s in sentences if matches(s)]
    if len(relevant) > 1 and metrics:
        same = [s for s in relevant if metrics.intersection(METRICS.findall(s))]
        if same and quantities <= set(numbers(" ".join(same))):
            relevant = same
    if not relevant:
        tokens = set(re.findall(r"\b[a-z]{4,}\b", claim))
        relevant = [max(sentences, key=lambda s: len(tokens.intersection(re.findall(r"\b[a-z]{4,}\b", s))))]
    return " ".join(relevant)


def _ranges(text):
    return {tuple(re.sub(r"\s+", "", x) for x in pair) for pair in RANGE.findall(text)}


def guard(premise, claim):
    """Necessary conditions, deliberately not an entailment test."""
    p, c = canonical(premise), canonical(claim)
    if not c or len(c) < 8:
        return "insufficient", "未形成可核验的陈述"
    if not devices(c) <= devices(p) or not limits(c) <= limits(p) or not datasets(c) <= datasets(p):
        return "insufficient", "设备、数据集、子任务或实验范围缺少依据"
    if not set(numbers(c)) <= set(numbers(p)):
        return "conflict", "数值、范围或单位无法与引用对齐"
    p = _focus(p, c)
    for scope in (devices, limits, datasets):
        if scope(p) and scope(c) and scope(p).isdisjoint(scope(c)):
            return "insufficient", "所述数值来自不同设备或实验条件"
    asserted = _ranges(c)
    if not asserted <= _ranges(p):
        return "insufficient", "引文未给出这一完整范围"
    if any(set(pair) & set(numbers(c)) for pair in _ranges(p) - asserted):
        return "insufficient", "不能将区间端点当作单一测量值"
    if re.search(r"\b(?:macro|micro|weighted) f1\b", c) and not set(METRICS.findall(c)) <= set(
        METRICS.findall(p)
    ):
        return "conflict", "指标聚合方式与引文不一致"
    if CAUSE.search(c) and not CAUSE.search(p):
        return "insufficient", "引文不足以支持因果关系"
    if STRONG.search(c) and not STRONG.search(p):
        return "insufficient", "不能从有限实验外推普遍结论"
    # A local qualifier on an omitted attribute does not qualify the rest of the sentence.
    hedged = re.sub(
        r"\b(?:possibly|potentially)\s+([a-z]+(?:ed|ive|al|ous|ful))\b",
        lambda m: m[0] if re.search(r"\b" + re.escape(m[1]) + r"\b", c) else "",
        p,
    )
    if HEDGE.search(hedged) and not HEDGE.search(c):
        return "insufficient", "陈述省略了原文的不确定性"
    quantities = set(numbers(c))

    def bounds(text):
        return {
            (m[0].strip(), value)
            for m in BOUNDS.finditer(text)
            for value in numbers(text[m.end() : m.end() + 48])[:1]
            if value in quantities
        }

    if not bounds(p) <= bounds(c):
        return "insufficient", "引文的上限、下限或近似条件未保留"
    if bool(NEG.search(c)) != bool(NEG.search(p)) and NEG.sub("", c).split() == NEG.sub("", p).split():
        return "conflict", "否定范围发生变化"
    return "", ""


@lru_cache(maxsize=1)
def nli():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    root = CACHE / "models" / NAME
    tok = AutoTokenizer.from_pretrained(str(root), local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(root), use_safetensors=True, trust_remote_code=False, local_files_only=True
    )
    if model.config.id2label[1] != "entailment":
        raise ValueError("Unexpected NLI label map")
    return tok, model.to("cuda" if torch.cuda.is_available() else "cpu").eval()


def predict(pairs):
    if not pairs:
        return []
    import torch

    from .ranking import gpu

    results = []
    with gpu, torch.inference_mode():
        tok, model = nli()
        for start in range(0, len(pairs), 8):
            part = pairs[start : start + 8]
            inputs = tok(
                [canonical(p) for p, c in part],
                [canonical(c) for p, c in part],
                return_tensors="pt",
                padding=True,
                truncation="only_first",
                max_length=512,
            )
            logits = model(**inputs.to(model.device)).logits
            results.extend(logits.float().softmax(dim=-1).cpu().tolist())
    return results


def verdict(premise, claim, scores):
    status, reason = guard(premise, claim)
    if status:
        return status, reason
    if scores[0] >= 0.82:
        return "conflict", "独立蕴涵模型提示可能矛盾，需对照条件"
    if scores[1] < 0.65:
        return "insufficient", "原文可查，但语义支持未达到阈值"
    return "supported", "语义支持检查及数值、设备、限定词检查通过"
