"""One fixed, bounded development ablation for explicit evidence of a requested fact type."""

import re

TOKEN = re.compile(r"[a-z]+(?:[-'][a-z]+)*|\d+(?:[.,]\d+)*(?:%|[kmb])?", re.I)
STOP = set(("what which how why when where who whose many much number size amount total type types kind kinds "
            "are is be been being was were the an a this that these those of for in into on at to from over with "
            "by across and or as than do does did their there it its they them we our paper authors used using "
            "method study system steps stages procedure process between differ difference compared comparison "
            "explain reasons reason defined describe respectively").split())
REQUEST = {
    "quantity": re.compile(r"\b(how (many|much|large|long|often)|number of|size of|amount of|percentage|proportion)\b", re.I),
    "definition": re.compile(r"\b(types?|kinds?|definition|defined|meaning|stands? for)\b|\bwhat (?:is|are) (?:\w+ed)\b", re.I),
    "reason": re.compile(r"\b(why|reasons?|rationale|causes?)\b", re.I),
    "process": re.compile(r"\b(steps?|stages?|procedures?|how (?:does|do|is|are|did|was|were))\b", re.I),
    "comparison": re.compile(r"\b(compar\w*|differ\w*|versus|better|worse|higher|lower)\b", re.I),
}
SUPPORT = {
    "definition": re.compile(r"\b(?:refers? to|defined as|consists? of|are called|denotes?|classified (?:as|into)|represents?)\b", re.I),
    "reason": re.compile(r"\b(?:because|since|owing to|due to|leads? to|causes?|results? (?:from|in)|therefore)\b", re.I),
    "process": re.compile(r"(?:^\s*(?:[•▪]|\d+[.)])\s|\b(?:first|then|subsequently|followed by|finally)\b)", re.I),
    "comparison": re.compile(r"\b(?:whereas|compared (?:with|to)|outperforms?|higher than|lower than|in contrast|unlike)\b", re.I),
}


def _stem(word):
    word = word.casefold()
    return word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith("ss") else word


def coverage_bonus(query, text):
    requested = {kind for kind, pattern in REQUEST.items() if pattern.search(query)}
    topics = {_stem(w) for w in TOKEN.findall(query) if w.isalpha() and len(w) >= 3 and w.lower() not in STOP}
    if not requested or not topics:
        return 0.0
    supported = set()
    for sentence in re.split(r"(?<=[.!?;])\s+|\n+", text):
        # A citation or figure number is insufficient evidence of a measured quantity.
        clean = re.sub(r"\[[\d,\s–-]+\]|\b(?:fig(?:ure)?|eq(?:uation)?|table|section)\.?\s*\d+(?:\.\d+)*",
                       " ", sentence, flags=re.I)
        tokens = [_stem(w) for w in TOKEN.findall(clean)]
        if topics.isdisjoint(tokens):
            continue
        for kind in requested - {"quantity"}:
            if SUPPORT[kind].search(clean):
                supported.add(kind)
        if "quantity" in requested:
            for i, token in enumerate(tokens):
                if token[0].isdigit() and not topics.isdisjoint(tokens[max(0, i-3):i+4]):
                    supported.add("quantity")
                    break
    return .75 * len(supported) / len(requested)
