"""Select complete PDF quotations and preserve their enclosing text blocks as evidence."""

import re

from .checks import FACETS, relevant, words


def split_sentences(text):
    return [
        x.strip()
        for x in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
        if len(x.strip()) >= 42 and re.search(r"[.!?](?:\d{1,2})?$", x.strip())
    ]


def eligible(e):
    text = e["text"]
    # Bibliography entries are not experimental claims of the citing paper.
    return e["kind"] == "text" and not re.search(
        r"\.\s+(?:19|20)\d\d[a-z]?\.\s+|\bIn Proceedings of\b|\bdoi:\s*10\.|arXiv preprint arXiv:", text
    )


def passages(topic, ranked, k):
    pool = [r for r in ranked if eligible(r)]
    selected = pool[:k]
    # Preserve the opening summary if it explicitly mentions the research goal.
    intro = next(
        (
            r
            for r in pool
            if r["page"] == 1
            and len(r["text"]) > 200
            and relevant(topic, r)
            and re.search(r"\b(we|our|introduce|propose)\b", r["text"], re.I)
        ),
        None,
    )
    if intro and intro not in selected:
        selected = selected[: k - 1] + [intro]
    tables = [e for e in ranked if e["kind"] == "table"]
    if tables:
        selected = selected[: k - 1] + tables[:1]
    return selected


CATEGORIES = {
    "方法": r"\b(?:propos\w*|approach|architectur\w*|introduce|method|framework|encoder|embed\w*|model|training|pretrain\w*)\b",
    "实验结果": FACETS["result"] + r"|state-of-the-art|\d[×%]",
    "局限": r"\b(?:limitation\w*|drawbacks?|cannot|require\w*|expensive|bottleneck|fail\w*|suffer\w*)\b",
    "实验条件": FACETS["dataset"],
}


def select_quotes(topic, rows):
    phrases = []
    for i, row in enumerate(rows):
        if not eligible(row):
            continue
        for line in split_sentences(row["text"]):
            if len(line) > 570 or not line[:1].isupper() or len(words(line)) < 6:
                continue
            if re.match(r"^(?:\S+\s+){0,2}\S+,\s+(?:it|they|he|she|these|this)\b", line, re.I):
                continue
            overlap = len(words(topic) & words(line))
            credit = 3 if re.search(r"\b(we|our)\b", line, re.I) else 0
            intent = words(topic) - {"model", "models", "language", "text"}
            matches = {w[:6] for w in words(line)} & {w[:6] for w in intent}
            score = (
                credit + min(4, len(matches)) + min(3, overlap) + (2 if row["page"] == 1 else 0) - i * 0.12
            )
            if line.startswith(("It ", "They ", "This ", "These ", "Such ", "However,")):
                score -= 1
            phrases.append((score, line, row["id"]))
    chosen = {}
    for name, pattern in CATEGORIES.items():

        def bonus(line):
            if name == "方法":
                process = bool(re.search(r"\b(?:how|procedure|process|strategy)\b", topic, re.I))
                step = bool(
                    re.search(r"\b(?:by|using|instead|train|leverages?|trained on|we use)\b", line, re.I)
                )
                return 6 * (process and step) + 4 * bool(
                    re.search(r"\b(?:introduce|propose|release|present|train|learned)\b", line, re.I)
                )
            if name == "实验结果":
                return 4 * bool(re.search(r"\d[%×]|\d+\.\d+%", line))
            return 0

        candidates = [
            (score + bonus(text), text, eid)
            for score, text, eid in phrases
            if re.search(pattern, text, re.I)
            and text not in chosen
            and (name != "实验结果" or re.search(r"outperform|\d[%×]|\d+\.\d+", text, re.I))
            and not (
                name == "实验结果"
                and re.search(r"\b(?:Section|Figure|Table) \d+\.\d+", text)
                and "%" not in text
            )
        ]
        if candidates:
            _, text, eid = max(candidates)
            chosen[text] = dict(text=text, eid=eid, facet=name)
    if not chosen and phrases:
        _, line, eid = max(phrases)
        chosen[line] = dict(text=line, eid=eid, facet="原文")
    return list(chosen.values())[:3]


def comparison_text(papers, claims):
    """Compare coverage of specific experimental settings, without inferring a common protocol."""
    if len(papers) < 2:
        return ""
    groups = {}
    for i, p in enumerate(papers, 1):
        selected = [c for c in claims if c["paper_id"] == p["id"] and c["status"] == "supported"]
        for claim in selected:
            for term in re.findall(
                r"\b(?:[A-Z][A-Za-z0-9-]{1,25}[A-Z][a-zA-Z0-9-]*|[A-Z]+[0-9]+)\b", claim["text"]
            ):
                groups.setdefault(term, set()).add(i)
    shared = sorted(t for t, idx in groups.items() if len(idx) > 1)
    distinct = {i: sorted(t for t, idx in groups.items() if idx == {i}) for i in range(1, len(papers) + 1)}
    notes = ["共同出现的术语为 " + "、".join(shared[:4]) + "。"] if shared else []
    unique = [f"第 {i} 篇的 " + "、".join(ts[:3]) for i, ts in distinct.items() if ts]
    if len(unique) > 1:
        notes += ["仅在各自引文中出现的术语包括" + "，".join(unique[:4]) + "。"]
    return "".join(notes)
