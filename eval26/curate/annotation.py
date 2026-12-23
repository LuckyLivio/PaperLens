"""Compile independent source-first notes into references, prompts and PDF locators."""

import re
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache

import pymupdf

from general_eval.metrics import NEGATION, has, norm

from .extract import normalize
from .sources import CACHE, GROUPS, require, sha

KINDS = {"fact", "survey", "comparison", "conflict", "unanswerable", "numeric"}
UNITS = {
    "_": [],
    "percentage points": [
        "percentage point",
        "pp",
        "p.p.",
        "percentage-point",
        "percentage-points",
    ],
    "%": ["percent", "per cent"],
    "points": ["point", "pts"],
    "x": ["×", "times", "fold"],
    "s": ["seconds", "second", "sec"],
    "ms": ["milliseconds", "millisecond"],
    "GB": ["gigabytes", "gigabyte"],
    "dB": ["decibels", "decibel"],
    "samples": ["sample", "examples", "instances"],
    "parameters": ["parameter"],
    "items": ["item"],
    "users": ["user"],
    "events": ["event"],
    "entities": ["entity"],
    "sentences": ["sentence"],
    "tokens": ["token"],
}
SOURCE_NUMBER = re.compile(r"^[-+−]?\d+(?:,\d{3})*(?:\.\d+)?%?$")


def operand(source):
    require(SOURCE_NUMBER.fullmatch(source), ("Non-numeric operand", source))
    return Decimal(source.replace(",", "").replace("−", "-").rstrip("%"))


def calc(op, values):
    require(2 <= len(values) and (len(values) == 2 or op == "mean"), (op, values))
    a, b = values[:2]
    return {
        "subtract": lambda: a - b,
        "add": lambda: a + b,
        "multiply": lambda: a * b,
        "divide": lambda: a / b,
        "relative_change": lambda: 100 * (a - b) / b,
        "percentage": lambda: 100 * a / b,
        "mean": lambda: sum(values) / len(values),
    }[op]()


def calculation(fields, refs):
    action, digits, unit, condition = fields
    op, *numbers = action[1:].strip().split()
    indices = list(map(int, numbers))
    require(
        all(0 <= i < len(refs) for i in indices) and len(set(indices)) == len(indices),
        action,
    )
    values = [operand(refs[i]["answer"]) for i in indices]
    require(
        unit in UNITS and condition and digits.isdigit() and int(digits) <= 6, fields
    )
    quantum = Decimal(1).scaleb(-int(digits))
    result = calc(op, values).quantize(quantum, rounding=ROUND_HALF_UP)
    require(result not in values, ("Answer duplicates an operand", fields, values))
    require(
        (op not in {"relative_change", "percentage"} or unit == "%")
        and (op != "divide" or unit == "x"),
        fields,
    )
    return {
        "op": op,
        "refs": indices,
        "operands": [str(v) for v in values],
        "result": str(result),
        "precision": int(digits),
        "atol": str(quantum / 2),
        "unit": unit if unit != "_" else "",
        "unit_aliases": UNITS[unit],
        "condition": condition,
    }


@lru_cache(maxsize=16)
def words(pid, page):
    with pymupdf.open(CACHE / (pid + ".pdf")) as doc:
        return doc[page - 1].get_text("words")


def cell(fields, paper, block, spans, anchor, pos):
    meta, row, column = fields
    number, context, ids = meta[1:].split(":")
    idx = [int(k) for k in ids.split(",")]
    context = sorted(set([int(i) for i in context.split(",")] + [block]))
    page = paper["blocks"][block]["page"]
    others = [paper["blocks"][k] for k in context]
    require(all(o["page"] == page for o in others), ("Wrong table page", fields))
    require(
        any(
            re.search(
                r"\bTable\s+" + re.escape(number) + r"(?!\d)", o["text"], re.IGNORECASE
            )
            for o in others
        ),
        ("Caption not found", number, context),
    )
    require(len(idx) >= 3 and len(set(idx)) == len(idx) and row and column, fields)
    raw = words(paper["id"], page)
    picked = [raw[i] for i in idx]
    label, value, heading = picked[:3]
    token = normalize(value[4])
    require(anchor in token, ("Wrong cell token", anchor, token, fields))
    require(
        abs(label[1] - value[1]) < 6 and heading[1] < value[1],
        ("Check cell geometry", fields),
    )
    fragment = next(s for s in spans[block] if s["start"] <= pos < s["end"])
    require(
        value[5] == fragment["raw_block"], ("Wrong raw block", value, fragment, fields)
    )

    # Confirm the chosen textual occurrence matches the physical cell even
    # when identical numbers occur repeatedly in the same PDF text block.
    def count(text):
        return len(list(matches(text, anchor)))

    earlier = sum(
        count(b["text"][s["start"] : s["end"]])
        for i, b in enumerate(paper["blocks"][:block])
        if b["page"] == page
        for s in spans[i]
        if s["raw_block"] == value[5]
    )
    earlier += count(paper["blocks"][block]["text"][fragment["start"] : pos])
    same_before = sum(count(normalize(w[4])) for w in raw[: idx[1]] if w[5] == value[5])
    require(earlier == same_before, ("Wrong occurrence", earlier, same_before, fields))
    raw_context = {s["raw_block"] for k in context for s in spans[k]}
    require(
        all(w[5] in raw_context for w in picked), ("Missing row/column context", fields)
    )
    return {
        "table": int(number),
        "row": row,
        "column": column,
        "context_blocks": context,
        "word_indices": idx,
        "table_words_xy": [[w[4], round(w[0], 3), round(w[1], 3)] for w in picked],
        "cell_bbox": [round(v, 3) for v in value[:4]],
    }


def matches(text, anchor):
    return re.finditer(r"(?<!\w)" + re.escape(anchor) + r"(?!\w|\.\d|%)", text)


def bounds(text, pos, end):
    """Select whole surrounding sentence(s), allowing a preceding definition."""
    boundaries = [
        m.start()
        for m in re.finditer(r"(?<=[.!?]) (?=[A-Z0-9])", text)
        if not text[: m.start()].endswith(
            ("Fig.", "Eq.", "App.", "Tab.", "Sec.", "e.g.", "i.e.")
        )
    ]
    left = [i + 1 for i in boundaries if i < pos]
    start = left[-1] if left else 0
    stop = next((i for i in boundaries if i >= end), len(text))
    if start and (
        text[start:].startswith(
            (
                "It ",
                "Its ",
                "They ",
                "Such ",
                "Thus",
                "This ",
                "These ",
                "That ",
                "Our ",
                "We ",
                "The latter",
            )
        )
        or stop - start < 75
    ):
        start = left[-2] if len(left) >= 2 else 0
    return start, stop


def reference(q, fields, sources):
    ident, values, atom, *spec = fields
    pos = re.fullmatch(r"([abc])(\d+)(?:@(\d+))?", ident)
    require(pos, ident)
    letter, number, ordinal = pos.groups()
    pid = q["paper_ids"]["abc".index(letter)]
    paper, spans = sources[pid]
    block = int(number)
    card = paper["blocks"][block]
    text = card["text"]
    anchor, *aliases = [s.strip() for s in values.split(";")]
    phrases = [anchor, *aliases]
    require(
        all(phrases) and atom and len(phrases) == len(set(map(norm, phrases))),
        ("Aliases", ident, phrases),
    )
    require(
        not any(has(norm(q["topic"]), s) for s in phrases),
        ("Target in prompt", ident, phrases),
    )
    require(
        any(has(norm(atom), s) for s in phrases),
        ("Missing target in atom", ident, atom, phrases),
    )
    found = list(matches(text, anchor))
    require(
        found and (ordinal or len(found) == 1),
        ("Ambiguous or absent anchor", ident, anchor, text),
    )
    at, end = found[int(ordinal or 1) - 1].span()
    start, stop = bounds(text, at, end)
    extra = {}
    if spec and spec[0].startswith("T"):
        extra = cell(spec, paper, block, spans, anchor, at)
        start, stop = 0, len(text)
    elif spec:
        # Retain the full main block and explicitly disclose supporting context.
        require(len(spec) == 1 and spec[0].startswith("C"), spec)
        start, stop = 0, len(text)
        context = [int(v) for v in spec[0][1:].split(",")]
        require(all(0 <= v < len(paper["blocks"]) for v in context), spec)
        extra = {"context_blocks": sorted(set(context + [block]))}
    quote = text[start:stop]
    require(
        anchor in quote and has(norm(quote), anchor),
        ("Unmatchable source anchor", ident, quote),
    )
    boxes = [s["bbox"] for s in spans[block] if s["start"] < stop and s["end"] > start]
    require(boxes, ("Empty coordinate list", ident))
    ref = {
        "paper_id": pid,
        "quote": quote,
        "answer": anchor,
        "aliases": aliases,
        "page": card["page"],
        "kind": "text",
        "atom": atom,
    }
    loc = dict(
        id=q["id"],
        ref=len(q["refs"]),
        paper_id=pid,
        page=card["page"],
        block=block,
        pdf_page=card["page"],
        part=card["part"],
        quote_start=start,
        quote_end=stop,
        start=at,
        end=end,
        quote_sha256=sha(quote.encode()),
        source_boxes=boxes,
        **extra,
    )
    return ref, loc


def check_question(q, locs):
    qid, kind, skills = q["id"], q["kind"], set(q["skills"])
    refs = q["refs"]
    ids = {r["paper_id"] for r in refs}
    require(
        kind in KINDS and q["topic"] and q["rubric"][0] and len(q["topic"]) <= 700, qid
    )
    require(
        (kind == "unanswerable") == (not refs), ("Expected reference or refusal", qid)
    )
    require(len(refs) >= 2 or not refs, qid)
    require((kind == "numeric") == bool(q["calculations"]), ("Missing arithmetic", qid))
    require((len(ids) == 1) == ("single" in skills), ("Single paper", qid))
    require(
        ("table" in skills) == any("table" in x for x in locs), ("Table group", qid)
    )
    n_tables = len({(x["paper_id"], x["table"]) for x in locs if "table" in x})
    require(("cross_table" in skills) == (n_tables >= 2), ("Cross table", qid))
    if "lookup" in skills:
        require(
            all("table" in x for x in locs) and not q["calculations"], ("Lookup", qid)
        )
    if kind == "survey":
        require(len(ids) == 3 and len(refs) >= 5, ("Survey scope", qid))
    if kind == "comparison":
        require(len(ids) >= 2 and len(refs) >= 3, ("Comparison scope", qid))
    if kind == "conflict":
        require(
            any(NEGATION.search(norm(r["atom"])) for r in refs),
            ("No explicit correction", qid),
        )
    if kind == "unanswerable":
        require(q.get("absence_check"), ("Missing absence check", qid))
    for i, r in enumerate(refs):
        for j, other in enumerate(refs):
            if i == j:
                continue
            require(
                not any(
                    has(norm(other["atom"]), t) for t in [r["answer"], *r["aliases"]]
                ),
                ("Anchor also in other atom", qid, i, j, r["answer"], other["atom"]),
            )


def absence_check(q, fields, sources):
    """Run a narrow full-text check in addition to the case-specific evidence review."""
    absent, note, condition = fields
    phrase = absent[2:].strip()
    mode, *terms = condition.split(";")
    require(phrase and note and q["kind"] == "unanswerable", fields)
    require(mode in {"none", "disjoint"} and len(terms) >= 2 and all(terms), condition)
    documents = [
        norm(" ".join(b["text"] for b in sources[pid][0]["blocks"]))
        for pid in q["paper_ids"]
    ]
    require(
        all(not has(doc, phrase) for doc in documents), "Unexpected primary search hit"
    )
    hits = [{term for term in terms if has(doc, term)} for doc in documents]
    if mode == "none":
        require(not any(hits), "Unexpected alternate search hit")
    else:
        require(
            all(len(hit) <= 1 for hit in hits) and set.union(*hits) == set(terms),
            "Systems do not occur exclusively in distinct sources",
        )
    return {"phrase": phrase, "note": note, "mode": mode, "terms": terms}


def compile_notes(text, sources):
    group = None
    qs, locators, locs = [], [], []

    def finish():
        if qs:
            check_question(qs[-1], locs)

    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        try:
            if line.startswith("# "):
                group = line[2:]
                require(group in GROUPS, group)
                continue
            fields = [s.strip() for s in line.split("|")]
            if line.startswith("? "):
                finish()
                locs = []
                tags, prompt, criterion = fields
                _, kind, *skills = tags.split()
                domain, ids = GROUPS[group]
                q = {
                    "id": f"held26-{len(qs) + 1:03d}",
                    "topic": prompt,
                    "paper_ids": ids.split(),
                    "cluster": group,
                    "domain": domain,
                    "kind": kind,
                    "skills": skills,
                    "rubric": [criterion],
                    "refs": [],
                    "calculations": [],
                }
                qs.append(q)
            elif line.startswith("= "):
                q["calculations"].append(calculation(fields, q["refs"]))
            elif line.startswith("! "):
                q["absence_check"] = absence_check(q, fields, sources)
            else:
                ref, loc = reference(q, fields, sources)
                q["refs"].append(ref)
                locs.append(loc)
                locators.append(loc)
        except Exception as exc:
            raise ValueError((group, n, raw, exc)) from exc
    finish()
    unique = defaultdict(list)
    for loc in locators:
        unique[loc["paper_id"], loc["page"], loc["block"], loc["start"]].append(
            loc["id"]
        )
    dupes = [k for k, v in unique.items() if len(v) > 1]
    require(not dupes, ("Repeated source anchor", dupes))
    return qs, locators
