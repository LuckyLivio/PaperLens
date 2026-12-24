"""Address table entries before any calculation. Ranking uses the question, never a gold answer."""

from __future__ import annotations

import itertools
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log

from .arithmetic import Unavailable, decimal, mentioned_units, unit
from .retrieval import TABLE_REF
from .runtime import clean
from .sources import header

_TERM = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?%?|[↑↓≤≥]", re.IGNORECASE)
_COMMON = {
    "a",
    "an",
    "the",
    "if",
    "i",
    "we",
    "in",
    "for",
    "as",
    "by",
    "of",
    "on",
    "per",
    "to",
    "with",
    "from",
    "all",
    "any",
    "each",
    "have",
    "how",
    "what",
    "are",
    "also",
    "base",
    "two",
    "both",
    "across",
    "after",
    "before",
    "between",
    "reported",
    "versus",
    "compare",
    "condition",
    "model",
    "dataset",
    "paper",
    "data",
    "values",
    "value",
    "time",
    "number",
    "table",
    "measure",
    "when",
    "under",
    "using",
    "row",
    "which",
    "where",
    "about",
    "and",
    "or",
    "at",
    "page",
    "this",
    "that",
    "our",
    "their",
    "percent",
    "change",
    "calculate",
    "given",
    "following",
    "format",
    "over",
    "difference",
    "compute",
    "results",
    "respectively",
    "its",
    "include",
    "give",
    "report",
    "these",
    "study",
    "metric",
    "set",
}


def sequence(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    tokens = _TERM.findall(text)
    # Split compound alphanumeric names, retaining the full token too.
    return [t for t in tokens if t not in _COMMON]


def factors(text):
    t = sequence(text)
    out = set(t)
    out.update(" ".join(pair) for pair in itertools.pairwise(t))
    out.update(
        "".join(pair)
        for pair in itertools.pairwise(t)
        if all(re.search(r"[a-z]", p) for p in pair)
    )
    out.update(
        w for token in t for w in re.findall(r"[a-z]+|[0-9]+", token) if len(w) > 1
    )
    for token in t:
        if token.endswith("%"):
            out.add(token[:-1])
            try:
                out.add(str(decimal(token[:-1]) / 100))
            except Unavailable:
                pass
    return out


def _surface(value):
    return " ".join(str(value).split())


def printed(cell):
    value = _surface(cell.get("display_value", cell["value"]))
    u = cell.get("unit", "")
    return value + (" " + u if u and u not in value else "")


def _row_key(view, c):
    return view["table_id"], c["r"]


def _partial_matches(text):
    return {n for n in TABLE_REF.findall(text.casefold())}


def _num(cell):
    try:
        return decimal(cell["number_text"])
    except (KeyError, Unavailable):
        return None


@dataclass
class Entry:
    view: dict
    cell: dict
    score: float
    context: list

    @property
    def id(self):
        return self.cell["cell_id"]

    @property
    def paper(self):
        return self.view["paper_id"]


def ranking(topic, papers, rows, *, hints=(), preferred=(), mode="units"):
    """Score captions, rows, columns and adjacent controls with the same document-level IDF."""
    names = {p["id"]: p["title"] for p in papers}
    target = factors(" ".join([topic, *hints]))
    refs = _partial_matches(topic)
    requested = mentioned_units(" ".join([topic, *hints]))
    panel, labels, headers, neighbors = {}, {}, {}, defaultdict(list)
    possible = []
    freq = Counter()
    value_matches = {}
    for view in rows:
        gid = view.get("table_id")
        if not gid:
            continue
        panel.setdefault(gid, factors(header(view)))
        for c in view["observations"]:
            if _num(c) is None:
                continue
            neighbors[_row_key(view, c)].append(c)
            value_matches[c["cell_id"]] = bool(factors(c["value"]) & target)
            r = labels.setdefault((gid, c["row"]), factors(c["row"]))
            col = headers.setdefault((gid, c["column"]), factors(c["column"]))
            possible.append((view, c, r, col))
            freq.update(target & (r | col | panel[gid]))
    if not possible:
        return []
    n = len(possible)
    weights = {t: 1 + log((n + 1) / (freq[t] + 1)) for t in target}

    def utility(terms):
        return sum(weights[w] for w in sorted(target & terms))

    study = {pid: utility(factors(title)) for pid, title in names.items()}
    preferred = set(preferred)
    out = []
    for view, c, r, col in possible:
        gid = view["table_id"]
        row = neighbors[_row_key(view, c)]
        controls = [x for x in row if x != c and value_matches[x["cell_id"]]]
        hits = utility(r | col)
        direct = utility((r | col) & panel[gid])
        scope = utility(panel[gid])
        relevance = (
            hits
            + (
                (0.22 * direct + 0.62 * scope)
                if mode == "initial"
                else 0.68 * (scope - direct)
            )
            + 0.12 * study[view["paper_id"]]
            + (5 if str(view["table_number"]).casefold() in refs else 0)
            + (2.5 if view["id"] in preferred else 0)
        )
        if mode == "units" and c.get("unit") and unit(c["unit"]) in requested:
            relevance += 7.0
        # A matching parameter in the same row is evidence about its setting, not a target value.
        relevance += min(5.0, 1.65 * len(controls))
        out.append(Entry(view, c, relevance, controls))
    return sorted(out, key=lambda entry: (-entry.score, entry.id))


def select(entries, limit=128):
    """Keep strong entry matches, with a reserve for other relevant tables and papers."""
    if not entries:
        return []
    by_grid = defaultdict(list)
    by_paper = defaultdict(list)
    for entry in entries:
        by_grid[entry.view["table_id"]].append(entry)
        by_paper[entry.paper].append(entry)
    chosen = {}

    def take(items, n):
        for x in items[:n]:
            if len(chosen) < limit:
                chosen[x.id] = x

    take(entries, max(1, limit // 2))
    for group in list(by_paper.values())[:6]:
        take(group, min(10, limit // 8))
    for group in list(by_grid.values())[:12]:
        take(group, 5)
    take(entries, limit)
    return list(chosen.values())


def display(entries, papers):
    """Expose a stable, local V number and its physical row and column, never user metadata IDs."""
    title = {p["id"]: clean(p["title"], 200) for p in papers}
    groups = defaultdict(list)
    for e in entries:
        groups[e.view["table_id"]].append(e)
    book = {}
    parts = []
    for group in groups.values():
        v = group[0].view
        chunk = [
            f"Study: {title[v['paper_id']]}",
            f"Page {v['page']}. {clean(header(v), 700)}",
        ]
        if v.get("notes"):
            chunk.append("Note: " + clean(v["notes"], 300))
        by_row = defaultdict(list)
        for x in sorted(group, key=lambda z: (z.cell["r"], z.cell["c"])):
            by_row[x.cell["r"]].append(x)
        for row in by_row.values():
            entries_in_row = {x.id for x in row}
            controls = {
                c["cell_id"]: c
                for x in row
                for c in x.context
                if c["cell_id"] not in entries_in_row
            }
            detail = ", ".join(
                f"{clean(x['column'], 64)}={clean(printed(x), 54)}"
                for x in list(controls.values())[:4]
            )
            label = clean(row[0].cell["row"], 220) + (f" ({detail})" if detail else "")
            cells = []
            for x in row:
                code = f"V{len(book) + 1}"
                book[code] = x
                row_label = (
                    clean(x.cell["row"], 160) + " / "
                    if x.cell["row"] != row[0].cell["row"]
                    else ""
                )
                cells.append(
                    f"{row_label}{clean(x.cell['column'], 200)} [{code}] {clean(printed(x.cell), 65)}"
                )
            chunk.append(f"Row {label}: " + " | ".join(cells))
        parts.append("\n".join(chunk))
    return "\n\n".join(parts), book
