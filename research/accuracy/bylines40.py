"""Map author mentions to a study using its own first-page citation."""

from __future__ import annotations

import re
import unicodedata

CITATION = re.compile(
    r"^(?:Citation|How to cite this (?:article|paper)|Cite this (?:article|paper) as)"
    r"\s*:\s*(.{2,220}?)\s+\((\d{4})\)\.?\s+(.+)$",
    re.IGNORECASE,
)
AUTHOR = re.compile(r"([^\W\d_]+(?:[’' -][^\W\d_]+){0,4}) ((?:[A-Z]\.?){1,5})")


def _normalized(text):
    text = unicodedata.normalize("NFKC", text)
    return " ".join(re.sub("\u00ad\\s*", "", text).split())


def _tokens(text):
    return re.findall(r"[^\W_]+", _normalized(text).casefold())


def _identity(paper):
    """Accept only complete lists and the full title of the same document."""
    title = _tokens(paper.get("title") or "")
    if len(title) < 4 or sum(map(len, title)) < 18:
        return None
    result = set()
    for block in paper.get("blocks", []):
        if block.get("page") != 1 or block.get("kind") != "text":
            continue
        citation = CITATION.fullmatch(_normalized(block["text"]))
        if not citation or _tokens(citation[3])[: len(title)] != title:
            continue
        if paper.get("year") and str(paper["year"]) != citation[2]:
            continue
        authors = []
        for name in citation[1].split(","):
            match = AUTHOR.fullmatch(name.strip())
            if not match or re.search(r"\bet al\b", name, re.IGNORECASE):
                return None
            authors.append(match[1])
        result.add((tuple(authors), citation[2]))
    return result.pop() if len(result) == 1 else None


def labels(topic, papers):
    """Ambiguous surnames keep all candidate papers. No change to retrieval scope."""
    aliases = {}
    for p in papers:
        identity = _identity(p)
        if not identity:
            continue
        names, year = identity
        if any(
            re.search(
                rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", topic, re.IGNORECASE
            )
            for name in names
        ):
            who = "sole author" if len(names) == 1 else "authors"
            aliases[p["id"]] = f"{year}, {who}: {', '.join(names)}"
    return aliases


PLAN = """
Use the listed authors to resolve study references in the question. Plan facets for requested information only. Unless the user asks about authorship itself, a name identifies the paper and needs no separate lookup. Do not assign an author check to another study. Preserve single-author and multi-author attributions."""
ANSWER = """
Author labels identify studies only. Preserve the attribution in the heading. Never add coauthors or 'et al.' to a sole author. Do not discuss authorship unless the question asks about it. Support each finding with that study's own source blocks."""
