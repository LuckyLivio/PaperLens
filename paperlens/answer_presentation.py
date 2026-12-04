"""Extract short, attributable reading aids from the returned ranking only."""

from collections import Counter
from dataclasses import dataclass
import math
import re
import unicodedata


VERSION = "extract-v2"
INSTRUCTION = ("Select excerpts that explicitly answer the reader's question, including any requested "
               "quantities, relationships or list items. An introduction to the topic is insufficient.")
MAX_PASSAGES = 8
MAX_SCORED = 24
STOP = set("a an the is was are were be been being do does did how what why which who where when and or for "
           "of on from in into to at by with as that this it its their they them use used using than "
           "during paper authors there many much main".split())
COUNTS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
COUNT_REQUEST = re.compile(r"\b(two|three|four|five|six|[2-6])\s+(?:(?:main|key|different|distinct)\s+)?"
                           r"(?:components?|steps?|stages?|types?|tasks?|reasons?|conditions?|parts?|methods?)\b", re.I)
QUANTITY = re.compile(r"\b(?:how (?:many|much|long)|what (?:fraction|percentage|proportion|size|number))\b", re.I)
NUMBER = re.compile(r"(?<![\w-])\d[\d,.]*\s*(?:%|[KMB]\b)?|\b(?:one|two|three|four|five|six|million|billion)\b", re.I)
QUALIFIER = re.compile(r"^(?:However,? (?:this|these|we only)|This (?:only|assumes|requires)|"
                       r"(?:Only|Except) (?:if|when|for)|provided that|unless)\b", re.I)
MARKER = re.compile(r"^\s*(?:[•●▪‣*–-]\s+|\(?\d+[.)]\s+)")
ABBREVIATION = re.compile(r"\b(?:figs?|eqs?|sec|al|vs|dr|mr|no|tab|approx|e\.g|i\.e)\.$", re.I)
LIMITED_SCOPE = re.compile(r"\b(?:if|unless|except|only|when|without|not|never)\b", re.I)


def _words(text):
    def stem(word):
        if len(word) > 5 and word.endswith("ies"):
            return word[:-3] + "y"
        if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            return word[:-1]
        return word
    return {stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP}


def _sentences(text):
    """Keep original code-point offsets. Newlines within a prose sentence are soft wraps."""
    start = 0
    # A PDF text layer can concatenate the next block immediately after a
    # citation and sentence terminator. Keep the exact period on the quote.
    pattern = r'(?<=[.!?])\s+|(?<=\]\.)(?=[A-Z])|\n(?=\s*(?:[•●▪‣*–-]\s|\(?\d+[.)]\s))|\n\s*\n'
    for boundary in re.finditer(pattern, text):
        end = boundary.start()
        tail = text[max(start, end - 14):end]
        if (ABBREVIATION.search(tail) or re.search(r"\b[A-Z]\.$", tail)
                or re.fullmatch(r"\s*\(?\d+\.", text[start:end])):
            continue
        if end > start:
            yield start, end
        start = boundary.end()
    if text[start:].strip():
        yield start, len(text)


def _key(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _locations(hit, quote, start, block_text):
    sources = hit.get("sources") or []
    if len(sources) == 1:
        return sources
    parts = hit.get("original_parts") or [{"source": s, "text": block_text.get(s["block_id"], "")} for s in sources]
    normalized = [_key(p.get("text", "")) for p in parts]
    whole = "".join(normalized)
    needle = _key(quote)
    if not needle:
        return []
    # An assembly may be a slice of a larger block. Disambiguate repeated text
    # by its occurrence within the actual candidate when the full candidate aligns.
    candidate = _key(hit["text"])
    base = whole.find(candidate)
    pos = base + len(_key(hit["text"][:start])) if base >= 0 else whole.find(needle)
    if pos < 0 or not whole.startswith(needle, pos):
        return []
    if base < 0 and whole.find(needle, pos + 1) >= 0:
        return []
    locations, cursor = [], 0
    for part, value in zip(parts, normalized):
        end = cursor + len(value)
        source = part.get("source")
        if cursor < pos + len(needle) and end > pos:
            if not source:
                return []
            if source not in locations:
                locations.append(source)
        cursor = end
    return locations


def _count(question):
    match = COUNT_REQUEST.search(question)
    if match is None:
        return None
    value = match[1].lower()
    return COUNTS.get(value) or int(value)


def _enumeration(quote, count):
    """Only turn an explicit, short enumeration of the requested length into rows."""
    if not count:
        return []
    lines = quote.splitlines()
    if len(lines) > 1:
        if LIMITED_SCOPE.search(lines[0]):
            return []
        rows = []
        for line in lines:
            if MARKER.match(line):
                rows.append(MARKER.sub("", line).strip())
            elif rows:
                rows[-1] += "\n" + line
        if len(rows) == count:
            return rows
    # Inline numbered lists retain their original wording, including each
    # item's qualifiers. A condition on the whole list must stay in the answer.
    labels = list(re.finditer(r"(?:^|\s)\((\d+)\)\s*", quote))
    if (labels and [int(m[1]) for m in labels] == list(range(1, count + 1))
            and not LIMITED_SCOPE.search(quote[:labels[0].start()])):
        boundaries = [m.start() for m in labels[1:]] + [len(quote)]
        items = [quote[m.end():end].strip(" ;,") for m, end in zip(labels, boundaries)]
        if all(items):
            return items
    # Conservative cue: preserve conditions and negation in the displayed full quote.
    cues = list(re.finditer(r":\s+|\b(?:include|includes|are|consist of|consists of)\s+", quote, re.I))
    for cue in reversed(cues):
        tail = quote[cue.end():].rstrip(". ").strip()
        rows = [s.strip() for s in re.split(r",\s*(?:and\s+)?|;\s*(?:and\s+)?|\s+and\s+", tail) if s.strip()]
        if len(rows) == count and all(1 <= len(s.split()) <= 12 for s in rows) and not any(
            re.search(r"\b(?:except|unless|only if|not)\b", s, re.I) for s in rows
        ) and not LIMITED_SCOPE.search(quote[:cue.end()]):
            return rows
    return []


def _quantity(text):
    # Citation indices and figure/equation numbers are pointers, not quantities.
    body = re.sub(r"\[[\d,;\s–-]+\]|\b(?:fig(?:ure)?|table|eq(?:uation)?|sec(?:tion)?)\.?\s*\d+(?:\.\d+)*",
                  "", text, flags=re.I)
    return NUMBER.search(body)


@dataclass
class Span:
    rank: int
    hit: dict
    start: int
    end: int
    text: str
    words: set
    sources: list
    rows: list
    prior: float = 0.0
    score: float = 0.0


def _spans(hit, rank, count, compound, block_text):
    text = hit["text"]
    ranges = list(_sentences(text))
    for i, (a, b) in enumerate(ranges):
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        sentence = text[a:b]
        if not sentence:
            continue
        ends = [b]
        if i + 1 < len(ranges):
            next_a, next_b = ranges[i + 1]
            following = text[next_a:next_b].strip()
            if sentence.endswith(":") and MARKER.match(following):
                j = i + 1
                while j < len(ranges) and MARKER.match(text[slice(*ranges[j])]):
                    j += 1
                ends = [ranges[j - 1][1]]
            elif QUALIFIER.match(following):
                ends = [next_b]
            elif compound and not MARKER.match(following):
                ends.append(next_b)
        for end in ends:
            quote = text[a:end].rstrip()
            words = _words(quote)
            if len(words) < 4 or len(quote) > 940 or quote.endswith(":"):
                continue
            sources = _locations(hit, quote, a, block_text)
            if sources:
                yield Span(rank, hit, a, a + len(quote), quote, words, sources, _enumeration(quote, count))


def extract(query, hits, *, scorer=None, block_text=None):
    empty = {"version": VERSION, "status": "insufficient", "items": []}
    terms, count = _words(query), _count(query)
    if not terms:
        return empty
    compound = bool(re.search(r"\band\b", query, re.I))
    spans = [s for rank, hit in enumerate(hits[:MAX_PASSAGES], 1)
             for s in _spans(hit, rank, count, compound, block_text or {})]
    if not spans:
        return empty
    frequency = Counter(w for s in spans for w in s.words)
    weights = {w: 1 + math.log((len(spans) + 1) / (frequency[w] + 1)) for w in terms}
    numeric = bool(QUANTITY.search(query))
    for s in spans:
        match = sum(weights[w] for w in terms & s.words) / sum(weights.values())
        s.prior = (3.5 * match + 0.65 / math.sqrt(s.rank) + 1.9 * bool(s.rows)
                   + (0.9 if _quantity(s.text) else -1.6) * numeric
                   - .00065 * len(s.text))
    # Reserve at least one window per original hit. Fill the remaining slots by
    # lexical affinity. Subject to a fixed budget even on unusually long documents.
    ordered = sorted(spans, key=lambda s: -s.prior)
    seeds, ranks = [], set()
    for span in ordered:
        if span.rank not in ranks:
            seeds.append(span)
            ranks.add(span.rank)
    pool, seen = [], set()
    for span in [*seeds, *ordered]:
        key = " ".join(span.text.split()).casefold()
        if key not in seen:
            pool.append(span)
            seen.add(key)
        if len(pool) >= MAX_SCORED:
            break
    if scorer is not None:
        logits = scorer(query, [s.text for s in pool], INSTRUCTION)
        for s, logit in zip(pool, logits, strict=True):
            s.score = float(logit) + .55 * s.prior
        usable = [s for s in pool if s.score > 0 and (not numeric or _quantity(s.text))]
    else:
        for s in pool:
            s.score = s.prior
        usable = [s for s in pool if s.score >= 1.45 and terms & s.words and (not numeric or _quantity(s.text))]
    if not usable:
        return empty
    best = max(usable, key=lambda s: s.score)
    if count and not best.rows:
        # Keep the *whole* conditional sentence when the only obstacle to
        # displaying a list is its scope. A lead-in or incomplete list abstains.
        unscoped = LIMITED_SCOPE.sub("", best.text)
        if not _enumeration(unscoped, count):
            return empty
    chosen = [best]
    if compound and not best.rows:
        # A second, independently relevant excerpt must cover an explicit query
        # term missing from the first, and must not repeat the same sentence.
        missing = terms - best.words
        second = [s for s in usable if s.words & missing and s.score >= best.score - (2.0 if scorer else .65)
                  and s.words - best.words and len(s.words & best.words) < .65 * min(len(s.words), len(best.words))
                  and (s.hit is not best.hit or s.end <= best.start or s.start >= best.end)]
        if second:
            chosen.append(max(second, key=lambda s: s.score))
    items = [{"text": item, "quote": s.text, "rank": s.rank, "paragraph_id": s.hit["paragraph_id"],
              "start": s.start, "end": s.end, "sources": s.sources, "section_path": s.hit.get("section_path", [])}
             for s in chosen for item in (s.rows or [s.text])]
    return {"version": VERSION, "status": "extracts", "items": items}
