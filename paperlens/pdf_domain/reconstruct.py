"""Rebuild body-text candidates without changing the normalized MinerU document."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from copy import deepcopy
from functools import lru_cache
from math import ceil
import re
import unicodedata

from paperlens.parsing import COORDINATE_SPACE
from paperlens.parsing.document import bbox_in_view


MAX_INPUT_TOKENS = 512
MERGE_TARGET_TOKENS = 246
SHORT_FRAGMENT_TOKENS = 43
RULE_VERSION = "reading-body-v1"
SENTENCE_END = re.compile(r"""[.!?:;]['"’”»\])}]*$""")
HARD_WRAP = re.compile(r"(?<=[^\W\d_])-\s*\r?\n[ \t]*(?=[a-z])")
END_WORD_BREAK = re.compile(r"[^\W\d_]-$")
CONTINUATION = re.compile(r"(?:[,([]|\b(?:and|or|the|of|to|for|a|an|with|in))$", re.I)
LEADING_LIST_MARKER = re.compile(r"^(?:[-•▪]|(?:\d+|[a-z])[.)])\s+", re.I)
EXAMPLE_ROLE = re.compile(
    r"^(?:[-•▪]\s*)?(?:candidate|hypothesis|reference|example)(?:\s+\(?[a-z\d]+\)?)?\s*[:：.]",
    re.I,
)
REFERENCE_TITLE = re.compile(r"^(?:\d+(?:\.\d+)*[.)]?\s+)?(?:references?|bibliography|literature cited)\s*[:.]?$", re.I)
AUTHOR_HINT = re.compile(r"\b(?:university|research (?:center|centre|laboratory)|department of|institute of)\b|@[\w.-]+\.[A-Za-z]+", re.I)
PAGE_NUMBER = re.compile(r"^[-–—]?\s*(?:page\s+)?\d{1,5}\s*[-–—]?$", re.I)
SKIP_TYPES = {"header", "footer", "page_header", "page_footer", "page_number",
              "page_footnote", "ref_text", "author", "affiliation"}
BARRIERS = {"heading", "formula", "table", "image", "chart", "code", "list", "ref_text"}


def normalized_text(text):
    """Fix confirmed hard line wraps and remove invisible soft hyphens."""
    unwrapped = HARD_WRAP.sub("", unicodedata.normalize("NFKC", text).replace("\u00ad", ""))
    return " ".join(unwrapped.split())


def _box(source):
    if source.get("coordinate_space") != COORDINATE_SPACE or not isinstance(source.get("page_index"), int):
        return None
    return bbox_in_view(source.get("bbox"))


def _edge(box):
    if box is None:
        return None
    if box[1] <= .10:
        return "top"
    if box[3] >= .90:
        return "bottom"
    return None


def _original_parts(paragraph, blocks):
    sources = paragraph.get("sources", [])
    if not sources:
        return [{"block_id": None, "text": paragraph["text"], "source": None}]
    return [{
        "block_id": source["block_id"],
        "text": blocks.get(source["block_id"], {}).get("text", paragraph["text"] if len(sources) == 1 else ""),
        "source": deepcopy(source),
    } for source in sources]


def _overlap(a, b):
    if a["page_index"] != b["page_index"] or (x := _box(a)) is None or (y := _box(b)) is None:
        return 0.
    inter = max(0., min(x[2], y[2]) - max(x[0], y[0])) * max(0., min(x[3], y[3]) - max(x[1], y[1]))
    total = (x[2] - x[0]) * (x[3] - x[1]) + (y[2] - y[0]) * (y[3] - y[1]) - inter
    return inter / total


def _noise(paragraph, text, blocks, repeats):
    sources = paragraph["sources"]
    if not text:
        return "empty"
    if sources and all(blocks.get(s["block_id"], {}).get("type") in SKIP_TYPES for s in sources):
        return "non_body_block"
    if any(REFERENCE_TITLE.fullmatch(title.strip()) for title in paragraph["section_path"]):
        return "reference_section"
    if len(sources) != 1:
        return None
    source = sources[0]
    box = _box(source)
    if box is None:
        return None
    edge = _edge(box)
    if edge and PAGE_NUMBER.fullmatch(text):
        return "margin_page_number"
    if edge and len(repeats.get((edge, text.casefold()), ())) >= 2:
        return "repeated_margin_text"
    if (source["page_index"] == 0 and not paragraph["section_path"] and box[3] <= .30
            and abs((box[0] + box[2]) / 2 - .5) <= .13 and AUTHOR_HINT.search(text)
            and len(text.split()) <= 75):
        return "first_page_affiliation"
    return None


def _layout_link(left, right):
    a, b = _box(left), _box(right)
    if a is None or b is None:
        return None
    w1, w2 = a[2] - a[0], b[2] - b[0]
    horizontal_overlap = min(a[2], b[2]) - max(a[0], b[0])
    same_column = abs(a[0] - b[0]) <= .045 and horizontal_overlap >= .65 * min(w1, w2)
    delta = right["page_index"] - left["page_index"]
    if delta == 0 and same_column and a[1] < b[1] and -.008 <= b[1] - a[3] <= .032:
        return "join_same_column"
    if (delta == 0 and max(w1, w2) <= .55 and a[0] + .7 * min(w1, w2) < b[0]
            and a[2] <= b[0] + .025 and a[3] >= .79 and b[1] <= .29):
        return "join_next_column"
    reverses_columns = max(w1, w2) <= .55 and b[2] <= a[0] + .04
    if delta == 1 and (same_column or reverses_columns) and a[3] >= .84 and b[1] <= .22:
        return "join_next_page"
    return None


def _joined_text(left, right):
    if SENTENCE_END.search(left) or LEADING_LIST_MARKER.match(right) or EXAMPLE_ROLE.match(left) or EXAMPLE_ROLE.match(right):
        return None
    first_word = re.match(r"""^[“‘"'(]*([A-Za-z])""", right)
    if not first_word:
        return None
    if first_word[1].islower():
        if END_WORD_BREAK.search(left):
            return left[:-1] + right, "dehyphenate_block_boundary"
        return left + " " + right, None
    if CONTINUATION.search(left):
        return left + " " + right, None
    return None


def _merge(left, right, ordered_blocks, indices, count_tokens, max_tokens):
    if (left["section_id"] != right["section_id"] or left["section_path"] != right["section_path"]
            or not left["sources"] or not right["sources"]):
        return None
    a, b = left["sources"][-1], right["sources"][0]
    start, stop = indices.get(a["block_id"], -1), indices.get(b["block_id"], -1)
    if min(start, stop) < 0 or start >= stop:
        return None
    if ordered_blocks[start]["type"] != "text" or ordered_blocks[stop]["type"] != "text":
        return None
    if any(block["type"] in BARRIERS and block.get("source_type") != "equation_inline"
           for block in ordered_blocks[start + 1:stop]):
        return None
    link = _layout_link(a, b)
    joined = _joined_text(left["text"], right["text"])
    if not link or not joined:
        return None
    text, spelling = joined
    if (link == "join_same_column" and not spelling
            and min(left["token_count"], right["token_count"]) > SHORT_FRAGMENT_TOKENS):
        return None
    tokens = count_tokens(text)
    if tokens > min(max_tokens, MERGE_TARGET_TOKENS):
        return None
    return {
        **left, "paragraph_id": f"r-{left['original_paragraph_ids'][0]}",
        "text": text, "token_count": tokens,
        "sources": [*left["sources"], *right["sources"]],
        "original_paragraph_ids": [*left["original_paragraph_ids"], *right["original_paragraph_ids"]],
        "original_parts": [*left["original_parts"], *right["original_parts"]],
        "reconstruction_rules": left["reconstruction_rules"] + right["reconstruction_rules"]
                                + [link] + ([spelling] if spelling else []),
    }


def _split_bounds(text, count_tokens, max_tokens):
    """Partition text by bounded substrings, with sentence and word boundaries preferred."""
    start = 0
    while start < len(text):
        def fits(stop):
            return count_tokens(text[start:stop].strip()) <= max_tokens

        if fits(len(text)):
            yield start, len(text)
            break
        low, high = start + 1, len(text) - 1
        if not fits(low):
            raise ValueError("A single Unicode code point exceeds the configured token budget")
        # Tokenization need not be strictly monotone, so recheck each emitted boundary.
        while low < high:
            middle = (low + high + 1) // 2
            if fits(middle):
                low = middle
            else:
                high = middle - 1
        safe_end = low
        for separator in (r"[.!?][\"”’)]*\s+", r"\s+"):
            ends = [m.end() for m in re.finditer(separator, text[start:safe_end])]
            # Avoid a standalone fragment if the last sentence ending was near the start.
            if ends and ends[-1] >= (safe_end - start) // 2 and fits(start + ends[-1]):
                safe_end = start + ends[-1]
                break
        if safe_end <= start or not fits(safe_end):
            raise ValueError("Could not split oversized paragraph within the token budget")
        yield start, safe_end
        start = safe_end


def _split(paragraph, count_tokens, max_tokens):
    text = paragraph["text"]
    if paragraph["token_count"] <= max_tokens:
        return [paragraph]
    located = []
    cursor = 0
    for part in paragraph["original_parts"]:
        raw = normalized_text(part["text"])
        start = text.find(raw, cursor) if raw else -1
        if start < 0:
            located = []
            break
        cursor = start + len(raw)
        located.append((start, cursor, part))
    rows = []
    for index, (start, stop) in enumerate(_split_bounds(text, count_tokens, max_tokens), 1):
        parts = [part for a, b, part in located if a < stop and b > start] or paragraph["original_parts"]
        piece = text[start:stop].strip()
        sources = [part["source"] for part in parts if part["source"] is not None]
        rows.append({
            **paragraph, "paragraph_id": f"r-{paragraph['original_paragraph_ids'][0]}-part-{index}",
            "text": piece, "token_count": count_tokens(piece), "sources": sources,
            "original_parts": parts,
            "reconstruction_rules": [*paragraph["reconstruction_rules"], "split_token_budget", "source_bbox_block_coarse"],
        })
    return rows


def _snippet(text, count_tokens, tokens, *, tail):
    words = text.split()
    low, high = 0, min(len(words), tokens)
    while low < high:
        mid = (low + high + 1) // 2
        excerpt = " ".join(words[-mid:] if tail else words[:mid])
        if count_tokens(excerpt) <= tokens:
            low = mid
        else:
            high = mid - 1
    return " ".join(words[-low:] if tail else words[:low]) if low else ""


def _neighbor(current, other, before):
    if (current["section_id"] != other["section_id"] or current["section_path"] != other["section_path"]
            or not current["sources"] or not other["sources"]):
        return False
    first, last = (other, current) if before else (current, other)
    return 0 <= last["sources"][0]["page_index"] - first["sources"][-1]["page_index"] <= 1


def _context(rows, count_tokens, max_tokens, context_tokens):
    for i, row in enumerate(rows):
        bounds = min(context_tokens, max_tokens - row["token_count"])
        budget = bounds // 2
        leading = trailing = ""
        previous = rows[i - 1] if i and _neighbor(row, rows[i - 1], True) else None
        following = rows[i + 1] if i + 1 < len(rows) and _neighbor(row, rows[i + 1], False) else None
        if budget and previous:
            leading = _snippet(previous["text"], count_tokens, budget, tail=True)
        if budget and following:
            trailing = _snippet(following["text"], count_tokens, budget, tail=False)
        text = "\n\n".join(value for value in (leading, row["text"], trailing) if value)
        tokens = count_tokens(text)
        if tokens > max_tokens or tokens - row["token_count"] > bounds:
            # The tokenizer can charge additional separators. Prefer an unchanged core.
            text, tokens = row["text"], row["token_count"]
            leading = trailing = ""
        row.update({
            "previous_paragraph_id": previous["paragraph_id"] if previous else None,
            "next_paragraph_id": following["paragraph_id"] if following else None,
            "context_text": text, "context_token_count": tokens,
            "context_paragraph_ids": [other["paragraph_id"] for other, snippet in (
                (previous, leading), (following, trailing),
            ) if other and snippet],
        })


def _summary(counts):
    if not counts:
        return {"count": 0, "mean": 0., "p50": 0, "p95": 0, "at_most_32": 0}
    ordered = sorted(counts)
    return {"count": len(ordered), "mean": sum(ordered) / len(ordered),
            "p50": ordered[ceil(len(ordered) * .50) - 1], "p95": ordered[ceil(len(ordered) * .95) - 1],
            "at_most_32": sum(value <= 32 for value in ordered)}


def reconstruct_document(
    document: dict, *, count_tokens: Callable[[str], int], max_tokens: int = MAX_INPUT_TOKENS,
    context_tokens: int = 48,
) -> dict:
    """Return label-blind candidates, exclusion evidence, and measured retrieval-token counts."""
    if not 1 <= max_tokens <= MAX_INPUT_TOKENS or not 0 <= context_tokens <= MAX_INPUT_TOKENS:
        raise ValueError("Reconstruction token budget is outside the model's range")
    count = lru_cache(maxsize=4096)(count_tokens)
    paragraphs = document["paragraphs"]
    ordered_blocks = document["blocks"]
    indices = {block["block_id"]: i for i, block in enumerate(ordered_blocks)}
    blocks = {block["block_id"]: block for block in ordered_blocks}
    texts = [normalized_text(paragraph["text"]) for paragraph in paragraphs]
    repeats = defaultdict(set)
    for paragraph, text in zip(paragraphs, texts):
        if text and len(text.split()) <= 20 and len(paragraph["sources"]) == 1:
            source = paragraph["sources"][0]
            if edge := _edge(_box(source)):
                repeats[(edge, text.casefold())].add(source["page_index"])
    seen = defaultdict(list)
    before_counts = [count(paragraph["text"]) for paragraph in paragraphs]
    excluded, merged, operations = [], [], Counter()
    previous_retained = False
    for paragraph, text in zip(paragraphs, texts):
        reason = _noise(paragraph, text, blocks, repeats)
        sources = paragraph["sources"]
        key = text.casefold()
        if not reason and len(sources) == 1 and any(_overlap(sources[0], old) >= .60 for old in seen[key]):
            reason = "overlapping_exact_duplicate"
        if reason:
            excluded.append({"paragraph_id": paragraph["paragraph_id"], "reason": reason,
                             "text": paragraph["text"], "sources": deepcopy(sources)})
            previous_retained = False
            continue
        if len(sources) == 1:
            seen[key].append(sources[0])
        row = {**paragraph, "section_path": list(paragraph["section_path"]),
               "sources": deepcopy(sources), "text": text, "token_count": count(text),
               "original_paragraph_ids": [paragraph["paragraph_id"]], "original_parts": _original_parts(paragraph, blocks),
               "reconstruction_rules": ["normalize_text"] if text != paragraph["text"] else []}
        if previous_retained and merged:
            joined = _merge(merged[-1], row, ordered_blocks, indices, count, max_tokens)
            if joined is not None:
                operations["new_join_links"] += 1
                merged[-1] = joined
                continue
        merged.append(row)
        previous_retained = True
    rows = []
    for paragraph in merged:
        split = _split(paragraph, count, max_tokens)
        if len(split) > 1:
            operations["budget_split_paragraphs"] += 1
            operations["budget_added_candidates"] += len(split) - 1
        rows.extend(split)
    _context(rows, count, max_tokens, context_tokens)
    return {
        "paragraphs": rows, "excluded": excluded,
        "metrics": {
            "rule_version": RULE_VERSION, "merge_target_tokens": min(max_tokens, MERGE_TARGET_TOKENS),
            "token_limit": max_tokens, "maximum_context_tokens": context_tokens,
            "raw": _summary(before_counts), "reconstructed": _summary([p["token_count"] for p in rows]),
            "context": _summary([p["context_token_count"] for p in rows]),
            "excluded_counts": dict(Counter(p["reason"] for p in excluded)),
            "operations": dict(operations),
        },
    }
