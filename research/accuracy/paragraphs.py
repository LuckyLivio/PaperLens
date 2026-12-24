"""Sentence boundaries within a physical PDF block, shared by one- and multi-paper QA."""

from __future__ import annotations

import itertools
import re
import unicodedata

from research.documents import box, card

BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"“(])|(?<=[。！？])')
ABBREV = re.compile(
    r"(?:\b(?:dr|mr|ms|eqs?|figs?|refs?|sec|e\.g|i\.e|al|vs)|\b[A-Z])\.$", re.IGNORECASE
)
HEADING = re.compile(
    r"^(?:(?:\d{1,2}(?:\.\d+){0,3}|[IVX]{1,5}\.|[A-Z]\.)\s+[A-Z][^\n]{2,99}|"
    r"abstract|introduction|results(?: and discussion)?|methods|discussion|"
    r"conclusions?|references|acknowledg[e]?ments|supplementary material)$",
    re.IGNORECASE,
)


def split(text, target=740):
    """Offsets address exact normalized text. Prefer a long sentence to two fragments."""
    starts = [0]
    for match in BOUNDARY.finditer(text):
        if not ABBREV.search(text[max(0, match.start() - 16) : match.start()]):
            starts.append(match.end())
    starts.append(len(text))
    begin = 0
    for left, end in itertools.pairwise(starts):
        if left > begin and end - begin > target:
            yield begin, left
            begin = left
        # Bound exceptionally long captions, OCR fragments and author lists.
        while end - begin > 1700:
            cut = max(
                text.rfind(sep, begin + 700, begin + 1600) for sep in ("; ", ", ")
            )
            if cut < 0:
                cut = text.rfind(" ", begin + 700, begin + 1600)
            cut = cut + 1 if cut >= 0 else begin + 1600
            yield begin, cut
            begin = cut
    if begin < len(text):
        yield begin, len(text)


def normalize_block(text):
    text = unicodedata.normalize("NFKC", text.replace("\x00", " "))
    return " ".join(re.sub(r"(?<=\w)-\n(?=[a-z])", "", text).split())


def paragraphs(page, paper, section, seen, *, citations=None, preserve=False):
    from .sources import in_page, valid_box
    from .superscript40 import blocks

    items = []
    for b in blocks(page, None if preserve else citations):
        if b[6] != 0:
            continue
        body = normalize_block(b[4])
        rect = box(page, b[:4])
        if not valid_box(rect) or not body:
            continue
        heading = (
            len(body) < 108
            and not body.endswith((".", ":", "?"))
            and bool(HEADING.fullmatch(body))
        )
        if not heading and (len(body) < 25 or body in seen):
            continue
        seen.add(body)
        metadata = {}
        if citations is not None and citations.owner is page.parent:
            from dataclasses import asdict

            marks = citations.marks.get((page.number + 1, b[5]), ())
            if marks:
                refs = [asdict(m) for m in marks]
                if preserve:
                    for ref in refs:
                        # Offsets in MuPDF's block include line breaks and ligatures.
                        prefix = normalize_block(b[4][: ref["offset"]])
                        if prefix.endswith(ref["name"]) and body.startswith(
                            prefix + ref["digits"]
                        ):
                            ref["body_offset"] = len(prefix)
                metadata["paragraph_reference_marks"] = refs
        items.append(
            card(
                paper["id"],
                body,
                page.number + 1,
                rect,
                "text",
                paper.get("version", 1),
                heading=heading,
                **metadata,
            )
        )
    output = []
    for item in in_page(items):
        body = item["text"]
        if item["heading"]:
            section = body
            continue
        chunks = list(split(body))
        for i, (start, end) in enumerate(chunks):
            text = body[start:end].strip()
            if not text:
                continue
            offset = start + len(body[start:end]) - len(body[start:end].lstrip())
            output.append(
                card(
                    item["paper_id"],
                    text,
                    item["page"],
                    item["bbox"],
                    "text",
                    item["version"],
                    section=section,
                    paragraph_id=item["id"],
                    part=i,
                    parts=len(chunks),
                    span=[offset, offset + len(text)],
                    source_format="paragraph40",
                    **(
                        {"paragraph_reference_marks": item["paragraph_reference_marks"]}
                        if "paragraph_reference_marks" in item
                        else {}
                    ),
                )
            )
    return output, section
