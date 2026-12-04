"""Restore a dropped list marker only when the PDF supplies the glyph and its position."""

from collections import defaultdict
import re
import unicodedata

import pymupdf

from .assembly import MARKER

GLYPHS = {"•", "▪", "●", "◦", "‣"}


def _words(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def _markers(page):
    lines = defaultdict(list)
    for word in page.get_text("words"):
        lines[word[5:7]].append(word)
    for words in lines.values():
        words.sort(key=lambda w: w[7])
        marker = words[0]
        if len(words) < 2 or marker[4] not in GLYPHS:
            continue
        following = words[1]
        height = marker[3] - marker[1]
        if not 0 <= following[0] - marker[2] <= 2 * height:
            continue
        prefix = _words(" ".join(w[4] for w in words[1:]))[:3]
        if len(prefix) < 2:
            continue
        box = pymupdf.Rect(marker[:4]) * page.rotation_matrix
        bounds = page.rect
        normalized = [box.x0 / bounds.width, box.y0 / bounds.height,
                      box.x1 / bounds.width, box.y1 / bounds.height]
        yield marker[4], prefix, normalized


def restore_list_markers(document, base_rows, pdf_path):
    """Return derived rows and source observations. Original parser text stays in original_parts."""
    by_page = defaultdict(list)
    blocks = {b["block_id"]: b for b in document["blocks"]}
    for index, row in enumerate(base_rows):
        sources = row["sources"]
        if len(sources) != 1 or MARKER.match(row["text"].lstrip()):
            continue
        source = sources[0]
        block = blocks.get(source["block_id"], {})
        if block.get("type") == "text" and source.get("bbox") and _words(block["text"]) == _words(row["text"]):
            by_page[source["page_index"]].append((index, row, source))
    corrected = list(base_rows)
    observations = []
    if not by_page or pdf_path is None:
        return corrected, observations
    with pymupdf.open(pdf_path) as pdf:
        for page_no, rows in by_page.items():
            page = pdf[page_no]
            markers = list(_markers(page))
            for index, row, source in rows:
                left, top, right, bottom = source["bbox"]
                prefix = _words(row["text"])[:3]
                matches = []
                for glyph, words, box in markers:
                    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                    # The glyph and its following words must begin this precise source box.
                    if (left <= x <= right and top <= y <= bottom and
                            y - top <= 1.5 * (box[3] - box[1]) and x - left <= .025
                            and prefix[:len(words)] == words):
                        matches.append((glyph, box))
                if len(matches) != 1:
                    continue
                glyph, box = matches[0]
                observation = {"origin": "pdf_text_layer", "glyph": glyph, "page_index": page_no,
                               "bbox": box, "block_id": source["block_id"],
                               "coordinate_space": source.get("coordinate_space")}
                parts = row.get("original_parts") or [{"source": source, "block_id": source["block_id"],
                                                       "text": row["text"]}]
                corrected[index] = {**row, "text": glyph + " " + row["text"],
                                    "original_parts": [p | {"pdf_list_marker": observation} for p in parts],
                                    "reconstruction_rules": [*row.get("reconstruction_rules", []),
                                                             "restore_pdf_list_marker"]}
                observations.append(observation)
    return corrected, observations
