"""Build retrieval units from located, author-provided material in reading order."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import re

from paperlens.parsing.document import _span_text, page_location
from paperlens.pdf_domain.reconstruct import REFERENCE_TITLE, _split_bounds, normalized_text


RULE_VERSION = "context-assembly-v1"
MARKER = re.compile(r"^(?:[•▪●◦‣*-]|\(?\d{1,3}[.)]|\(?[a-zA-Z][.)]|\([ivxlcdmIVXLCDM]{1,6}\))\s+")
INTRO = re.compile(r"\b(?:following|as follows|listed (?:here|below)|summari[sz]ed below)\b", re.I)
FORMULA_LEAD = re.compile(r"(?:[:=：]|\b(?:by|as|using|following equation))\s*$", re.I)
DEFINITION = re.compile(r"^(?:where\b|in which\b|with\s+\$|here[,]?\s+\$)", re.I)
FURNITURE = {"header", "footer", "page_header", "page_footer", "page_number"}
VISUAL = {"table", "image", "chart", "code"}


def _raw_blocks(archives):
    from paperlens.parsing.__main__ import _middle_from_zip

    blocks = {}
    for archive in archives:
        middle = _middle_from_zip(Path(archive))
        if (middle.get("schema"), middle.get("schema_version")) != ("docvortex.middle", "2.0"):
            raise ValueError("Evidence assembly requires a DocVortex Middle JSON 2.0 archive")
        for page in middle["pages"]:
            for block in page["blocks"]:
                key = f"b{page['page_idx']:04d}-{block['index']:04d}"
                if key in blocks:
                    raise ValueError(f"Overlapping raw archive pages for {key}")
                blocks[key] = block
    return blocks


def _piece(text, source, role, parent, **fields):
    return {"text": text, "source": source, "block_id": source.get("block_id") if source else None,
            "parent_block_id": parent, "role": role, **fields}


def _child_part(child, block, path, role, text):
    parent = block["block_id"]
    child_id = parent + "/" + ".".join(map(str, path))
    location = page_location(child_id, block["location"]["page_index"], child.get("bbox"))
    return _piece(text, location, role, parent, raw_path=list(path), raw_index=child.get("index"))


def _list_parts(children, block, prefix=()):
    for pos, child in enumerate(children):
        path = (*prefix, pos)
        if child["type"] == "list":
            if child.get("sub_type") != "ref_text":
                yield from _list_parts(child.get("content", []), block, path)
        elif child["type"] == "text":
            text = _span_text(child.get("content")).strip()
            if text:
                part = _child_part(child, block, path, "list_item", text)
                part["list_depth"] = len(prefix)
                yield part


def _table_text(block):
    # Keep row and cell boundaries. Merged cells are printed only at their origin.
    return "\n".join(" | ".join(cell["text"] for cell in row)
                     for row in block.get("table_rows", [])) or block.get("table_text", "")


def _visual_parts(block, raw):
    if raw is None:
        # The old normalized record stores the body box on its parent. Captions
        # need their own boxes; never point at the figure as a substitute.
        if block.get("caption"):
            yield _piece(block["caption"], page_location(block["block_id"], block["location"]["page_index"], None),
                         "caption", block["block_id"])
        if block["type"] == "table" and (text := _table_text(block)):
            yield _piece(text, block["location"], "table_body", block["block_id"])
        return
    for pos, child in enumerate(raw.get("content", [])):
        kind = child["type"]
        if kind.endswith(("_caption", "_footnote")):
            role, text = kind.rsplit("_", 1)[-1], _span_text(child.get("content"))
        elif kind in {"algorithm_body", "code_body"}:
            role, text = kind, _span_text(child.get("content"))
        elif kind == "table_body":
            role, text = kind, _table_text(block)
        else:
            continue
        if text.strip():
            yield _child_part(child, block, (pos,), role, text.strip())


def _new_row(block, parts, role, name):
    return {"paragraph_id": "ca-" + name, "section_id": block["section_id"], "section_path": block["section_path"],
            "text": "\n".join(_render(p) for p in parts), "sources": [p["source"] for p in parts if p["source"]],
            "original_parts": parts, "original_paragraph_ids": [], "assembly_role": role,
            "assembly_rules": ["read_" + role], "reconstruction_rules": []}


def _render(part):
    return "  " * part.get("list_depth", 0) + part["text"]


def _base_row(row, blocks):
    parts = row.get("original_parts")
    if not parts:
        parts = [_piece(blocks.get(s["block_id"], {}).get("text") or row["text"], s, "text", s["block_id"])
                 for s in row["sources"]]
    role = "list_item" if MARKER.match(row["text"].lstrip()) else "text"
    return {**row, "original_parts": [{**p, "role": role, "parent_block_id": p["block_id"],
                                      "anchor_ids": [row["paragraph_id"]]} for p in parts],
            "original_paragraph_ids": row.get("original_paragraph_ids", [row["paragraph_id"]]),
            "assembly_role": role, "assembly_rules": []}


def _list_anchors(parts, rows):
    """Intersect actual split text ranges in a typed list with its original children."""
    if len(rows) < 2:
        for part in parts:
            part["anchor_ids"] = [r["paragraph_id"] for r in rows]
        return
    pieces = [normalized_text(p["text"]) for p in parts]
    text = " ".join(pieces)
    anchored = []
    cursor = 0
    for row in rows:
        needle = normalized_text(row["text"])
        start = text.find(needle, cursor)
        if start >= 0:
            cursor = start + len(needle)
            anchored.append((start, cursor, row["paragraph_id"]))
    pos = 0
    for piece, part in zip(pieces, parts):
        part["anchor_ids"] = [pid for a, b, pid in anchored if a < pos + len(piece) and b > pos]
        pos += len(piece) + 1


def _events(document, rows, archives):
    """None is a structural barrier. Every retained base row occurs exactly once."""
    blocks = {b["block_id"]: b for b in document["blocks"]}
    raw_blocks = _raw_blocks(archives)
    starts, coverage, unlocated = defaultdict(list), defaultdict(list), []
    for row in rows:
        refs = [s["block_id"] for s in row["sources"] if s["block_id"] in blocks]
        if refs:
            starts[refs[0]].append(row)
            for ref in dict.fromkeys(refs):
                coverage[ref].append(row)
        else:
            unlocated.append(row)
    for block in blocks.values():
        bid, kind = block["block_id"], block["type"]
        source_type = block.get("source_type", kind)
        raw = raw_blocks.get(bid)
        if raw and (raw.get("type") != source_type or
                    page_location(bid, block["location"]["page_index"], raw.get("bbox"))["bbox"] != block["location"]["bbox"]):
            raise ValueError(f"Raw archive does not match normalized block {bid}")
        if source_type == "equation_inline" or kind in FURNITURE:
            continue
        if any(REFERENCE_TITLE.fullmatch(x.strip()) for x in block.get("section_path", [])):
            yield None
            continue
        if kind == "list" and raw:
            parts = list(_list_parts(raw.get("content", []), block)) if raw.get("sub_type") != "ref_text" else []
            if parts:
                _list_anchors(parts, coverage[bid])
                row = _new_row(block, parts, "list", bid)
                row["original_paragraph_ids"] = list(dict.fromkeys(
                    pid for old in coverage[bid] for pid in old.get("original_paragraph_ids", [old["paragraph_id"]])))
                yield row
            else:
                yield None
        elif starts[bid]:
            yield from (_base_row(r, blocks) for r in starts[bid])
        elif bid in coverage:
            continue
        elif kind == "formula" and block.get("latex"):
            part = _piece("$$" + block["latex"] + "$$", block["location"], "formula", bid, latex=block["latex"])
            yield _new_row(block, [part], "formula", bid)
        elif kind in VISUAL:
            yield None
            for pos, part in enumerate(_visual_parts(block, raw)):
                yield _new_row(block, [part], part["role"], bid + "-" + str(pos))
            yield None
        else:
            yield None
    for row in unlocated:
        yield None
        yield _base_row(row, blocks)


def _layout(left, right, *, allow_page=False):
    if left["section_id"] != right["section_id"] or left["section_path"] != right["section_path"]:
        return False
    if not left["sources"] or not right["sources"]:
        return False
    a, b = left["sources"][-1], right["sources"][0]
    x, y = a.get("bbox"), b.get("bbox")
    if not x or not y:
        return False
    delta = b["page_index"] - a["page_index"]
    overlap = min(x[2], y[2]) - max(x[0], y[0])
    aligned = overlap >= .50 * min(x[2] - x[0], y[2] - y[0])
    if delta == 0:
        return aligned and x[1] < y[1] and -.009 <= y[1] - x[3] <= .048
    same_column = aligned and abs(x[0] - y[0]) <= .085
    right_to_left = max(x[2] - x[0], y[2] - y[0]) <= .52 and y[2] <= x[0] + .025
    return allow_page and delta == 1 and x[3] >= .78 and y[1] <= .23 and (same_column or right_to_left)


def _list_role(row):
    return row is not None and row["assembly_role"] in {"list", "list_item"}


def _lead(row, item):
    if row["assembly_role"] != "text" or not _layout(row, item, allow_page=True):
        return False
    last_sentence = re.split(r"[.!?]\s+", row["text"])[-1].strip()
    return last_sentence.endswith((":", "：")) or bool(INTRO.search(last_sentence))


def _compatible_items(left, right):
    if not _list_role(right) or not _layout(left, right, allow_page=True):
        return False
    a = left["sources"][-1]
    b = right["sources"][0]
    if a["page_index"] == b["page_index"] and abs(a["bbox"][0] - b["bbox"][0]) > .075:
        return False
    # Restarted numbered runs are separate lists, even when the boxes touch.
    end = re.match(r"\(?(\d+)[.)]", left["original_parts"][-1]["text"].strip())
    start = re.match(r"\(?(\d+)[.)]", right["original_parts"][0]["text"].strip())
    return not (end and start) or int(start[1]) == int(end[1]) + 1


def _combine(rows, rule):
    first = rows[0]
    parts = []
    for i, row in enumerate(rows):
        role = "lead" if i == 0 and row["assembly_role"] == "text" else row["assembly_role"]
        if rule == "formula_context" and i and role == "text":
            role = "definition"
        parts.extend({**p, "role": role if p["role"] == "text" else p["role"]} for p in row["original_parts"])
    return {**first, "paragraph_id": "ca-group-" + first["paragraph_id"],
            "text": "\n".join(row["text"] for row in rows), "original_parts": parts,
            "sources": [s for row in rows for s in row["sources"]],
            "original_paragraph_ids": list(dict.fromkeys(pid for row in rows for pid in row["original_paragraph_ids"])),
            "assembly_role": rule, "assembly_rules": [rule]}


def _groups(events):
    i = 0
    while i < len(events):
        row = events[i]
        i += 1
        if row is None:
            continue
        group = [row]
        nxt = events[i] if i < len(events) else None
        if _list_role(row) or (_list_role(nxt) and _lead(row, nxt)):
            if not _list_role(row):
                group.append(nxt)
                i += 1
            while i < len(events) and _compatible_items(group[-1], events[i]):
                group.append(events[i])
                i += 1
            yield _combine(group, "list_context") if len(group) > 1 else row
        elif row["assembly_role"] == "formula" or (
                row["assembly_role"] == "text" and nxt and nxt["assembly_role"] == "formula"
                and FORMULA_LEAD.search(row["text"]) and _layout(row, nxt, allow_page=True)):
            if row["assembly_role"] != "formula":
                group.append(nxt)
                i += 1
            after = events[i] if i < len(events) else None
            if (after and after["assembly_role"] == "text" and DEFINITION.match(after["text"])
                    and _layout(group[-1], after, allow_page=True)):
                group.append(after)
                i += 1
            yield _combine(group, "formula_context") if len(group) > 1 else row
        else:
            yield row


def _chunks(row, count, limit):
    text = row["text"]
    if count(text) <= limit:
        yield text, row["original_parts"]
        return
    positions = []
    cursor = 0
    for part in row["original_parts"]:
        raw = part["text"]
        pos = text.find(raw, cursor)
        if pos < 0:
            raw = normalized_text(raw)
            pos = text.find(raw, cursor)
        if pos < 0:
            # Already split/reconstructed rows can have coarse original-block locations.
            positions = []
            break
        cursor = pos + len(raw)
        positions.append((pos, cursor, part))
    left = 0
    while left < len(text):
        if count(text[left:].strip()) <= limit:
            right = len(text)
        else:
            # Prefer whole items/blocks. Only split inside a block if it cannot fit alone.
            ends = [end for _, end, _ in positions if end > left and count(text[left:end].strip()) <= limit]
            if ends:
                right = ends[-1]
            else:
                _, width = next(_split_bounds(text[left:], count, limit))
                right = left + width
        parts = [{**part, "assembly_text_range": [max(left, start), min(right, end)]}
                 for start, end, part in positions if start < right and end > left]
        yield text[left:right].strip(), parts or row["original_parts"]
        left = right
        while left < len(text) and text[left].isspace():
            left += 1


def assemble_document(document, base_rows, *, raw_archives=(), count_tokens, max_tokens=512):
    """Emit bounded, source-backed candidates. Pass factory-owned trusted local archive paths."""
    if not 1 <= max_tokens <= 512:
        raise ValueError("Assembly requires an embedding budget between 1 and 512 tokens")
    count = lru_cache(maxsize=4096)(count_tokens)
    result, seen = [], set()
    for row in _groups(list(_events(document, base_rows, raw_archives))):
        chunks = list(_chunks(row, count, max_tokens))
        group = row["paragraph_id"]
        for idx, (text, parts) in enumerate(chunks, 1):
            sources = [p["source"] for p in parts if p["source"]]
            # Exact repeats from the same regions are duplicates. Distinct locations survive.
            key = (text, tuple((s["page_index"], tuple(s.get("bbox") or ())) for s in sources))
            if key in seen:
                continue
            seen.add(key)
            anchors = list(dict.fromkeys(pid for part in parts for pid in part.get("anchor_ids", [])))
            if not parts and row["paragraph_id"] in row["original_paragraph_ids"]:
                anchors = [row["paragraph_id"]]
            result.append({**row, "paragraph_id": group if len(chunks) == 1 else f"{group}-segment-{idx}",
                           "text": text, "context_text": text, "token_count": count(text),
                           "context_token_count": count(text), "sources": sources, "original_parts": parts,
                           "assembly_group_id": group, "assembly_anchor_ids": anchors,
                           "assembly_part_index": idx, "assembly_part_count": len(chunks)})
    return result
