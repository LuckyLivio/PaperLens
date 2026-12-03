"""Adapt verified DocVortex Middle JSON 2.0 results to the workbench."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any

from . import COORDINATE_SPACE, SCHEMA_VERSION


READING_TEXT = {"text", "list"}
TITLE_TYPES = {"doc_title", "paragraph_title"}
VISUAL_TYPES = {"table", "image", "chart"}
TABLE_TAGS = {
    "table", "colgroup", "col", "caption", "thead", "tbody", "tfoot", "tr",
    "td", "th", "br", "strong", "em", "s", "u", "sup", "sub",
}


def bbox_in_view(box: Any, width: float = 1.0, height: float = 1.0) -> list[float] | None:
    """Return a box in the visible rotated page, or an honest page-only locator."""
    if not isinstance(box, (list, tuple)) or len(box) != 4 or width <= 0 or height <= 0:
        return None
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in box):
        return None
    left, top, right, bottom = box
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        return None
    return [left / width, top / height, right / width, bottom / height]


def page_location(block_id: str, page_index: int, bbox: Any) -> dict:
    normalized = bbox_in_view(bbox)
    return {
        "block_id": block_id,
        "page_index": page_index,
        "bbox": normalized,
        "coordinate_space": COORDINATE_SPACE if normalized is not None else None,
    }


def _span_text(content: str | list[dict] | None) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    text = []
    for span in content:
        value = _span_text(span.get("content"))
        span_type = span.get("type")
        if span_type == "equation_inline" and value:
            text.append(f"${value}$")
        elif span_type in {"text", "code_inline", "hyperlink"}:
            text.append(value)
    return "".join(text)


def _inline_latex(content: Any) -> list[str]:
    if not isinstance(content, list):
        return []
    return [
        span["content"] for span in content
        if span.get("type") == "equation_inline" and isinstance(span.get("content"), str)
    ] + [
        latex for span in content if span.get("type") == "hyperlink"
        for latex in _inline_latex(span.get("content"))
    ]


def _block_text(block: dict) -> str:
    if block.get("type") == "list":
        return "\n".join(
            text for child in block.get("content", []) if (text := _block_text(child))
        )
    return _span_text(block.get("content")).strip()


def _positive_span(raw: Any) -> int:
    if not isinstance(raw, str) or not re.fullmatch(r"[0-9]{1,3}", raw):
        return 1
    return max(1, int(raw))


def table_data(raw_html: str) -> dict:
    """Keep only inert table structure and the source cell strings."""
    import nh3
    from bs4 import BeautifulSoup

    clean = nh3.clean(
        raw_html,
        tags=TABLE_TAGS,
        attributes={"td": {"rowspan", "colspan"}, "th": {"rowspan", "colspan"}},
        clean_content_tags={"script", "style", "svg", "math", "iframe", "object"},
    )
    dom = BeautifulSoup(clean, "html.parser")
    table = dom.find("table")
    if table is None:
        return {"table_html": "", "table_rows": [], "table_text": dom.get_text(" ", strip=True)}
    rows = []
    for row in table.find_all("tr"):
        if row.find_parent("table") is not table:
            continue
        cells = []
        for cell in row.find_all(["th", "td"], recursive=False):
            cells.append({
                "text": cell.get_text(" ", strip=True),
                "header": cell.name == "th",
                "rowspan": _positive_span(cell.get("rowspan")),
                "colspan": _positive_span(cell.get("colspan")),
            })
        if cells:
            rows.append(cells)
    return {"table_html": str(table), "table_rows": rows, "table_text": ""}


def _visual_fields(kind: str, block: dict) -> dict:
    children = block.get("content", [])
    body = next((child for child in children if child.get("type") == f"{kind}_body"), {})
    caption = "\n".join(
        text for child in children
        if child.get("type") in {f"{kind}_caption", f"{kind}_footnote"}
        if (text := _block_text(child))
    )
    fields = {"caption": caption}
    body_content = body.get("content")
    if kind == "table":
        fields.update(table_data(body_content if isinstance(body_content, str) else ""))
    return fields


@dataclass
class _AuthorStructure:
    headings: list[tuple[int, str, str]] = field(default_factory=list)
    blocks: list[dict] = field(default_factory=list)
    paragraphs: list[dict] = field(default_factory=list)
    continued_paragraph: dict | None = None

    def ingest(self, block: dict, page_index: int) -> None:
        source_type = block["type"]
        block_id = f"b{page_index:04d}-{block['index']:04d}"
        location = page_location(block_id, page_index, block.get("bbox"))
        text = "" if source_type in VISUAL_TYPES else _block_text(block)
        if source_type in TITLE_TYPES and text:
            level = block.get("level", 1 if source_type == "doc_title" else 2)
            # The document title is a navigation item. Section features use section headings.
            self.headings = [entry for entry in self.headings if entry[0] < level]
            if source_type == "paragraph_title":
                self.headings.append((level, block_id, text))
            if not self.headings:
                self.continued_paragraph = None
        section_path = [entry[2] for entry in self.headings]
        section_id = self.headings[-1][1] if self.headings else ""
        kind = "heading" if source_type in TITLE_TYPES else source_type
        if kind == "equation":
            kind = "formula"
        record = {
            "block_id": block_id,
            "type": kind,
            "source_type": source_type,
            "text": text if kind != "formula" else "",
            "location": location,
            "section_path": section_path,
            "section_id": section_id,
        }
        if kind == "formula":
            record["latex"] = text
        elif kind in VISUAL_TYPES:
            record.update(_visual_fields(kind, block))
        self.blocks.append(record)

        for ordinal, latex in enumerate(_inline_latex(block.get("content"))):
            inline_id = f"{block_id}-equation-{ordinal:03d}"
            self.blocks.append({
                "block_id": inline_id, "type": "formula", "source_type": "equation_inline",
                "latex": latex, "text": "", "source_block_id": block_id,
                "location": page_location(inline_id, page_index, None),
                "section_path": section_path, "section_id": section_id,
            })

        if source_type not in READING_TEXT or not text:
            # Running furniture and inserted figures do not end a parser-marked continuation.
            if source_type in TITLE_TYPES | {"ref_text"}:
                self.continued_paragraph = None
            return
        previous = self.continued_paragraph
        if block.get("continues_prev") and previous and previous["section_id"] == section_id:
            previous["text"] += " " + text
            previous["sources"].append(location)
            return
        paragraph = {
            "paragraph_id": f"p{page_index:04d}-{block['index']:04d}",
            "section_id": section_id,
            "section_path": section_path,
            "text": text,
            "sources": [location],
        }
        self.paragraphs.append(paragraph)
        self.continued_paragraph = paragraph


def normalize_middle(
    raw: dict, source_hash: str, source_name: str, pdf_pages: list[dict], parser: dict,
) -> dict:
    if (raw.get("schema"), raw.get("schema_version")) != ("docvortex.middle", "2.0"):
        raise ValueError("当前适配器需要 DocVortex Middle JSON 2.0")
    normalized = _AuthorStructure()
    selected_indexes = []
    last_page = -1
    for page in raw["pages"]:
        page_index = page["page_idx"]
        if type(page_index) is not int or not last_page < page_index < len(pdf_pages):
            raise ValueError(f"Middle JSON 的原始 PDF 页索引无效: {page_index!r}")
        selected_indexes.append(page_index)
        last_page = page_index
        last_block = -1
        for block in page["blocks"]:
            block_index = block["index"]
            if type(block_index) is not int or block_index <= last_block:
                raise ValueError(f"Middle JSON 第 {page_index + 1} 页的块索引无效")
            # Non-adjacent selected pages cannot form one paragraph.
            if len(selected_indexes) > 1 and selected_indexes[-2] + 1 != page_index and last_block < 0:
                normalized.continued_paragraph = None
            last_block = block_index
            normalized.ingest(block, page_index)

    producer = raw.get("metadata", {}).get("producer", {})
    return {
        "id": source_hash,
        "schema_version": SCHEMA_VERSION,
        "source": {"file_name": source_name, "page_count": len(pdf_pages), "sha256": source_hash},
        "parser": {
            **parser,
            "pages": selected_indexes,
            "source_schema": raw["schema"],
            "source_schema_version": raw["schema_version"],
            "producer": producer,
        },
        "pages": pdf_pages,
        "blocks": normalized.blocks,
        "paragraphs": normalized.paragraphs,
    }
