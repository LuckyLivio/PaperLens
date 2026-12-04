"""Synthetic structural contracts. These fixtures are not benchmark annotations."""

from copy import deepcopy
import json
from zipfile import ZipFile

from paperlens.parsing.document import normalize_middle
from paperlens.pdf_domain.assembly import assemble_document
from paperlens.pdf_domain.reconstruct import reconstruct_document


def box(top, left=.12, right=.75, height=.02):
    return [left, top, right, top + height]


def block(index, kind, y, text, *, x=.12, right=.75, **props):
    content = [{"type": "text", "content": text}] if isinstance(text, str) and kind != "equation" else text
    return {"index": index, "type": kind, "bbox": box(y, x, right), "content": content, **props}


def fixture(tmp_path, *pages):
    archive = tmp_path / "raw.zip"
    middle = {"schema": "docvortex.middle", "schema_version": "2.0",
              "pages": [{"page_idx": page, "blocks": blocks} for page, blocks in enumerate(pages)]}
    with ZipFile(archive, "w") as output:
        output.writestr("middle_json.json", json.dumps(middle))
    doc = normalize_middle(middle, "fixture", "fixture.pdf", [{}] * len(pages), {})
    return doc, archive


def assembled(doc, archive, *, budget=512):
    count = lambda text: len(text.split())
    rows = reconstruct_document(doc, count_tokens=count, max_tokens=budget)["paragraphs"]
    return assemble_document(doc, rows, count_tokens=count, raw_archives=[archive], max_tokens=budget)


def test_nested_typed_list_preserves_order_labels_depth_and_child_boxes(tmp_path):
    doc, raw = fixture(tmp_path, [
        block(0, "text", .10, "We evaluated the following conditions:"),
        block(1, "list", .13, [
            block(1, "text", .13, "1. Material", x=.15),
            block(2, "list", .16, [block(2, "text", .16, "• Coated foil", x=.19)]),
            block(3, "text", .19, "2. Thickness", x=.15),
        ]),
        block(4, "text", .22, "The measurements agree."),
    ])
    before = deepcopy(doc)
    row, following = assembled(doc, raw)
    assert row["text"].splitlines() == ["We evaluated the following conditions:", "1. Material",
                                        "  • Coated foil", "2. Thickness"]
    assert len(row["sources"]) == 4
    assert row["sources"][2]["bbox"] == box(.16, .19)
    assert row["original_parts"][2]["raw_path"] == [1, 0]
    assert row["assembly_anchor_ids"] == ["p0000-0000", "p0000-0001"]
    assert following["text"] == "The measurements agree."
    assert doc == before


def test_page_break_list_skips_furniture_and_preserves_regions(tmp_path):
    doc, raw = fixture(tmp_path, [
        block(0, "text", .80, "Preparation:"),
        block(1, "text", .835, "1. Mix.", x=.16),
        block(2, "page_number", .95, "1"),
    ], [
        block(0, "header", .035, "Journal"),
        block(1, "text", .09, "2. Heat.", x=.16),
        block(2, "text", .12, "3. Cool.", x=.16),
        block(3, "text", .16, "The endpoint is measured."),
    ])
    row, _ = assembled(doc, raw)
    assert row["text"] == "Preparation:\n1. Mix.\n2. Heat.\n3. Cool."
    assert [s["page_index"] for s in row["sources"]] == [0, 0, 1, 1]
    assert [s["bbox"] for s in row["sources"]] == [box(.80), box(.835, .16), box(.09, .16), box(.12, .16)]
    assert len(set(s["block_id"] for s in row["sources"])) == 4


def test_heading_column_reset_and_reference_are_barriers(tmp_path):
    doc, raw = fixture(tmp_path, [
        block(0, "text", .10, "Preparation:"),
        block(1, "paragraph_title", .13, "Results"),
        block(2, "text", .16, "1. Mix.", x=.12, right=.44),
        block(3, "text", .19, "2. Heat.", x=.56, right=.88),
        block(4, "text", .22, "1. New run.", x=.56, right=.88),
        block(5, "paragraph_title", .25, "References"),
        block(6, "list", .28, [block(6, "text", .28, "1. A bibliographic entry.")]),
    ])
    out = assembled(doc, raw)
    assert [p["text"] for p in out] == ["Preparation:", "1. Mix.", "2. Heat.", "1. New run."]


def test_detached_dash_prose_and_closed_sentence_do_not_become_leads(tmp_path):
    doc, raw = fixture(tmp_path, [
        block(0, "text", .15, "The measurement was stable."),
        block(1, "text", .18, "• Alternative A", x=.15),
        block(2, "text", .21, "— The difference was small.", x=.15),
    ])
    assert len(assembled(doc, raw)) == 3


def test_equation_context_and_where_clause_are_exact_and_local(tmp_path):
    doc, raw = fixture(tmp_path, [
        block(0, "text", .10, "The cost is defined by"),
        block(1, "equation", .13, "J=E+P", x=.25, right=.60),
        block(2, "text", .16, "where E is energy and P is a penalty."),
        block(3, "text", .19, "The device is portable."),
        block(4, "equation", .24, "k=2"),
    ])
    row, other, standalone = assembled(doc, raw)
    assert row["text"] == "The cost is defined by\n$$J=E+P$$\nwhere E is energy and P is a penalty."
    assert [p["role"] for p in row["original_parts"]] == ["lead", "formula", "definition"]
    assert row["original_parts"][1]["latex"] == "J=E+P"
    assert other["text"] == "The device is portable."
    assert standalone["text"] == "$$k=2$$"


def test_code_and_caption_use_separate_real_child_locations(tmp_path):
    caption = block(2, "image_caption", .42, "Figure 4. The observed signal.")
    doc, raw = fixture(tmp_path, [
        block(0, "code", .10, [block(0, "algorithm_body", .10, "Algorithm 1\n1: Start\n2: Return")]),
        block(1, "image", .27, [block(1, "image_body", .27, ""), caption]),
        block(3, "text", .46, "The experiment is reproducible."),
    ])
    code, legend, body = assembled(doc, raw)
    assert code["text"] == "Algorithm 1\n1: Start\n2: Return"
    assert code["assembly_anchor_ids"] == legend["assembly_anchor_ids"] == []
    assert legend["sources"][0]["bbox"] == caption["bbox"]
    assert legend["original_parts"][0]["parent_block_id"] == "b0000-0001"
    assert body["assembly_anchor_ids"] == ["p0000-0003"]


def test_segment_bounds_preserve_complete_items_and_only_their_anchors(tmp_path):
    doc, raw = fixture(tmp_path, [
        block(0, "text", .10, "Prepare:"),
        block(1, "text", .13, "1. Mix the materials.", x=.16),
        block(2, "text", .16, "2. Heat the mixture.", x=.16),
        block(3, "text", .19, "3. Cool the sample.", x=.16),
    ])
    result = assembled(doc, raw, budget=6)
    assert [row["text"] for row in result] == ["Prepare:\n1. Mix the materials.", "2. Heat the mixture.", "3. Cool the sample."]
    assert all(row["token_count"] <= 6 for row in result)
    assert len({row["assembly_group_id"] for row in result}) == 1
    assert [row["assembly_part_index"] for row in result] == [1, 2, 3]
    assert [row["assembly_anchor_ids"] for row in result] == [
        ["p0000-0000", "p0000-0001"], ["p0000-0002"], ["p0000-0003"]]


def test_existing_split_anchor_ids_and_duplicate_regions(tmp_path):
    doc, raw = fixture(tmp_path, [block(0, "text", .1, "An unusually long synthetic block with several terms.")])
    count = lambda text: len(text.split())
    rows = reconstruct_document(doc, count_tokens=count, max_tokens=3)["paragraphs"]
    result = assemble_document(doc, rows + [deepcopy(rows[0])], raw_archives=[raw], count_tokens=count, max_tokens=3)
    assert [row["assembly_anchor_ids"] for row in result] == [[row["paragraph_id"]] for row in rows]
