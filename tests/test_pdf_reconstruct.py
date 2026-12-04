"""Explicit synthetic geometry tests for the output-only reconstruction layer."""

from copy import deepcopy

from paperlens.parsing import COORDINATE_SPACE
from paperlens.pdf_domain.reconstruct import reconstruct_document


def synthetic(rows):
    document = {"paragraphs": [], "blocks": []}
    for identifier, page, box, text, kind, heading in rows:
        source = {"block_id": f"b-{identifier}", "bbox": box, "page_index": page,
                  "coordinate_space": COORDINATE_SPACE if box is not None else None}
        document["blocks"].append({"block_id": source["block_id"], "type": kind, "text": text, "location": source})
        if kind in {"text", "list"}:
            document["paragraphs"].append({
                "paragraph_id": identifier, "text": text, "sources": [source],
                "section_id": heading, "section_path": [heading] if heading else [],
            })
    return document


def length(text):
    return len(text.split())


def reconstruct(doc, **kwargs):
    return reconstruct_document(doc, count_tokens=length, **kwargs)


def test_same_column_continuation_fixes_explicit_hyphen_break_without_mutation():
    doc = synthetic([
        ("p0", 0, [.1, .20, .47, .24], "Using machine transla-", "text", "Methods"),
        ("p1", 0, [.1, .25, .47, .29], "tion metrics is useful.", "text", "Methods"),
    ])
    before = deepcopy(doc)
    report = reconstruct(doc)
    row, = report["paragraphs"]
    assert row["text"] == "Using machine translation metrics is useful."
    assert row["original_paragraph_ids"] == ["p0", "p1"]
    assert row["original_parts"][0]["text"] == "Using machine transla-"
    assert row["reconstruction_rules"] == ["join_same_column", "dehyphenate_block_boundary"]
    assert doc == before


def test_cross_page_continuation_keeps_all_original_source_boxes():
    doc = synthetic([
        ("p0", 0, [.53, .75, .88, .92], "Different weighting schemes for", "text", "Results"),
        ("p1", 1, [.1, .08, .46, .15], "related metrics were examined.", "text", "Results"),
    ])
    row, = reconstruct(doc)["paragraphs"]
    assert row["reconstruction_rules"] == ["join_next_page"]
    assert row["sources"] == [r["sources"][0] for r in doc["paragraphs"]]
    assert row["sources"][0]["bbox"] != row["sources"][1]["bbox"]


def test_next_column_continuation_but_unseen_page_boundary_and_titles_stay_split():
    doc = synthetic([
        ("p0", 0, [.1, .81, .47, .91], "The results suggest a", "text", "Study"),
        ("p1", 0, [.54, .08, .9, .16], "consistent increase in score", "text", "Study"),
        ("t0", 0, [.54, .18, .9, .23], "Panel", "heading", "Study"),
        ("p2", 0, [.54, .24, .9, .28], "would not explain the result", "text", "Study"),
        ("p3", 2, [.1, .05, .48, .12], "independently in this subset.", "text", "Study"),
    ])
    rows = reconstruct(doc)["paragraphs"]
    assert [r["original_paragraph_ids"] for r in rows] == [["p0", "p1"], ["p2"], ["p3"]]
    assert "join_next_column" in rows[0]["reconstruction_rules"]


def test_explicit_example_roles_keep_distinct_candidates_even_with_adjacent_boxes():
    doc = synthetic([
        ("p0", 0, [.1, .20, .47, .24], "Candidate: of the", "text", "Examples"),
        ("p1", 0, [.1, .25, .47, .29], "Reference 1: a demonstration translation.", "text", "Examples"),
    ])
    result = reconstruct(doc)["paragraphs"]
    assert [row["paragraph_id"] for row in result] == ["p0", "p1"]


def test_overlapping_duplicate_removed_but_same_text_at_distinct_position_preserved():
    doc = synthetic([
        ("p0", 0, [.1, .20, .47, .24], "The method is detailed.", "text", "Methods"),
        ("p1", 0, [.1, .201, .47, .241], "The method is detailed.", "text", "Methods"),
        ("p2", 0, [.1, .39, .47, .44], "The method is detailed.", "text", "Methods"),
        ("p3", 1, [.1, .40, .47, .45], "The method is detailed.", "text", "Methods"),
    ])
    report = reconstruct(doc)
    assert [r["paragraph_id"] for r in report["paragraphs"]] == ["p0", "p2", "p3"]
    assert report["excluded"][0]["reason"] == "overlapping_exact_duplicate"


def test_filters_true_margin_repeats_and_references_without_touching_visuals():
    doc = synthetic([
        ("p0", 0, [.2, .02, .7, .07], "Running title", "text", ""),
        ("p1", 0, [.25, .11, .7, .19], "Institute of Science contact@university.edu", "text", ""),
        ("p2", 0, [.2, .94, .3, .98], "11", "text", "Methods"),
        ("p3", 1, [.2, .02, .7, .07], "Running title", "text", ""),
        ("p4", 1, [.1, .12, .47, .18], "A normal paragraph introduces results.", "text", "Results"),
        ("table0", 1, [.1, .2, .9, .6], "", "table", "Results"),
        ("p5", 1, [.2, .8, .7, .84], "Quoted citation.", "text", "References"),
    ])
    before = deepcopy(doc)
    report = reconstruct(doc)
    assert [r["paragraph_id"] for r in report["paragraphs"]] == ["p4"]
    assert report["metrics"]["excluded_counts"] == {
        "repeated_margin_text": 2, "first_page_affiliation": 1, "margin_page_number": 1, "reference_section": 1,
    }
    assert doc == before


def test_over_limit_single_block_has_disjoint_text_and_coarse_source_preserved():
    text = "First part of page. Second part of page. Third part of page."
    doc = synthetic([("p0", 0, [.1, .2, .47, .8], text, "text", "Methods")])
    rows = reconstruct(doc, max_tokens=6)["paragraphs"]
    assert len(rows) == 3
    assert all(r["token_count"] <= 6 and r["context_token_count"] <= 6 for r in rows)
    assert all(r["sources"] == doc["paragraphs"][0]["sources"] for r in rows)
    assert all("source_bbox_block_coarse" in r["reconstruction_rules"] for r in rows)
    assert " ".join(r["text"] for r in rows) == text


def test_context_retains_core_and_never_adds_neighbor_boxes():
    doc = synthetic([
        ("p0", 0, [.1, .20, .47, .24], "This is the left passage.", "text", "Methods"),
        ("p1", 0, [.1, .25, .47, .29], "This is central evidence.", "text", "Methods"),
        ("p2", 0, [.1, .30, .47, .34], "This is the right passage.", "text", "Methods"),
    ])
    row = reconstruct(doc, max_tokens=18, context_tokens=8)["paragraphs"][1]
    assert row["text"] == doc["paragraphs"][1]["text"]
    assert row["context_paragraph_ids"] == ["p0", "p2"]
    assert row["text"] in row["context_text"]
    assert row["context_token_count"] - row["token_count"] <= 8
    assert row["sources"] == doc["paragraphs"][1]["sources"]


def test_page_only_source_never_creates_a_merged_box():
    doc = synthetic([
        ("p0", 0, [.53, .75, .88, .92], "Different weighting schemes for", "text", "Results"),
        ("p1", 1, None, "related metrics were examined.", "text", "Results"),
    ])
    left, right = reconstruct(doc)["paragraphs"]
    assert len(left["sources"]) == len(right["sources"]) == 1
    assert right["sources"][0]["bbox"] is None
