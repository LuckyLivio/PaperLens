"""In-memory PDF checks for separating references from names in running prose."""

from __future__ import annotations

from dataclasses import replace

import pymupdf
import pytest

from research.accuracy import superscript40 as sup


def write_line(page, y, tokens):
    x = 40
    for token in tokens:
        text, size, rise = (token, 10, 0) if isinstance(token, str) else token
        page.insert_text((x, y - rise), text, fontsize=size)
        x += pymupdf.get_text_length(text, fontsize=size)


def fixture(
    host="a BandPass",
    marker=("3", 7, 3.5),
    tail=(".",),
    *,
    anchors=("1", "2"),
    bibliography=("[1]", "[2]", "[3]"),
    title="BandPass",
    heading="References",
    intro=True,
):
    """An in-memory typesetting fixture. Nothing is written to the corpus."""
    doc = pymupdf.open()
    page = doc.new_page()
    write_line(page, 20, ["Author BandPass", ("3", 7, 3.5), "."])
    if intro:
        page.insert_text((40, 50), "Introduction")
    for j, digit in enumerate(anchors):
        write_line(page, 80 + 28 * j, ["the method", (digit, 7, 3.5), "."])
    write_line(page, 175, [host, marker, *tail])
    page = doc.new_page()
    page.insert_text((40, 35), heading)
    for i, label in enumerate(bibliography):
        subject = title if i == 2 else "Another Method"
        page.insert_text(
            (40, 80 + i * 30),
            f"{label} Author. {subject} documented methods and results.",
        )
    return doc


@pytest.mark.parametrize(
    ("title", "references"),
    [
        ("BandPass", ("[1]", "[2]", "[3]")),
        ("Band-Pass", ("1.", "2.", "3.")),
        ("Band Pass", ("1)", "2)", "3)")),
    ],
)
def test_removes_only_the_matched_run_and_records_both_bounds(title, references):
    with fixture("a " + title, title=title, bibliography=references) as doc:
        idx = sup.index(doc)
        page = doc[0]
        original = page.get_text("blocks", sort=True)
        view = sup.blocks(page, idx)
        assert original[:-1] == view[:-1]
        assert original[-1][4] == f"a {title}3.\n"
        assert view[-1][4] == f"a {title}.\n"
        assert original[-1][:4] == view[-1][:4]
        assert original[-1][5:] == view[-1][5:]
        assert sup.blocks(page) == original
        assert sup.blocks(page, idx) == view
        assert sup.blocks(doc[1], idx) == doc[1].get_text("blocks", sort=True)
        [mark] = idx.marks[1, original[-1][5]]
        assert mark.offset == len("a " + title)
        assert (mark.name, mark.digits, mark.reference_page) == (title, "3", 2)
        assert pymupdf.Rect(mark.bbox) in pymupdf.Rect(original[-1][:4])
        assert mark.reference_bbox == tuple(doc[1].get_text("blocks")[-1][:4])


def test_two_matches_in_the_same_block_preserve_offsets():
    with fixture(tail=(" and BandPass", ("3", 7, 3.5), ".")) as doc:
        idx = sup.index(doc)
        assert sup.blocks(doc[0], idx)[-1][4] == "a BandPass and BandPass.\n"
        assert [m.offset for m in next(iter(idx.marks.values()))] == [10, 24]


@pytest.mark.parametrize(
    "options",
    [
        {"host": "the BandPass", "marker": ("3", 10, 0)},
        {"marker": ("3", 7, 0)},
        {"marker": ("3", 9, 3.5)},
        {"marker": ("3", 5, 3.5)},
        {"marker": ("3", 7, 7)},
        {"marker": ("4", 7, 3.5)},
        {"marker": ("03", 7, 3.5)},
        {"host": "x = BandPass"},
        {"host": "x + BandPass"},
        {"host": "the 10"},
        {"host": "the cm"},
        {"host": "a BandPass2"},
        {"tail": (" + 5",)},
        {"tail": (".14",)},
        {"tail": (",2",)},
        {"tail": ((",", 7, 3.5), ("2", 7, 3.5), ".")},
        {"title": "Unrelated"},
        {"title": "PreBandPass"},
        {"title": "BandPassLabs"},
        {"title": "BandPass-Pro"},
        {"anchors": ("2",)},
        {"anchors": ("2", "2")},
        {"anchors": ("2", "3")},
        {"heading": "References to software"},
        {"bibliography": ("[1]", "[3]", "[4]")},
        {"bibliography": ("[1]", "[2]", "3.")},
        {"bibliography": ("[1]", "[2]")},
        {"intro": False},
    ],
)
def test_missing_provenance_uncertain_geometry_or_numeric_context(options):
    with fixture(**options) as doc:
        idx = sup.index(doc)
        assert not idx.marks
        assert sup.blocks(doc[0], idx) == doc[0].get_text("blocks", sort=True)


def test_foreign_document_and_invalid_offsets_do_not_modify_text():
    with fixture() as first, fixture() as other:
        idx = sup.index(first)
        assert idx.marks
        assert sup.blocks(other[0], idx) == other[0].get_text("blocks", sort=True)
        for records in idx.marks.values():
            records[0] = replace(records[0], offset=999)
        assert sup.blocks(first[0], idx) == first[0].get_text("blocks", sort=True)


def test_paragraph_keeps_block_and_bibliography_coordinates():
    from research.accuracy.paragraphs import paragraphs

    with fixture(host="The authors used the BandPass") as doc:
        idx = sup.index(doc)
        args = doc[0], {"id": "paper"}, ""
        before, _ = paragraphs(*args, set())
        after, _ = paragraphs(*args, set(), citations=idx)
        [raw] = [c for c in before if "authors used" in c["text"]]
        [clean] = [c for c in after if "authors used" in c["text"]]
        assert clean["text"] == raw["text"].replace("BandPass3", "BandPass")
        assert clean["bbox"] == raw["bbox"]
        [mark] = clean["paragraph_reference_marks"]
        assert mark["digits"] == "3" and mark["reference_page"] == 2
        assert mark["bbox"] and mark["reference_bbox"]
        assert clean["id"] != raw["id"]


def test_correction_keeps_source_but_drops_speculative_planner_condition():
    from research.accuracy.context import Context
    from research.accuracy.premise40 import describe
    from research.documents import card

    facet = {
        "id": "D1",
        "need": "Why a different input was chosen",
        "query": "unverified planner theory",
        "condition": "unverified condition",
        "papers": ["a"],
    }
    source = card(
        "a",
        "The study selected the second input to avoid contamination.",
        2,
        [],
        "text",
        facets=["D1"],
    )
    ctx = Context([{"id": "a", "title": "First study"}], [source], {"facets": [facet]})
    question = "Was the second input selected for speed?"
    body = describe(question, ctx)
    assert question in body and facet["need"] in body
    assert source["text"] in body and "D1 | P1 E1" in body
    assert facet["condition"] not in body and facet["query"] not in body
    assert ctx.plan["facets"][0]["condition"] == "unverified condition"


def test_prompt_omits_verified_references_but_citation_identity_survives():
    from research.accuracy import claims, context, paragraphs

    with fixture(
        host="We took measurements with a BandPass",
        tail=(" as well as another BandPass", ("3", 7, 3.5), "."),
    ) as doc:
        idx = sup.index(doc)
        page = doc[0]
        paper = {"id": "p", "title": "Field survey"}
        raw, _ = paragraphs.paragraphs(page, paper, "", set())
        rows, _ = paragraphs.paragraphs(
            page, paper, "", set(), citations=idx, preserve=True
        )
        [original] = raw
        [source] = rows
        assert all(source[k] == original[k] for k in original)
        ctx = context.Context([paper], rows, {})
        assert ctx.render().count("BandPass") == 2
        assert "BandPass3" not in ctx.render()
        assert source["text"].count("BandPass3") == 2
        bound = claims.bind(
            "Which filter?", [paper], "BandPass", rows, status="SUPPORTED"
        )
        assert bound["supporting_quote"] == original["text"]
        assert claims.intact(bound, {original["id"]: original}, [paper])
        start = source["text"].index("as well")
        second = source | {
            "span": [start, len(source["text"])],
            "text": source["text"][start:],
        }
        assert context.reading_text(second) == "as well as another BandPass."
        stale = second | {"text": second["text"].replace("3", "4")}
        assert context.reading_text(stale) == stale["text"]
