"""Hermetic source-coordinate regressions. No cached papers, adapters or GPUs."""

import json

import pymupdf as fitz
import pytest

from research.accuracy.geometry import _slots, development, tables
from research.accuracy.layout_regions import Span
from research.accuracy.layout_values import measurement, resolve_unit


def cell(page, x, y, text):
    page.insert_text((x - 0.3 * 9 * len(text), y), text, fontname="cour", fontsize=9)


def make(page, caption="Table 2. Aggregate performance.", numeric=False):
    if caption:
        page.insert_text((20, 40), caption, fontsize=9)
    for y in (54, 90, 135):
        page.draw_line((20, y), (340, y))
    for x in (100, 220):
        page.draw_line((x, 72), (x + 120, 72))
    cell(page, 160, 68, "10%")
    cell(page, 280, 68, "50%")
    cell(page, 50, 85, "Budget" if numeric else "Method")
    for x, header in zip((130, 190, 250, 310), ("Top1", "Top5", "Top1", "Top5")):
        cell(page, x, 85, header)
    for y, label, values in [
        (107, "50" if numeric else "A", ("7.8*", "8.1", "3.9", "-")),
        (125, "75" if numeric else "B", ("8.3", "9.2", "4.1", "5.1")),
    ]:
        cell(page, 50, y, label)
        for x, a in zip((130, 190, 250, 310), values):
            cell(page, x, y, a)
    page.insert_text((20, 146), "* Standard estimate", fontsize=9)


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_rotated_page_cells(angle):
    with fitz.open() as doc:
        doc.new_page()
        page = doc.new_page(width=360, height=300)
        make(page, numeric=True)
        page.set_rotation(angle)
        original = page.read_contents()
        (table,) = tables(page, "demo", version=8)
        assert (page.rotation, page.read_contents()) == (angle, original)
        assert (
            table["paper_id"],
            table["page"],
            table["version"],
            table["number"],
        ) == ("demo", 2, 8, "2")
        assert json.loads(json.dumps(table)) == table
        assert table["notes"] == "* Standard estimate"
        cells = table["cells"]
        assert [(c["r"], c["c"]) for c in cells] == [
            (r, c) for r in range(2) for c in range(4) if (r, c) != (0, 3)
        ]
        first = cells[0]
        assert (
            first["value"],
            first["number_text"],
            first["marks"],
            first["unit"],
        ) == ("7.8*", "7.8", "*", "")
        assert first["row"] == "Budget / 50"
        assert [x["column"] for x in cells[-4:]] == [
            "10% / Top1",
            "10% / Top5",
            "50% / Top1",
            "50% / Top5",
        ]

        def read(box):
            x0, y0, x1, y1 = box
            assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
            w, h = page.rect.width, page.rect.height
            rect = fitz.Rect(x0 * w, y0 * h, x1 * w, y1 * h) * page.derotation_matrix
            return [
                word
                for a, b, c, d, word, *_ in page.get_text("words")
                if fitz.Point((a + c) / 2, (b + d) / 2) in rect
            ]

        for item in cells:
            assert read(item["bbox"]) == [item["value"]]
            assert read(item["row_bbox"]) == [item["row"].split(" / ")[-1]]
            for header in item["row_headers"] + item["column_headers"]:
                assert read(header["bbox"]) == [header["text"]]


def test_only_hierarchy_changes_in_flat_readout():
    with fitz.open() as doc:
        page = doc.new_page(width=360, height=300)
        make(page, numeric=True, caption="Table IV: Time (ms).")
        (rich,) = tables(page, "demo")
        (simple,) = development(page, "demo", "flat")
        assert rich["number"] == "IV"
        for a, b in zip(rich["cells"], simple["cells"], strict=True):
            assert a["column"].split(" / ")[-1] == b["column"]
            assert a["row"].split(" / ")[-1] == b["row"]
            assert a["unit"] == b["unit"] == "ms"
            assert (a["bbox"], a["value"]) == (b["bbox"], b["value"])


@pytest.mark.parametrize(
    "caption", ["", "Figure 2. Text", "Table 2 shows better performance."]
)
def test_missing_caption_or_cross_reference(caption):
    with fitz.open() as doc:
        page = doc.new_page(width=360, height=300)
        make(page, caption=caption)
        assert tables(page, "demo") == []


@pytest.mark.parametrize(
    "text",
    [
        "",
        "NA",
        "-",
        "5%%",
        "2 4",
        "<1",
        "1,2,3",
        "1 / 2",
        "[17]",
        "5% ms",
        "224×224",
        "1-3",
        "5 ± ",
        "3.1 ± 2 ± 4",
    ],
)
def test_invalid_literals(text):
    assert measurement(text) is None


def test_literal_separation():
    assert measurement("−3.25e-2† ± 0.001*") == ("−3.25e-2", "0.001", "", "±", "†*")
    assert measurement("41.3 (0.5) %") == ("41.3", "0.5", "%", "()", "")
    assert measurement("0.5% ± 0.1%") == ("0.5", "0.1", "%", "±", "")
    assert measurement("+1,450.25 ms") == ("+1,450.25", "", "ms", "", "")
    line = [
        Span(i * 9, 0, i * 9 + 8, 10, text)
        for i, text in enumerate(("A", "8", "±", "0.2", "s", "3", "5"))
    ]
    labels, entries = _slots(line)
    assert [w.text for w in labels] == ["A"]
    assert [w.text for w in entries] == ["8 ± 0.2 s", "3", "5"]
    assert entries[0].rect == (9, 0, 44, 10)


def test_unit_scope():
    caption = "Table 3. Runtime is measured in seconds."
    assert resolve_unit("", "A", "Accuracy", "", caption) == ("", "")
    assert resolve_unit("", "A", "Runtime", "", caption) == ("s", "caption")
    assert resolve_unit("", "A", "Time (s)", "(b) Other", "") == ("s", "column")
    assert resolve_unit("", "A", "Accuracy", "(b) Other", "") == ("", "")
    assert resolve_unit("", "A", "Time (ms) / Other (s)", "", "") == ("", "ambiguous")
    assert resolve_unit(
        "", "A", "25%", "(a) Update measured in GB for all cases.", ""
    ) == ("GB", "panel")
    assert resolve_unit("ms", "A", "Time (s)", "", "") == ("ms", "value")
    assert resolve_unit("", "5%", "20% / Top1", "", "Table 1. Noise at 20%.") == (
        "",
        "",
    )


def test_grouped_rows_and_data_only_page():
    with fitz.open() as doc:
        page = doc.new_page(width=360, height=300)
        assert not tables(page, "demo")
        for y in [54, 81, 119, 156]:
            page.draw_line((20, y), (340, y))
        for x, txt in [(45, "Split"), (120, "Model"), (200, "Loss"), (285, "AUC")]:
            cell(page, x, 72, txt)
        for i in range(4):
            y = 95 + 18 * i
            if i in {1, 3}:
                cell(page, 45, y, "Train" if i == 1 else "Test")
            cell(page, 120, y, "A" if i % 2 == 0 else "B")
            cell(page, 200, y, str(i + 1))
            cell(page, 285, y, "0.8")
        assert not tables(page, "demo")
        page.insert_text((20, 174), "Table A.1. Grouped measurements.", fontsize=9)
        (table,) = tables(page, "demo")
        assert table["number"] == "A.1"
        assert [c["row"] for c in table["cells"] if c["c"] == 0] == [
            "Train / A",
            "Train / B",
            "Test / A",
            "Test / B",
        ]
