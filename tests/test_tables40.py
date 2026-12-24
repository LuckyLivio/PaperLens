"""Real PDF layout tests with synthetic measurements, never used as benchmark answers."""

import pymupdf
import pytest

from research.accuracy import geometry, tables40
from research.accuracy.sources import cell_views, valid_box


def _line(page, y, fields):
    for x, label in zip((55, 135, 205, 275), fields, strict=True):
        if label:
            width = pymupdf.get_text_length(label, fontsize=8)
            page.insert_text((x - width / 2, y), label, fontsize=8)


def _open_grid(page, headings, *, caption=True, split=False):
    if caption:
        page.insert_text((21, 39), "Table 3. Signal measurements.", fontsize=9)
    _line(page, 56, ("", *headings))
    for r, name in enumerate(("East", "West", "Central", "North", "South")):
        _line(page, 69 + 13 * r, (name, str(r + 1), str(r + 11), str(r + 21)))
    for edge in [73, 86, 99, 112, 125] if split else [60, 125]:
        page.draw_line((20, edge), (309, edge))
    if split:
        for edge in (47, 60):
            for left in (20, 100, 170, 240):
                page.draw_line((left, edge), (left + 69, edge))


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
@pytest.mark.parametrize("split", [True, False])
def test_partial_or_segmented_frame_has_physical_headers(angle, split):
    with pymupdf.open() as doc:
        page = doc.new_page(width=340, height=180)
        _open_grid(page, ("Small", "Middle", "Large"), split=split)
        page.set_rotation(angle)
        saved = page.read_contents()
        before = geometry.tables(page, "test")
        (table,) = tables40.tables(page, "test", version=3)
        assert page.read_contents() == saved and page.rotation == angle
        assert table["number"] == "3" and table["version"] == 3
        assert len(table["cells"]) == 15 > sum(len(g["cells"]) for g in before)
        assert [c["column"] for c in table["cells"][:3]] == ["Small", "Middle", "Large"]
        c = table["cells"][7]
        assert (c["row"], c["column"], c["value"]) == ("Central", "Middle", "13")
        assert len(list(cell_views(table))) == 1
        for column in ("row", "column", "value"):
            b = c["bbox" if column == "value" else column + "_bbox"]
            assert valid_box(b)
            w, h = page.rect.width, page.rect.height
            rect = (
                pymupdf.Rect(b[0] * w, b[1] * h, b[2] * w, b[3] * h)
                * page.derotation_matrix
            )
            assert [
                s
                for x, y, X, Y, s, *_ in page.get_text("words")
                if pymupdf.Point((x + X) / 2, (y + Y) / 2) in rect
            ] == [c[column]]


@pytest.mark.parametrize(
    "caption,headers",
    [
        (False, ("One", "Two", "Three")),
        (True, ("A", "A", "B")),
        (True, ("1", "2", "3")),
    ],
)
def test_do_not_guess_open_frame_without_unique_caption_and_labels(caption, headers):
    with pymupdf.open() as doc:
        page = doc.new_page(width=340, height=180)
        _open_grid(page, headers, caption=caption)
        assert tables40.tables(page, "test") == []


@pytest.mark.parametrize("label,expected", [("Probability", 6), ("Cloud cover", 9)])
def test_scales_are_conditions_only_for_shared_explicit_axis(label, expected):
    with pymupdf.open() as doc:
        page = doc.new_page(width=340, height=180)
        page.insert_text((21, 39), "Table 7. Throughput.", fontsize=9)
        for y in [47, 60, 101]:
            page.draw_line((20, y), (309, y))
        _line(page, 56, ("Mode", "", "Speed (m/s)", ""))
        _line(page, 69, (label, "15%", "45%", "80%"))
        _line(page, 82, ("A", "4", "6", "10"))
        _line(page, 95, ("B", "7", "8", "14"))
        (table,) = tables40.tables(page, "test")
        cells = table["cells"]
        assert len(cells) == expected
        if label == "Probability":
            assert all(c["unit"] == "m/s" for c in cells)
            assert cells[1]["column"] == "Speed (m/s) / Probability / 45%"
            assert cells[1]["row"] == "A" and cells[1]["value"] == "6"
            assert cells[1]["column_headers"][-1]["text"] == "45%"
        else:
            assert cells[0]["unit"] == "%" and cells[0]["row"] == "Cloud cover"


def test_annual_rates_have_distinct_years_and_explicit_units():
    with pymupdf.open() as doc:
        page = doc.new_page(width=340, height=180)
        page.insert_text((21, 39), "Table 5. Regional totals.", fontsize=9)
        for y in (47, 60, 101):
            page.draw_line((20, y), (309, y))
        _line(page, 56, ("Area", "2010 (kg/yr)", "2011 (kg/yr)", "Change (%)"))
        _line(page, 69, ("Region a", "100", "150", "50"))
        _line(page, 82, ("Region b", "300", "360", "20"))
        (table,) = tables40.tables(page, "test")
        assert [c["unit"] for c in table["cells"]] == ["kg/yr", "kg/yr", "%"] * 2
        assert table["cells"][4]["column"] == "2011 (kg/yr)"
        assert table["cells"][4]["row"] == "Region b"
