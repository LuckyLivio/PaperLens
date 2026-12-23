"""Offline regression checks. Version-pinned public PDF fixtures are optional."""

from hashlib import sha256

import pymupdf
import pytest

from research import ROOT, documents, tables
from scripts.agent_table_demos import SOURCES


def add_grid(page, left, top, caption, below=False):
    def put(x, y, text):
        width = pymupdf.get_text_length(text, fontsize=9)
        page.insert_text((left + x - width / 2, top + y), text, fontsize=9)

    for y in (0, 35, 87):
        page.draw_line((left, top + y), (left + 255, top + y))
    put(128, 103 if below else -8, caption)
    put(132, 13, "Macro F1")
    put(223, 13, "Rate")
    for x, label in zip((30, 100, 164, 223), ("Method", "Task A", "Task B", "Hz")):
        put(x, 29, label)
    for i, row in enumerate(
        [("Apricot", "83.0%", "91.2%", "12-17"), ("Pear", "75.0%", "86.0%", "<13"), ("Plum", "", "81.3%", "")]
    ):
        for x, label in zip((30, 100, 164, 223), row):
            if label:
                put(x, 50 + i * 15, label)


def clipped(page, bbox):
    r = pymupdf.Rect(*(v * s for v, s in zip(bbox, (page.rect.width, page.rect.height) * 2)))
    r = r * page.derotation_matrix + (-0.5, -0.5, 0.5, 0.5)
    return page.get_textbox(r).strip()


@pytest.mark.parametrize("rotation", [0, 90])
def test_two_columns_sparse_and_ranges(rotation):
    with pymupdf.open() as doc:
        page = doc.new_page()
        add_grid(page, 20, 130, "Table 6: Classification on CPU")
        add_grid(page, 315, 130, "Table 7: Classification on GPU", below=True)
        page.insert_text((30, 300), "Table 7 compares both methods in detail.")
        page.set_rotation(rotation)
        assert len(list(tables.captions(page, page.get_text("blocks")))) == 2
        output = list(tables.aligned(page, "a", 2))
        assert len(output) == 2
        by_id = {e["table_number"]: e for e in output}
        assert "CPU" in by_id["6"]["caption"] and "GPU" in by_id["7"]["caption"]
        for e in output:
            assert e["cells"][0] == ["Method", "Macro F1 / Task A", "Macro F1 / Task B", "Rate / Hz"]
            assert e["cells"][3] == ["Plum", "", "81.3%", ""]
            assert e["cells"][1][3] == "12-17" and e["cells"][2][3] == "<13"
            assert e["cell_bboxes"][3][1] == []
            assert clipped(page, e["cell_bboxes"][3][2]) == "81.3%"
            assert [clipped(page, b) for b in e["header_bboxes"][1]] == ["Macro F1", "Task A"]
            assert clipped(page, e["caption_bbox"]) == e["caption"]


def test_chart_locations_and_unit_guards():
    e = documents.card(
        "p",
        "t",
        kind="table",
        cells=[
            ["Method", "F1macro", "F1", "FPS"],
            ["X", "1.5%", "2.0%", "10-15"],
            ["Y", "1.3%", "4.0", "10"],
        ],
        aligned=True,
    )
    claims = [{"paper_id": "p", "status": "supported", "evidence_ids": [e["id"]]}]
    charts = list(tables.plots([{"id": "p", "title": "A"}], [e], claims))
    assert len(charts) == 1
    assert [(v["row"], v["col"], v["value"]) for v in charts[0]["values"]] == [(1, 1, 1.5), (2, 1, 1.3)]
    e["row_context"] = {"2": "Other condition:"}
    assert not list(tables.plots([{"id": "p", "title": "A"}], [e], claims))


def test_merged_label():
    with pymupdf.open() as doc:
        p = doc.new_page()
        p.insert_text((60, 80), "Table 1: Decoder accuracy")
        for y in (90, 110, 155):
            p.draw_line((50, y), (350, y))
        for x, label in [(62, "Family"), (142, "Method"), (246, "Recall")]:
            p.insert_text((x, 105), label)
        p.insert_text((62, 131), "Sparse")
        for y, method, recall in [(124, "Alpha", "25"), (138, "Beta", "38")]:
            p.insert_text((142, y), method)
            p.insert_text((246, y), recall)
        (e,) = tables.aligned(p, "p", 1)
        assert e["cells"][1:] == [["Sparse", "Alpha", "25"], ["Sparse", "Beta", "38"]]
        assert e["cell_bboxes"][1][0] == e["cell_bboxes"][2][0]
        assert clipped(p, e["cell_bboxes"][1][0]) == "Sparse"


@pytest.mark.parametrize("name", ["EdgeSAM", "MobileSAM", "SAM"])
def test_public_tables(name, monkeypatch):
    path = ROOT / ".local/agent-demos" / f"{name}.pdf"
    if not path.exists():
        pytest.skip("Fetch pinned public PDFs with python -m scripts.agent_table_demos")
    data = path.read_bytes()
    assert sha256(data).hexdigest() == SOURCES[name][1]
    monkeypatch.setattr(documents, "pdf_path", lambda *_: path)
    paper = documents.ingest("fixture", data, path.name)
    cards = [e for e in paper["blocks"] if e["kind"] == "table"]
    index = {(e["page"], e["table_number"]): e for e in cards}
    with pymupdf.open(path) as doc:

        def check(key, row, col, label, title, value):
            e = index[key]
            assert e["aligned"] and e["cells"][0][col] == title
            assert e["cells"][row][0] == label
            assert e["cells"][row][col] == value and value in e["text"]
            assert clipped(doc[key[0] - 1], e["cell_bboxes"][row][col]) == value

        if name == "EdgeSAM":
            check((7, "1"), 3, 2, "MobileSAM", "FPS / iPhone 14", "4.9")
            check((7, "1"), 5, 2, "EdgeSAM", "FPS / iPhone 14", "38.7")
            check((8, "3"), 2, 4, "MobileSAM", "COCO / Center", "50.9")
            check((8, "3"), 4, 4, "EdgeSAM", "COCO / Center", "48.0")
            check((8, "3"), 5, 4, "EdgeSAM-RPN", "COCO / Center", "54.3")
            table = index[8, "3"]
            assert not table["cells"][5][1] and not table["cell_bboxes"][5][1]
            assert "center point" in table["caption"]
            (context,) = table["context_refs"]
            assert context["table_number"] == "2" and context["page"] == 7
            assert "mIoU" in context["text"] and "mIoU" in clipped(doc[6], context["bbox"])
        elif name == "MobileSAM":
            check((5, "3"), 2, 2, "Speed", "MobileSAM", "8ms")
            check((5, "3"), 2, 1, "Speed", "Original SAM", "452ms")
            caption = index[5, "3"]["caption"]
            assert "single GPU" in caption and "image encoder" in caption
        else:
            check((10, "3"), 6, 2, "SAM", "ODS", ".768")
            assert "zero-shot" in index[10, "3"]["row_context"]["6"]
            assert index[10, "4"]["cells"][0][0] == "method"
