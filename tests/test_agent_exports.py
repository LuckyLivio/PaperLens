"""Synthetic snapshots exercise formatting and unsafe markup, not retrieval."""
import csv
from io import BytesIO, StringIO

import pytest

pytest.importorskip("docx")
import docx
import pymupdf

from research.exports import render


@pytest.fixture
def snapshot():
    return dict(
        id="sample", run_id="run", title="原文证据测试", topic="Compare both results",
        synthesis="仅用于测试导出", warnings=["示例警告"],
        papers=[
            dict(id="p", title="Testing", access="fulltext", url="https://arxiv.org/abs/2005.11401"),
            dict(id="q", title="=F(1)", access="abstract", url="file:///private"),
        ],
        evidence=[
            dict(id="excerpt", paper_id="p", page=5, bbox=[0.1, 0.2, 0.5, 0.8], text="Before\nAfter", version=3),
            dict(id="summary", paper_id="q", page=0, text="English abstract"),
        ],
        claims=[
            dict(id="assert1", text="Evidence statement", evidence_ids=["excerpt"], status="supported"),
            dict(id="assert2", text="Conflict", evidence_ids=["summary"], status="conflict", facet="实验结果"),
        ],
        sections=[dict(id="section", title="研究结果", claim_ids=["assert1", "assert2"])],
        charts=[dict(id="plot", title="Coverage", unit="条",
                     values=[dict(label="Source", value=2, evidence_ids=["excerpt", "summary"])])],
        comparison=[dict(paper_id="p", method="excerpt", result="excerpt")],
    )


def test_md_escaping_and_broken_references(snapshot):
    snapshot["claims"][0]["evidence_ids"] = ["deleted"]
    snapshot["topic"] = '<script>alert(1)</script>\n![a](file:///bad)\x00'
    md = render(snapshot, "md").decode()
    assert "<script>" not in md and "![" not in md and "\0" not in md
    assert "引用缺失 deleted" in md and "【原文支持】" not in md
    assert "第 5 页" in md and "仅摘要" in md and "excerpt v3" in md
    assert "file:///private" not in md
    with pytest.raises(ValueError):
        render(snapshot, "exe")


def test_csv_spreadsheet_safety_and_joins(snapshot):
    snapshot["claims"][0]["text"] = " \t=HYPERLINK(1)"
    rows = list(csv.DictReader(StringIO(render(snapshot, "csv").decode("utf-8-sig"))))
    assert all(r["project_id"] == "sample" and r["run_id"] == "run" for r in rows)
    by_id = {r["id"]: r for r in rows if r["id"]}
    assert by_id["q"]["text"] == "'=F(1)" and not by_id["q"]["url"]
    assert by_id["assert1"]["text"].startswith("'")
    assert by_id["assert2"]["facet"] == "实验结果"
    assert by_id["plot"]["evidence_ids"] == "excerpt summary"
    assert by_id["excerpt"]["text"] == "Before\nAfter"
    assert by_id["section"]["claim_ids"] == "assert1 assert2"


def test_native_docx(snapshot):
    document = docx.Document(BytesIO(render(snapshot, "docx")))
    assert len(document.tables) == 2
    assert document.tables[1].rows[1].cells[2].text == "E1 E2"
    text = "\n".join(p.text for p in document.paragraphs)
    assert "实验结果，潜在冲突" in text and "第 5 页" in text and "summary" in text
    assert [r.target_ref for r in document.part.rels.values() if r.is_external] == [
        "https://arxiv.org/abs/2005.11401"
    ]


def test_pdf_pagination_and_fonts(snapshot):
    snapshot["evidence"][0]["text"] = "Long paragraph 论文比较 " * 430 + "EndMarker"
    with pymupdf.open(stream=render(snapshot, "pdf"), filetype="pdf") as doc:
        assert len(doc) >= 2
        text = "".join(page.get_text() for page in doc)
        assert "原文证据测试" in text and "EndMarker" in text and "excerpt" in text
        # MuPDF splits URL annotations at potential line breaks.
        assert {link["uri"] for page in doc for link in page.get_links()} == {
            "https://arxiv.org/abs/2005.11401"
        }
        assert all(box[2] < 560 for page in doc for box in page.get_text("words"))


def test_export_preserves_local_paper_order_and_marks_automatic_checks(snapshot):
    snapshot["insights"] = [
        dict(id="cross", title="对照", origin="model", status="supported", scope="text",
             evidence_ids=["summary", "excerpt"], reason="test", text="Paper A differs from Paper B.")
    ]
    md = render(snapshot, "md").decode()
    assert "自动核验通过" in md and "自动核验可能漏掉归因" in md
    assert md.index("Paper A → P2") < md.index("Paper B → P1")
