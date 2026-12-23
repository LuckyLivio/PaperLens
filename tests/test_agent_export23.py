"""Synthetic layout regressions only. No model, service or user data required."""

import csv
from io import StringIO

import pymupdf
import pytest

from research.exports import render


def report(n, prefix):
    """The ff sequence in these hex IDs was not searchable in proportional type."""
    eid = "7aff" + "1" * 20
    cid = "31ff" + "2" * 20
    pid = "12ff" + "3" * 20
    dim = {"id": "method", "label": "研究方法", "query": "Method?"}
    cell = {
        "id": "c",
        "paper_id": pid,
        "dimension": "method",
        "status": "supported",
        "claim_ids": [cid],
        "evidence_ids": [eid],
        "reason": "source checked",
    }
    return {
        "id": "11ff" + "4" * 28,
        "run_id": "21ff" + "5" * 28,
        "topic": "Procedures",
        "synthesis": "segment " * prefix + "StartMarker",
        "papers": [
            {
                "id": pid,
                "title": "SourceMarker",
                "access": "fulltext",
                "url": "https://arxiv.org/abs/2005.11401",
            }
        ],
        "evidence": [
            {
                "id": eid,
                "paper_id": pid,
                "page": 4,
                "text": "LastMarker",
                "bbox": [0.2, 0.1, 0.8, 0.5],
            }
        ],
        "insights": [
            {
                "id": cid,
                "text": "Checked",
                "title": "Method",
                "scope": "test",
                "status": "supported",
                "origin": "model",
                "reason": "fixture",
                "evidence_ids": [eid],
            }
        ],
        "matrix": {
            "id": "abff" + "6" * 20,
            "assessment": "qualitative",
            "lead_dimension": "method",
            "leads": [cid],
            "dimensions": [dim],
            "cells": [cell],
            "papers": [pid],
        },
        "comparison": [{"paper_id": pid, "method": eid}],
        "charts": [
            {
                "id": "01ff" + "7" * 20,
                "title": "TableMarker",
                "unit": "条",
                "values": [
                    {"label": f"Record{i:04}", "value": 10000 + i, "evidence_id": eid}
                    for i in range(n)
                ],
            }
        ],
    }


@pytest.mark.parametrize(
    "rows,prefix", [(1, 415), (3, 502), (18, 213), (70, 0), (103, 379)]
)
def test_pdf_does_not_drop_table_rows_or_next_source(rows, prefix):
    p = report(rows, prefix)
    with pymupdf.open(stream=render(p, "pdf"), filetype="pdf") as doc:
        pages = [page.get_text() for page in doc]
        text = "".join(pages)
        assert all(
            text.count(v) == 1
            for v in ["StartMarker", "TableMarker", "SourceMarker", "LastMarker"]
        )
        assert "Record0000" in next(page for page in pages if "TableMarker" in page)
        for i in range(rows):
            assert text.count(f"Record{i:04}") == 1
            assert str(10000 + i) in text
        assert all(
            "项目" in page and "数值" in page for page in pages if "Record" in page
        )
        ids = [
            p["id"],
            p["run_id"],
            p["matrix"]["id"],
            p["charts"][0]["id"],
            p["insights"][0]["id"],
            p["evidence"][0]["id"],
            p["papers"][0]["id"],
        ]
        for key in ids:
            assert key in text
            assert any(page.search_for(key) for page in doc)
        assert all(x[2] < 560 for page in doc for x in page.get_text("words"))
        assert any(
            link["uri"] == p["papers"][0]["url"]
            for page in doc
            for link in page.get_links()
        )


def test_pdf_oversized_cell_falls_back_to_labelled_values():
    p = report(2, 0)
    p["charts"][0]["values"][0]["label"] = "BigStart " + "many words " * 740 + "BigEnd"
    with pymupdf.open(stream=render(p, "pdf"), filetype="pdf") as doc:
        text = "".join(page.get_text() for page in doc)
        for marker in ["BigStart", "BigEnd", "10000", "Record0001", "LastMarker"]:
            assert marker in text


def test_csv_keeps_matrix_links():
    p = report(2, 3)
    rows = list(csv.DictReader(StringIO(render(p, "csv").decode("utf-8-sig"))))
    matrix = next(r for r in rows if r["type"] == "matrix")
    cell = next(r for r in rows if r["type"] == "cell")
    assert matrix["id"] == p["matrix"]["id"] and matrix["facet"] == "method"
    assert cell["claim_ids"] == matrix["claim_ids"] == p["insights"][0]["id"]
    assert cell["paper_id"] == p["papers"][0]["id"]
    assert cell["evidence_ids"] == p["evidence"][0]["id"]
    assert cell["label"] == "研究方法"
