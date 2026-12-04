"""API geometry, persistent library, and local request checks with synthetic fixtures."""
import hashlib
import io
from pathlib import Path
import sys
import time

from fastapi.testclient import TestClient
import pymupdf

from paperlens.app import create_app, csv_cell, export_rows
from paperlens.rank_v2.runtime import METHOD as V2_METHOD, UNIFORM_METHOD, comparison_rows


def fixture_pdf():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((60, 80), "Synthetic parser integration fixture.")
        return pdf.tobytes()


def client(tmp_path):
    return TestClient(create_app({
        "directory": tmp_path,
        "tier": "native",
        "parser_python": Path(sys.executable),
        "cache_root": tmp_path,
        "v2_model_dir": tmp_path / "v2-models",
    }, serve_ui=False), base_url="http://127.0.0.1")


def test_request_boundaries(tmp_path):
    with client(tmp_path) as api:
        health = api.get("/api/health").json()
        assert not ({method["id"] for method in health["methods"]} & {V2_METHOD, UNIFORM_METHOD})
        assert api.get("/api/documents", headers={"Host": "external.example"}).status_code == 403
        assert api.post("/api/documents", headers={"Origin": "https://external.example"}).status_code == 403
        assert api.post("/api/documents", headers={"Content-Length": str(50 * 1024 * 1024)}).status_code == 413
        invalid = api.post("/api/documents", files={"file": ("text.pdf", b"plain text", "application/pdf")})
        assert invalid.status_code == 415
        assert api.get("/api/documents/not-an-id/pdf").status_code == 404


def test_native_queue_and_restart(tmp_path):
    data = fixture_pdf()
    digest = hashlib.sha256(data).hexdigest()
    path = f"/api/documents/{digest}"
    with client(tmp_path) as api:
        upload = api.post("/api/documents", files={"file": ("../fixture.pdf", io.BytesIO(data), "application/pdf")})
        assert upload.status_code == 201
        assert upload.json()["name"] == "fixture.pdf"
        assert not upload.json()["cache_hit"]
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            current = api.get(path).json()
            if current["state"] in {"ready", "failed"}:
                break
            time.sleep(.1)
        assert current["state"] == "ready", current
        assert current["paragraphs"][0]["sources"][0]["page_index"] == 0
        assert api.post(f"{path}/retry").status_code == 409
        partial = api.get(f"{path}/pdf", headers={"Range": "bytes=0-7"})
        assert partial.status_code == 206
        assert partial.content == data[:8]
    with client(tmp_path) as api:
        assert api.get(path).json()["state"] == "ready"
        hit = api.post("/api/documents", files={"file": ("new-name.pdf", data, "application/pdf")})
        assert hit.json()["cache_hit"]


def test_table_export_preserves_spans_and_missing():
    assert export_rows([
        [{"text": "Dataset", "rowspan": 2}, {"text": "Scores", "colspan": 2}],
        [{"text": "100%"}, {"text": ""}],
    ]) == [["Dataset", "Scores", ""], ["", "100%", ""]]
    assert csv_cell("=1+1") == "'=1+1"
    assert csv_cell("-2.5") == "-2.5"


def test_comparison_discloses_both_ranks_with_score_components():
    ids = ["p3", "p1", "p2"]
    base = [0.4, 0.6, 0.6]
    residual = [0.0, -0.05, 0.03]
    final = [s + r for s, r in zip(base, residual)]
    compared = comparison_rows(ids, base, residual, final, 2)
    assert compared["candidate_count"] == 3
    assert [item["paragraph_id"] for item in compared["results"]] == ["p2", "p1"]
    assert [item["paragraph_id"] for item in compared["qwen_results"]] == ["p1", "p2"]
    assert compared["results"][0]["comparison"] == {
        "qwen_rank": 2, "v2_rank": 1, "qwen_cosine": 0.6, "residual": 0.03,
    }
