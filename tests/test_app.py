"""API geometry, persistent library, and local request checks with synthetic fixtures."""
import asyncio
import base64
import hashlib
import io
import json
from pathlib import Path
import random
import sys
from threading import Event
import time

from fastapi.testclient import TestClient
import pymupdf
import pytest

from paperlens.app import create_app, csv_cell, export_rows
from paperlens.parsing import COORDINATE_SPACE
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
        corrupt = api.post("/api/documents", files={"file": ("corrupt.pdf", b"%PDF-not-a-document", "application/pdf")})
        assert corrupt.status_code == 415
        assert not list((tmp_path / "pdf").glob("*.tmp"))
        assert api.get("/api/documents/not-an-id/pdf").status_code == 404
        assert api.get("/api/documents/not-an-id/preview-data").status_code == 404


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
        restored = api.get(path).json()
        assert restored["state"] == "ready"
        assert restored["page_count"] == 1 and restored["table_count"] == 0
        hit = api.post("/api/documents", files={"file": ("new-name.pdf", data, "application/pdf")})
        assert hit.json()["cache_hit"]
        assert api.post(f"{path}/open", content=b"").json()["last_opened_at"]
        assert api.patch(path, json={"name": "Paper, revised"}).json()["name"] == "Paper, revised.pdf"
        assert api.patch(path, json={"name": "../unrelated"}).status_code == 422
        cache_file = api.app.state.library.document_json(digest)
        parsed_before = cache_file.read_bytes()
        (tmp_path / "pdf" / f"{digest}.pdf").unlink()
        assert api.get(f"{path}/pdf").status_code == 404
        restored_source = api.post("/api/documents", files={"file": ("replacement.pdf", data, "application/pdf")})
        assert restored_source.status_code == 201
        assert {key: restored_source.json()[key] for key in ("id", "name", "state", "cache_hit")} == {
            "id": digest, "name": "Paper, revised.pdf", "state": "ready", "cache_hit": True,
        }
        assert api.get(f"{path}/pdf").content == data and cache_file.read_bytes() == parsed_before
        query = {"query": "What does the fixture contain?", "method": "bm25"}
        first = api.post(f"{path}/search", json=query).json()
        repeated = api.post(f"{path}/search", json=query).json()
        assert first["serving"]["method"] == "bm25" and first["results"] == repeated["results"]
        assert not first["cache_hit"] and repeated["cache_hit"]
        assert not api.post(f"{path}/search", json=query | {"limit": 1}).json()["cache_hit"]
        assert api.delete(path).status_code == 204
        assert api.get(path).status_code == 404
        assert (tmp_path / "pdf" / f"{digest}.pdf").read_bytes() == data


def test_original_pdf_is_available_during_queue_parse_and_failure(tmp_path, monkeypatch):
    from paperlens.app import Library

    allow_parsing = asyncio.Event()
    allow_failure = asyncio.Event()
    queued, parsing, failed = Event(), Event(), Event()

    async def held_parse(library, doc_id):
        queued.set()
        await allow_parsing.wait()
        library.update(doc_id, "parsing")
        parsing.set()
        await allow_failure.wait()
        library.update(doc_id, "failed", "Synthetic parser failure")
        failed.set()

    monkeypatch.setattr(Library, "parse", held_parse)
    data = fixture_pdf()
    doc_id = hashlib.sha256(data).hexdigest()
    document_url = f"/api/documents/{doc_id}"
    url = document_url + "/pdf"
    with client(tmp_path) as api:
        upload = api.post("/api/documents", files={"file": ("preview.pdf", data, "application/pdf")})
        assert upload.status_code == 201 and queued.wait(5)
        assert upload.json()["state"] == "queued"
        first = api.get(url)
        assert first.status_code == 200 and first.content == data
        assert first.headers["content-type"] == "application/pdf"
        assert first.headers["accept-ranges"] == "bytes"
        assert first.headers["content-length"] == str(len(data))
        assert "no-store" in first.headers["cache-control"]

        head = api.head(url)
        assert head.status_code == 200 and head.content == b""
        assert head.headers["content-type"] == "application/pdf"
        assert head.headers["content-length"] == str(len(data))
        assert head.headers["accept-ranges"] == "bytes"
        assert "no-store" in head.headers["cache-control"]
        metadata = api.get(f"{document_url}/preview-data", params={"length": 0})
        assert metadata.status_code == 200
        assert metadata.json() == {"offset": 0, "size": len(data), "data": ""}

        api.portal.call(allow_parsing.set)
        assert parsing.wait(5)
        assert api.get(document_url).json()["state"] == "parsing"
        partial = api.get(url, headers={"Range": "bytes=0-7"})
        assert partial.status_code == 206 and partial.content == data[:8]
        assert partial.headers["content-type"] == "application/pdf"
        assert partial.headers["content-range"] == f"bytes 0-7/{len(data)}"
        assert "no-store" in partial.headers["cache-control"]
        tail = api.get(url, headers={"Range": "bytes=-16"})
        assert tail.status_code == 206 and tail.content == data[-16:]
        assert tail.headers["content-range"] == f"bytes {len(data) - 16}-{len(data) - 1}/{len(data)}"
        assert api.get(url, headers={"Range": f"bytes={len(data)}-"}).status_code == 416
        wrapped = api.get(f"{document_url}/preview-data", params={"offset": 7, "length": 16})
        assert wrapped.status_code == 200
        assert wrapped.headers["content-type"] == "application/json"
        assert "content-disposition" not in wrapped.headers
        assert "no-store" in wrapped.headers["cache-control"]
        assert wrapped.json() == {"offset": 7, "size": len(data), "data": base64.b64encode(data[7:23]).decode()}

        api.portal.call(allow_failure.set)
        assert failed.wait(5)
        assert api.get(document_url).json()["state"] == "failed"
        original = api.get(url)
        assert original.status_code == 200 and original.content == data
        assert base64.b64decode(api.get(f"{document_url}/preview-data").json()["data"]) == data


@pytest.mark.parametrize(("parse_state", "status", "pdf_state"), [
    ("queued", 409, "pending"),
    ("parsing", 409, "pending"),
    ("ready", 404, "missing"),
    ("failed", 404, "missing"),
])
@pytest.mark.parametrize("empty", [False, True], ids=["missing-file", "empty-file"])
def test_unavailable_original_pdf_returns_explicit_state(tmp_path, monkeypatch, parse_state, status, pdf_state, empty):
    from paperlens.app import Library

    async def held_parse(_library, _doc_id):
        await asyncio.Future()

    monkeypatch.setattr(Library, "parse", held_parse)
    data = fixture_pdf()
    doc_id = hashlib.sha256(data).hexdigest()
    url = f"/api/documents/{doc_id}/pdf"
    with client(tmp_path) as api:
        upload = api.post("/api/documents", files={"file": ("preview.pdf", data, "application/pdf")})
        assert upload.status_code == 201
        library = api.app.state.library
        library.update(doc_id, parse_state)
        original = library.pdf_path(doc_id)
        if empty:
            original.write_bytes(b"")
        else:
            original.unlink()

        response = api.get(url, headers={"Range": "bytes=0-7"})
        assert response.status_code == status
        assert response.headers["x-paperlens-pdf-state"] == pdf_state
        assert response.json()["detail"]
        assert "no-store" in response.headers["cache-control"]
        head = api.head(url)
        assert head.status_code == status and head.content == b""
        assert head.headers["x-paperlens-pdf-state"] == pdf_state
        assert "no-store" in head.headers["cache-control"]
        wrapped = api.get(f"/api/documents/{doc_id}/preview-data")
        assert wrapped.status_code == status
        assert wrapped.headers["x-paperlens-pdf-state"] == pdf_state
        assert "no-store" in wrapped.headers["cache-control"]


def test_preview_reads_bounded_exact_pdf_chunks(tmp_path, monkeypatch):
    from paperlens.app import Library

    async def held_parse(_library, _doc_id):
        await asyncio.Future()

    monkeypatch.setattr(Library, "parse", held_parse)
    with pymupdf.open(stream=fixture_pdf()) as pdf:
        pdf.embfile_add("fixture.bin", random.Random(0).randbytes(2 * 1024 * 1024))
        data = pdf.tobytes()
    doc_id = hashlib.sha256(data).hexdigest()
    endpoint = f"/api/documents/{doc_id}/preview-data"
    with client(tmp_path) as api:
        assert api.post("/api/documents", files={"file": ("large.pdf", data, "application/pdf")}).status_code == 201
        assert base64.b64decode(api.get(endpoint).json()["data"]) == data[:262_144]
        chunk_size = 1024 * 1024
        chunks = [api.get(endpoint, params={"offset": offset, "length": chunk_size})
                  for offset in range(0, len(data), chunk_size)]
        assert all(response.status_code == 200 and response.json()["size"] == len(data) for response in chunks)
        assert b"".join(base64.b64decode(response.json()["data"]) for response in chunks) == data
        assert api.get(endpoint, params={"offset": len(data) + 1}).status_code == 416
        assert api.get(endpoint, params={"offset": -1}).status_code == 422
        assert api.get(endpoint, params={"length": chunk_size + 1}).status_code == 422


def test_table_export_preserves_spans_and_missing():
    assert export_rows([
        [{"text": "Dataset", "rowspan": 2}, {"text": "Scores", "colspan": 2}],
        [{"text": "100%"}, {"text": ""}],
    ]) == [["Dataset", "Scores", ""], ["", "100%", ""]]
    assert csv_cell("=1+1") == "'=1+1"
    assert csv_cell("-2.5") == "-2.5"


def test_public_sample_validates_archived_hash_and_retains_original_profile(tmp_path, monkeypatch):
    from paperlens.app import Library

    pdf = tmp_path / "declared-sample.pdf"
    data = fixture_pdf()
    pdf.write_bytes(data)
    doc_id = hashlib.sha256(data).hexdigest()
    parsed = tmp_path / "archived.json"
    parsed.write_text(json.dumps({
        "id": doc_id, "parser": {"name": "Synthetic test fixture", "tier": "standard"},
        "paragraphs": [], "blocks": [], "pages": [{"page_index": 0}],
    }), encoding="utf-8")
    spec = {"filename": pdf.name, "sha256": doc_id, "source": "https://example.test/",
            "parser_document_sha256": hashlib.sha256(parsed.read_bytes()).hexdigest()}
    monkeypatch.setattr(Library, "sample_files", lambda _lib: (spec, pdf, parsed))
    with client(tmp_path / "library") as api:
        assert api.get("/api/sample").json()["available"]
        response = api.post("/api/sample", content=b"")
        assert response.status_code == 200
        assert response.json()["sample"] and response.json()["cache_hit"]
        assert response.json()["parser"]["tier"] == "standard"
    with client(tmp_path / "library") as api:
        loaded = api.get(f"/api/documents/{doc_id}").json()
        assert loaded["state"] == "ready" and loaded["page_count"] == 1
        assert loaded["parser"]["tier"] == "standard"
        parsed.write_text("changed fixture", encoding="utf-8")
        assert api.post("/api/sample", content=b"").status_code == 409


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


def test_reconstructed_api_preserves_both_source_pages_in_search_and_export(tmp_path, monkeypatch):
    from paperlens.pdf_domain import ranking

    monkeypatch.setattr(ranking, "token_counter", lambda _stable: lambda text: len(text.split()))
    paragraphs, blocks = [], []
    with pymupdf.open() as pdf:
        fragments = (
            ("The evidence for efficiency comes from examining", 720),
            ("every trial using the same latency threshold.", 88),
        )
        for page_index, (text, y) in enumerate(fragments):
            page = pdf.new_page()
            page.insert_text((60, y), text)
            l, t, r, b = page.get_text("blocks")[0][:4]
            block_id = f"block-{page_index}"
            source = {"block_id": block_id, "page_index": page_index, "coordinate_space": COORDINATE_SPACE,
                      "bbox": [l / page.rect.width, t / page.rect.height, r / page.rect.width, b / page.rect.height]}
            paragraphs.append({"paragraph_id": f"p{page_index}", "text": text, "section_id": "s1",
                               "section_path": ["Results"], "sources": [source]})
            blocks.append({"block_id": block_id, "type": "text", "text": text, "location": source})
        data = pdf.tobytes()
    digest = hashlib.sha256(data).hexdigest()
    with client(tmp_path) as api:
        library = api.app.state.library
        cached = library.document_json(digest)
        cached.parent.mkdir(parents=True)
        cached.write_text(json.dumps({
            "id": digest, "paragraphs": paragraphs, "blocks": blocks, "parser": {"name": "Synthetic fixture"},
        }), encoding="utf-8")
        response = api.post("/api/documents", files={"file": ("test.pdf", data, "application/pdf")})
        assert response.status_code == 201
        path = f"/api/documents/{digest}"
        deadline = time.monotonic() + 5
        while api.get(path).json()["state"] != "ready" and time.monotonic() < deadline:
            time.sleep(.05)
        query = {"query": "What threshold is the evidence based on?", "method": "bm25"}
        raw = api.post(f"{path}/search", json=query).json()
        rebuilt = api.post(f"{path}/search", json=query | {"reconstruction": True}).json()
        assert raw["reconstruction"] == {"mode": "raw", "raw_count": 2, "candidate_count": 2}
        assert rebuilt["reconstruction"] == {"mode": "reconstructed", "raw_count": 2, "candidate_count": 1}
        hit = rebuilt["results"][0]
        assert hit["sources"] == [paragraph["sources"][0] for paragraph in paragraphs]
        assert [part["text"] for part in hit["original_parts"]] == [text for text, _ in fragments]
        export = query | {"results": [{"paragraph_id": hit["paragraph_id"], "score": hit["score"]}]}
        assert api.post(f"{path}/export/json", json=export).status_code == 422
        exported = api.post(f"{path}/export/json", json=export | {"profile": "reconstructed"}).json()
        assert exported["results"][0]["sources"] == hit["sources"]
        assert exported["results"][0]["original_parts"] == hit["original_parts"]
        unmodified = api.get(path).json()
        assert unmodified["paragraphs"] == paragraphs and unmodified["blocks"] == blocks
