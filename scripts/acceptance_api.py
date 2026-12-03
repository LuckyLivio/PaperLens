"""Exercise the live loopback API with a licensed, independently uploaded paper."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import httpx


QUERY = "How does BLEU prevent very short translations from receiving an artificially high score?"


def success(response):
    response.raise_for_status()
    return response.json()


def upload(client, path):
    with path.open("rb") as stream:
        return success(client.post("/api/documents", files={"file": (path.name, stream, "application/pdf")}))


def run(client, args):
    with args.pdf.open("rb") as handle:
        identifier = hashlib.file_digest(handle, "sha256").hexdigest()
    resource = f"/api/documents/{identifier}"
    health = success(client.get("/api/health"))
    if args.operation == "resume":
        assert success(client.get(resource))["state"] == "ready"
        cached = upload(client, args.pdf)
        assert cached["cache_hit"]
        return {"restart_cache_reused": True, "id": identifier, "parser": cached["parser"]}
    if args.operation == "fresh":
        assert client.get(resource).status_code == 404, "The acceptance document must be fresh"
        first = upload(client, args.pdf)
        assert first["id"] == identifier and not first["cache_hit"]
    wait_start = time.monotonic()
    while time.monotonic() - wait_start < args.timeout:
        state = success(client.get(resource))
        if state["state"] == "ready":
            break
        if state["state"] == "failed":
            raise RuntimeError(state["error"])
        time.sleep(1)
    else:
        raise TimeoutError("Parser did not finish within the acceptance time")
    print(f"Parsed {len(state['pages'])} pages in {state['parser']['seconds']}s", flush=True)
    assert state["paragraphs"]
    pdf = client.get(resource + "/pdf", headers={"Range": "bytes=0-31"})
    assert pdf.status_code == 206 and pdf.content.startswith(b"%PDF-")
    results = {}
    for method in ("bm25", "paperrank"):
        data = success(client.post(resource + "/search", json={"query": QUERY, "method": method, "limit": 5}))
        assert len(data["results"]) == 5
        assert all(row["sources"] for row in data["results"])
        if method == "paperrank":
            assert data["model"].get("weights_sha256"), data["model"]
            assert "paperrank" in data["model"]["weights_loaded"], data["model"]
        results[method] = data
    rank = results["paperrank"]
    for fmt in ("json", "md"):
        export = client.post(resource + f"/export/{fmt}", json=rank)
        export.raise_for_status()
        assert QUERY in export.text
        (args.output.parent / f"bleu-evidence.{fmt}").write_bytes(export.content)
    formulas = [b for b in state["blocks"] if b.get("latex")]
    tables = [b for b in state["blocks"] if b.get("type") == "table"]
    structured = [b for b in tables if b.get("table_rows")]
    if structured:
        table = structured[0]
        csv = client.post(resource + f"/tables/{table['block_id']}/csv", json={})
        csv.raise_for_status()
        assert csv.content and b"," in csv.content
        (args.output.parent / "bleu-table.csv").write_bytes(csv.content)
    if upload(client, args.pdf)["cache_hit"] is not True:
        raise AssertionError("Duplicate upload failed to reuse ready parsed data")
    source = rank["results"][0]["sources"][0]
    bbox = source["bbox"]
    if bbox is not None:
        assert len(bbox) == 4 and all(0 <= x <= 1 for x in bbox), source
        assert bbox[0] < bbox[2] and bbox[1] < bbox[3], source
    report = {
        "document_id": identifier, "filename": args.pdf.name, "parser": state["parser"],
        "pages": len(state["pages"]), "paragraphs": len(state["paragraphs"]),
        "formulas": len(formulas), "tables": len(tables), "structured_tables": len(structured),
        "pdf_http_range": pdf.status_code, "first_ranked_source": source,
        "export_json": True, "export_markdown": True, "export_csv": bool(structured),
        "duplicate_cache_reused": True, "search": results, "startup_health": health,
    }
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("operation", choices=("fresh", "verify", "resume"))
    ap.add_argument("--pdf", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--timeout", type=int, default=1200)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=180, trust_env=False) as client:
        report = run(client, args)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
