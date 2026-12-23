"""Create one public-topic project on the running local service and verify its report.

Run from the repository root with .venv-agent. Raw exports stay under .local.
"""
import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import time
import unicodedata

import docx
import httpx
import pymupdf

from research.checks import check as verify_quotation

ROOT = Path(__file__).resolve().parents[1]
TOPIC = "dense passage retrieval"
OPTIONS = dict(online=True, sources=["arxiv"], ranker="bm25", adaptive=False, model=False)


def compact(value):
    return re.sub(r"\W", "", value).casefold()


def inspect_sources(api, route, project):
    for p in project["papers"]:
        selected = [e for e in project["evidence"] if e["paper_id"] == p["id"]]
        out = {k: p[k] for k in ("id", "title", "url", "access", "external_id")}
        out["cards"] = len(selected)
        assert p["source"] == "arxiv" and p["url"].startswith("https://arxiv.org/abs/")
        pdf = api.get(route + "/papers/" + p["id"] + "/pdf")
        if p["access"] == "fulltext":
            data = pdf.raise_for_status().content
            out["sha256"] = hashlib.sha256(data).hexdigest()
            assert out["sha256"] == p["digest"]
            with pymupdf.open(stream=data, filetype="pdf") as document:
                out["pages"] = len(document)
                located = 0
                table_checks = []
                for row in selected:
                    assert 1 <= row["page"] <= len(document)
                    page = document[row["page"] - 1]
                    box = row["bbox"]
                    assert len(box) == 4 and all(0 <= n <= 1 for n in box)
                    region = pymupdf.Rect(*(x * y for x, y in zip(box, (page.rect.width, page.rect.height) * 2)))
                    region += (-2, -2, 2, 2)
                    # Text order may differ in multi-column blocks. Record the
                    # conservative contiguous-match count instead of a fuzzy pass.
                    text = compact(row["text"])
                    raw = page.get_textbox(region)
                    located += bool(text and text in compact(raw))
                    if row["kind"] == "table":
                        # Merged cells may be emitted column-first. Check every token
                        # including duplicate numbers, independently of reading order.
                        expected = Counter(token for line in row["cells"] for cell in line for token in cell.split())
                        observed = Counter(raw.split())
                        table_checks.append(dict(evidence_id=row["id"], page=row["page"],
                            tokens=sum(expected.values()), missing_tokens=sum((expected-observed).values()),
                            extra_tokens=sum((observed-expected).values())))
                out["table_token_checks"] = table_checks
                out["matching_boxes"] = located
        else:
            assert pdf.status_code == 404 and not p["has_pdf"]
            assert p["access"] == "abstract" and p["abstract"]
            for row in selected:
                assert row["kind"] == "abstract" and row["page"] == 0 and row["bbox"] == []
                assert row["text"] in p["abstract"]
            out["matching_abstracts"] = len(selected)
        yield out


def exports(api, route, project):
    dest = ROOT / ".local/agent-online" / project["run_id"]
    dest.mkdir(exist_ok=True, parents=True)
    claim_ids = {c["id"] for c in project["claims"]}
    for fmt in ("md", "docx", "pdf", "csv"):
        raw = api.get(route + "/export/" + fmt).raise_for_status().content
        (dest / ("report." + fmt)).write_bytes(raw)
        out = dict(format=fmt, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        if fmt == "pdf":
            with pymupdf.open(stream=raw, filetype="pdf") as doc:
                out["pages"] = len(doc)
                # MuPDF can typeset the hex pair "ff" as a single ligature.
                text = unicodedata.normalize("NFKC", "".join(page.get_text() for page in doc))
                assert doc[0].get_pixmap().width > 0
        elif fmt == "docx":
            doc = docx.Document(BytesIO(raw))
            text = "\n".join(p.text for p in doc.paragraphs)
            out["tables"] = len(doc.tables)
            assert len(doc.tables) >= len(project["charts"]) + 1
        elif fmt == "csv":
            text = raw.decode("utf-8-sig")
            rows = list(csv.DictReader(StringIO(text)))
            assert {r["id"] for r in rows if r["type"] == "claim"} == claim_ids
            out["rows"] = len(rows)
        else:
            text = raw.decode()
        assert TOPIC in text and all(cid in text for cid in claim_ids)
        yield out


def check(api, pid):
    started = time.monotonic()
    if not pid:
        body = {"title": "arXiv 检索验收", "topic": TOPIC}
        pid = api.post("/projects", json=body).raise_for_status().json()["id"]
        print(f"Project {pid}", flush=True)
        api.post(f"/projects/{pid}/run", json=OPTIONS).raise_for_status()

    route = f"/projects/{pid}"
    while True:
        project = api.get(route).raise_for_status().json()
        if project["status"] == "completed":
            break
        if project["status"] not in {"queued", "running"} or time.monotonic() - started > 300:
            raise RuntimeError(f"{project['status']} {project.get('error')}")
        time.sleep(0.6)

    assert project["topic"] == TOPIC and all(project["settings"][k] == v for k, v in OPTIONS.items())
    revision = api.get(route + "/revisions/" + project["run_id"]).raise_for_status().json()
    assert revision["claims"] == project["claims"]
    assert project["sections"] and project["claims"] and project["comparison"]
    assert project["charts"] and project["synthesis"]
    report = {k: project[k] for k in ("id", "run_id", "topic", "settings", "budget", "status", "warnings")}
    report["checked_utc"] = datetime.now(timezone.utc).isoformat()
    report["trace"] = [{k: t[k] for k in ("node", "detail", "ms")} for t in project["trace"]]
    report["sources"] = list(inspect_sources(api, route, project))
    assert any(s.get("matching_boxes") for s in report["sources"])
    assert any(s.get("matching_abstracts") for s in report["sources"])
    evidence = {e["id"]: e for e in project["evidence"]}
    for c in project["claims"]:
        if c["status"] == "supported":
            assert c["evidence_ids"]
            # Keep the original full-block audit valid. New PDF reports may
            # cite a shorter span of complete sentences in that same block.
            for eid in c["evidence_ids"]:
                source = evidence[eid]
                assert source["paper_id"] == c["paper_id"]
                if source["text"] != c["text"]:
                    assert source["page"] > 0
                    assert verify_quotation(c["text"], [eid], evidence)[0] == "supported"
                    original = " ".join(source["text"].split())
                    assert " ".join(c["text"].split()) in original
    report["claims"] = dict(Counter(c["status"] for c in project["claims"]))
    report["sections"] = len(project["sections"])
    report["charts"] = len(project["charts"])
    report["exports"] = list(exports(api, route, project))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=8770, type=int)
    parser.add_argument("--project", help="Recheck an existing online acceptance run")
    args = parser.parse_args()
    if args.project and not re.fullmatch("[a-f0-9]{32}", args.project):
        parser.error("invalid project ID")
    url = f"http://127.0.0.1:{args.port}/api/research"
    with httpx.Client(base_url=url, trust_env=False, timeout=50) as client:
        outcome = check(client, args.project)
    output = ROOT / "artifacts/agent/online.json"
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(outcome, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(output)
