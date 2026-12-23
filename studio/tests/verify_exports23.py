"""Reopen the four real downloads per matrix run, without the app or a model."""

import argparse
import csv
import json
import re
import unicodedata
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

import pymupdf
from audit_quality23 import GROUPS
from docx import Document

HERE = Path(__file__).resolve().parent
DIRECTORY = HERE.parents[1] / ".local" / "agent-browser"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def report_text(kind, data):
    if kind == "md":
        text = data.decode("utf-8")
        require(text.startswith("# ") and "\n## " in text, "Missing Markdown headings")
        return text, {"headings": len(re.findall(r"^#{1,3} ", text, re.MULTILINE))}
    if kind == "docx":
        with ZipFile(BytesIO(data)) as package:
            require(package.testzip() is None, "Invalid Word archive CRC")
        doc = Document(BytesIO(data))
        require(
            len(doc.paragraphs) and len(doc.tables),
            "Missing Word report sections or tables",
        )
        return "\n".join(p.text for p in doc.paragraphs), {
            "paragraphs": len(doc.paragraphs),
            "tables": len(doc.tables),
        }
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        require(
            len(pdf) and not pdf.needs_pass and not pdf.is_repaired,
            "Invalid or repaired PDF",
        )
        pages = []
        for page in pdf:
            image = page.get_pixmap(
                matrix=pymupdf.Matrix(0.35, 0.35),
                alpha=False,
                colorspace=pymupdf.csGRAY,
            )
            require(
                min(image.samples) < 245,
                f"Empty rendering on PDF page {page.number + 1}",
            )
            pages.append(page.get_text())
        return "\n".join(pages), {"pages_rendered": len(pages)}


def verify_csv(data, p):
    rows = list(
        csv.DictReader(StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    )
    require(
        rows
        and all(
            r["project_id"] == p["id"] and r["run_id"] == p["run_id"] for r in rows
        ),
        "Wrong CSV run IDs",
    )
    matrix = p.get("matrix") or {}
    dims = {d["id"]: d["label"] for d in matrix.get("dimensions", [])}
    roots = [r for r in rows if r["type"] == "matrix"]
    if matrix:
        require(
            len(roots) == 1 and roots[0]["id"] == matrix["id"],
            "Missing or ambiguous matrix row",
        )
        require(roots[0]["claim_ids"].split() == matrix["leads"], "Wrong matrix leads")
        require(roots[0]["facet"] == matrix["lead_dimension"], "Wrong comparison dimension")
    else:
        require(not roots, "Unexpected matrix in table fallback")
    cells = [r for r in rows if r["type"] == "cell"]
    require(len(cells) == len(matrix.get("cells", [])), "Wrong matrix cell count")
    for c in matrix.get("cells", []):
        row = next(r for r in cells if r["id"] == c["id"])
        require(
            row["facet"] == c["dimension"] and row["label"] == dims[c["dimension"]],
            "Wrong dimension",
        )
        require(
            row["paper_id"] == c["paper_id"] and row["status"] == c["status"],
            "Wrong source or verdict",
        )
        require(row["claim_ids"].split() == c["claim_ids"], "Wrong statement IDs")
        require(row["evidence_ids"].split() == c["evidence_ids"], "Wrong evidence IDs")
    statements = {
        r["id"]: r["evidence_ids"].split() for r in rows if r["type"] == "insight"
    }
    require(
        statements == {i["id"]: i["evidence_ids"] for i in p["insights"]},
        "Broken statement citations",
    )
    sources = {r["id"]: r["paper_id"] for r in rows if r["type"] == "evidence"}
    require(
        sources == {e["id"]: e["paper_id"] for e in p["evidence"]},
        "Broken evidence sources",
    )
    return {
        "rows": len(rows),
        "cells": len(cells),
        "statements": len(statements),
        "evidence": len(sources),
    }


def verify(kind, data, p, version="23"):
    matrix = p.get("matrix") or {}
    if not matrix:
        require(
            version == "25" and (p.get("strong") or {}).get("status") == "fallback",
            "Missing evidence matrix outside explicit fallback",
        )
    if kind == "csv":
        return verify_csv(data, p)
    text, counts = report_text(kind, data)
    body = "".join(text.split())
    headers = ["PaperLensAgent2." + version[-1]]
    if matrix:
        headers.append("证据矩阵")
    required = headers + [p["id"], p["run_id"]]
    if matrix:
        required.append(matrix["id"])
    required.extend(i["id"] for i in p["insights"])
    cited = {eid for c in matrix.get("cells", []) for eid in c["evidence_ids"]}
    required.extend(sorted(cited))
    if version == "25":
        required.extend(sorted({eid for i in p["insights"] for eid in i["evidence_ids"]} - cited))
    # PDF extraction can return an ff ligature in a hexadecimal identifier.
    normalized = unicodedata.normalize("NFKC", body)
    missing = [v for v in required if v not in normalized]
    require(not missing, f"Missing report fields {missing}")
    if kind == "pdf":
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            ids = required[len(headers):]
            hidden = [key for key in ids if not any(page.search_for(key) for page in pdf)]
            require(not hidden, f"Unsearchable PDF identifiers {hidden}")
            counts["searchable_ids"] = len(ids)
    return dict(
        **counts,
        statements=len(p["insights"]),
        matrix_evidence_ids=len(cited),
        required_unicode_normalization=[v for v in required if v not in body],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--version", choices=GROUPS, default="23")
    parser.add_argument("--increment", action="store_true", help="Check pair and added in the separate increment24 run")
    args = parser.parse_args()
    if args.increment and args.version != "24":
        parser.error("--increment requires --version 24")
    require(re.fullmatch(r"[\w-]+", args.run), "Invalid run label")
    folder = DIRECTORY / args.run
    records = []
    for case in (("pair", "added") if args.increment else GROUPS[args.version]):
        for kind in ("md", "docx", "pdf", "csv"):
            item = {"case": case, "format": kind, "valid": False}
            try:
                p = json.loads((folder / (case + ".json")).read_text(encoding="utf8"))
                data = (folder / (case + "." + kind)).read_bytes()
                item.update(
                    run_id=p["run_id"], sha256=sha256(data).hexdigest(), bytes=len(data)
                )
                item.update(**verify(kind, data, p, args.version), valid=True)
            # Record every malformed download, even if a third-party reader fails.
            except Exception as exc:  # noqa: BLE001
                item["error"] = (
                    type(exc).__name__ if isinstance(exc, OSError) else str(exc)
                )
            records.append(item)
            print(case, kind, item.get("error", "ok"))
    with (folder / "export-checks.json").open("x", encoding="utf8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
        f.write("\n")
    if not all(item["valid"] for item in records):
        raise SystemExit("One or more export checks failed")


if __name__ == "__main__":
    main()
