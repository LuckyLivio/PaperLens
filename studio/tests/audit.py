"""Audit opt-in browser exports against the exact project snapshot, offline."""
import csv
import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import pymupdf

TESTS = Path(__file__).resolve().parent
NAME = os.environ["PAPERLENS_E2E_RUN"]
if not re.fullmatch(r"[A-Za-z0-9_-]+", NAME):
    raise ValueError("Invalid run label")
ROOT = TESTS.parents[1] / ".local" / "agent-browser" / NAME


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(stem):
    return json.loads((ROOT / (stem + ".json")).read_text(encoding="utf-8"))


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def compact(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def audit(stem, project):
    """Check downloaded bytes, join keys and verdicts independently of the renderer."""
    files = {ext: ROOT / (stem + "." + ext) for ext in ("csv", "md", "pdf", "docx")}
    with files["csv"].open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    check(all(r["project_id"] == project["id"] and r["run_id"] == project["run_id"] for r in rows), "Mixed runs")
    evidence = {r["id"] for r in rows if r["type"] == "evidence"}
    check(evidence == {e["id"] for e in project["evidence"]}, "CSV evidence differs")
    cited = set()
    for kind in ("claim", "insight"):
        saved = {r["id"]: r for r in rows if r["type"] == kind}
        check(set(saved) == {r["id"] for r in project[kind + "s"]}, "CSV ID mismatch")
        for item in project[kind + "s"]:
            row = saved[item["id"]]
            check(row["status"] == item["status"], "CSV verdict differs")
            check(row["evidence_ids"].split() == item["evidence_ids"], "CSV references differ")
            if item.get("edited"):
                check(row["edited"].casefold() == "true", "CSV lost the revision flag")
            cited.update(item["evidence_ids"])
    check(cited <= evidence, "Missing source")
    with ZipFile(files["docx"]) as package:
        docx = ElementTree.fromstring(package.read("word/document.xml"))
    with pymupdf.open(files["pdf"]) as pdf:
        pages = len(pdf)
        bodies = {
            "md": files["md"].read_text(encoding="utf-8"),
            "docx": "".join(docx.itertext()),
            "pdf": "".join(page.get_text() for page in pdf),
        }
    keys = {project["run_id"], *cited, *(i["id"] for i in project["insights"])}
    for ext, text in bodies.items():
        content = compact(text)
        check(all(key in content for key in keys), f"{stem}.{ext} missing run, insight or cited evidence ID")
        if any(i.get("edited") for i in project["insights"]):
            check("人工修订" in content, f"{stem}.{ext} lost the revision label")
    return {
        "pdf_pages": pages,
        "csv_records": len(rows),
        "verified_distinct_citations": len(cited),
        "sha256": {ext: digest(file) for ext, file in files.items()},
    }


def snapshot(name):
    p = load(name)
    result = {key: p[key] for key in ("id", "run_id", "updated_at", "status", "topic", "settings", "budget", "gaps")}
    result.update(
        sha256=digest(ROOT / (name + ".json")),
        papers=[{"id": d["id"], "source": d["source"], "access": d["access"]} for d in p["papers"]],
        evidence_count=len(p["evidence"]),
        insights=[brief(i) for i in p["insights"]],
        steps=[t["detail"] for t in p["trace"] if t["run_id"] == p["run_id"] and
               t["node"] in ("retrieval", "evidence_agent", "writing", "verification", "supervisor")],
    )
    return result


def brief(item):
    result = {k: item[k] for k in ("id", "origin", "status", "locator", "nli", "version", "evidence_ids") if k in item}
    if item.get("edited"):
        result["edited"] = True
    if item["origin"] == "extract" or item.get("edited"):
        result["text_sha256"] = hashlib.sha256(item["text"].encode()).hexdigest()
    else:
        result["text"] = item["text"]
    return result


def main():
    keys = ("before", "retrieved", "manual", "translation", "complete", "detached", "rechecked", "machine", "revised", "review")
    result = {
        "local_directory": ".local/agent-browser/" + NAME,
        "snapshots": {key: snapshot(key) for key in keys if (ROOT / (key + ".json")).exists()},
        "inputs": {},
        "exports": {},
        "screenshots_sha256": {f.name: digest(f) for f in sorted(ROOT.glob("*.png"))},
    }
    exports = []
    if "translation" in result["snapshots"]:
        exports.extend([("synthesis", "manual" if "manual" in result["snapshots"] else "retrieved"),
                        ("translation", "translation")])
    if "revised" in result["snapshots"]:
        exports.append(("revised", "revised"))
    if "review" in result["snapshots"]:
        exports.append(("review", "review"))
    check(exports, "No completed synthesis or revision export")
    for stem, key in exports:
        result["exports"][stem] = audit(stem, load(key))
        if (ROOT / (stem + "-inputs.json")).exists():
            result["inputs"][stem] = load(stem + "-inputs")
    (ROOT / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["exports"], indent=2))


if __name__ == "__main__":
    main()
