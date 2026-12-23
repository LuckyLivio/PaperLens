"""Recheck public browser-case evidence locations offline. No model or network calls."""

from hashlib import sha256
from pathlib import Path
import argparse
import json
import re
import unicodedata

import pymupdf


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / ".local" / "agent-browser"
MANIFEST = Path(__file__).with_name("quality23-sources.json")


def norm(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def audit(folder, name, sources):
    raw = (folder / (name + ".json")).read_bytes()
    p = json.loads(raw)
    upload = json.loads((folder / (name + "-input.json")).read_text(encoding="utf8"))
    documents = {paper["id"]: sources[paper["digest"]] for paper in p["papers"]}
    if sorted(d["id"] for d in documents.values()) != sorted(upload["ids"]):
        raise ValueError("Unrecognized input")
    for src in documents.values():
        path = ROOT / ".local" / "quality23" / (src["id"] + ".pdf")
        if sha256(path.read_bytes()).hexdigest() != src["sha256"]:
            raise ValueError("PDF checksum mismatch")
    excerpts = []
    ev = {e["id"]: e for e in p["evidence"]}
    for item in p["insights"]:
        rows = []
        for eid in item["evidence_ids"]:
            e = ev[eid]
            src = documents[e["paper_id"]]
            path = ROOT / ".local" / "quality23" / (src["id"] + ".pdf")
            with pymupdf.open(path) as pdf:
                if not 0 < e["page"] <= len(pdf):
                    raise ValueError("Expected a full-text page")
                page = pdf[e["page"] - 1]
                bounds = [v * (page.rect.height if j % 2 else page.rect.width) for j, v in enumerate(e["bbox"])]
                clip = page.get_text(clip=pymupdf.Rect(*bounds) + (-1, -1, 1, 1))
            quotes = [norm(q) for q in item.get("passages", []) if norm(q)]
            rows.append(dict(
                id=eid, source=src["id"], page=e["page"], bbox=e["bbox"],
                same_paper=item.get("dependencies") == [e["paper_id"]],
                in_box=bool(quotes) and all(q in norm(clip) for q in quotes),
                in_card=bool(quotes) and all(q in norm(e["text"]) for q in quotes),
            ))
        selected = {k: item[k] for k in ("id", "version", "text", "origin", "status", "reason", "changed", "nli", "passages") if k in item}
        excerpts.append(dict(**selected, links=rows))
    timings = json.loads((folder / (name + "-timing.json")).read_text(encoding="utf8"))
    return dict(
        case=name, input=upload, project=p["id"], run=p["run_id"], status=p["status"],
        project_sha256=sha256(raw).hexdigest(), settings=p["settings"], provider=p.get("provider"),
        timing=timings, statements=excerpts, summary=p["synthesis"], gaps=p["gaps"],
        matrix=p["matrix"], sections=[dict(id=s["id"], version=s["version"]) for s in p["sections"]],
        evidence_counts={src["id"]: sum(e["paper_id"] == pid for e in ev.values()) for pid, src in documents.items()},
        pdf_views=sorted(src["id"] for src in documents.values()
                         if (folder / (name + "-pdf-" + src["id"] + ".png")).exists()),
        md_sha256=sha256((folder / (name + ".md")).read_bytes()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--cases", nargs="+", choices=["survey", "video", "proof", "added"],
                        default=["survey", "video", "proof", "added"])
    args = parser.parse_args()
    if not re.fullmatch(r"[\w-]+", args.run):
        raise ValueError("Invalid run label")
    sources = {s["sha256"]: s for s in json.loads(MANIFEST.read_text(encoding="utf8"))}
    folder = OUTPUT / args.run
    records = [audit(folder, name, sources) for name in args.cases]
    for record in records:
        rows = [r for item in record["statements"] for r in item["links"]]
        matched = sum(r["in_card"] and r["in_box"] and r["same_paper"] for r in rows)
        print(record["case"], f"{matched}/{len(rows)}", "source excerpts found, no semantic inference")
    with (folder / "source-audit.json").open("x", encoding="utf8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
