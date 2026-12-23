"""Offline checks against browser downloads and the original PMLR PDFs. No model calls."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import unicodedata

import pymupdf

BASE = Path(__file__).resolve().parent
CACHE = BASE.parents[1] / ".local"
SOURCES = {r["sha256"]: r["id"] for r in json.loads((BASE / "quality22-sources.json").read_text("utf8"))}


def compact(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text) if c.isalnum())


def check_text(path, page, box, text):
    """Search the clipped PDF text layer independently of the API text and DOM."""
    with pymupdf.open(path) as document:
        sheet = document[page - 1]
        w, h = sheet.rect.width, sheet.rect.height
        rect = pymupdf.Rect([v * d for v, d in zip(box, (w, h, w, h), strict=True)])
        region = rect * sheet.derotation_matrix + (-0.6, -0.6, 0.6, 0.6)
        raw = sheet.get_text("text", clip=region)
        return bool(compact(text)) and compact(text) in compact(raw)


def audit(root, name):
    data = (root / (name + ".json")).read_bytes()
    p = json.loads(data)
    links = json.loads((root / (name + "-links.json")).read_text("utf8"))
    export = (root / (name + ".md")).read_bytes()
    listed = {(l["fact"], l["evidence"], l["source"], l["page"]) for l in links["links"]}
    seen = set()
    papers = {d["id"]: SOURCES[d["digest"]] for d in p["papers"]}
    for doc in p["papers"]:
        path = CACHE / "quality22" / (papers[doc["id"]] + ".pdf")
        if sha256(path.read_bytes()).hexdigest() != doc["digest"]:
            raise ValueError(f"Changed local input {path.name}")
    refs = {e["id"]: e for e in p["evidence"]}
    keys = {p["id"], p["run_id"]}
    counts = Counter()
    facts = []
    for fact in p["insights"]:
        row = {k: fact[k] for k in ("id", "origin", "status", "changed", "version")}
        keys.add(fact["id"])
        counts[fact["origin"]] += 1
        row["text_sha256"] = sha256(fact["text"].encode()).hexdigest()
        row["sources"] = []
        for eid in fact["evidence_ids"]:
            keys.add(eid)
            e = refs[eid]
            src = papers[e["paper_id"]]
            seen.add((fact["id"], eid, src, e["page"]))
            entry = dict(evidence=eid, source=src, page=e["page"], kind=e["kind"])
            if e["kind"] == "text":
                path = CACHE / "quality22" / (src + ".pdf")
                texts = fact.get("passages") or [e["text"]]
                entry["in_pdf_box"] = all(check_text(path, e["page"], e["bbox"], t) for t in texts)
                counts["match" if entry["in_pdf_box"] else "unmatched"] += 1
            row["sources"].append(entry)
        facts.append(row)
    if seen != listed or links["run"] != p["run_id"]:
        raise ValueError(f"Browser links disagree with snapshot {name}")
    if any(k not in export.decode("utf8") for k in keys):
        raise ValueError(f"Run, fact or evidence ID missing from Markdown {name}")
    print(name, "clicked", len(seen), dict(counts))
    return dict(
        project=p["id"], run=p["run_id"], topic=p["topic"], settings=p["settings"], budget=p["budget"],
        snapshot_sha256=sha256(data).hexdigest(), markdown_sha256=sha256(export).hexdigest(),
        counts=counts, links=len(seen), facts=facts,
    )


if __name__ == "__main__":
    label = os.environ["PAPERLENS_E2E_RUN"]
    if not re.fullmatch(r"[\w-]+", label):
        raise ValueError("Invalid acceptance run label")
    folder = CACHE / "agent-browser" / label
    output = {k: audit(folder, k) for k in ("quant", "added", "forecast", "image", "energy")}
    output["local_directory"] = ".local/agent-browser/" + label
    output["screenshots_sha256"] = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.png"))}
    (folder / "audit.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
