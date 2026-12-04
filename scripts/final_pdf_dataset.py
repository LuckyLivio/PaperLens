"""Freeze the final independent PDF manifest and development question IDs."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import tarfile

import pymupdf

from paperlens.ranking.qasper import file_digest, load_json
from scripts.pdf_dataset_v3 import atomic_json, now, source_title
from scripts.pdf_dataset_v4 import BASE, CACHE, REV, ROOT, SOURCE, assets, gold_regions, historical_ids

OUT = ROOT / "artifacts/final/benchmark"
PDF_CACHE = CACHE.parent / "pdf-domain-final"


def order_key(value):
    return sha256(("phase12/" + value).encode()).hexdigest()


def freeze(extend):
    dest = OUT / ("holdout.json" if extend else "manifest.json")
    if dest.exists():
        raise FileExistsError(dest)
    assets(CACHE)
    ids, titles, hashes = historical_ids(CACHE)
    previous_manifests = ("artifacts/v4/external_manifest.json", "artifacts/v5/new_manifest.json")
    for name in previous_manifests:
        for record in load_json(ROOT / name)["splits"]["holdout"]:
            ids.add(record["paper_id"])
            titles.add(source_title(record["title"]))
            hashes.add(record["pdf_sha256"])
    groups = defaultdict(list)
    for number, line in enumerate((CACHE / "SciEGQA_Bench.jsonl").read_text("utf8").splitlines()):
        question = json.loads(line)
        text_only = all(kind.lower() == "text" for page in question["subimg_type"] for kind in page)
        if question["category"] in {"cs", "eess", "stat"} and text_only:
            groups[question["doc_name"]].append((number, question))
    selected = load_json(OUT / "manifest.json")["splits"]["holdout"] if extend else []
    ids.update(p["paper_id"] for p in selected)
    max_pages = 18 if extend else 14
    papers = PDF_CACHE / "papers"
    papers.mkdir(parents=True, exist_ok=True)
    with tarfile.open(CACHE / "PDF.tar", "r:") as archive:
        members = {Path(m.name).stem.split("_", 1)[0]: m for m in archive.getmembers()
                   if m.isfile() and m.name.endswith(".pdf")}
        for pid in sorted(groups, key=order_key):
            if pid in ids or pid not in members or len(groups[pid]) < 3:
                continue
            member = members[pid]
            title = Path(member.name).stem.split("_", 1)[1].replace("_", " ")
            data = archive.extractfile(member).read()
            digest = sha256(data).hexdigest()
            with pymupdf.open(stream=data, filetype="pdf") as doc:
                if (not 4 <= len(doc) <= max_pages or digest in hashes or source_title(title) in titles
                        or source_title(doc.metadata.get("title") or title) in titles):
                    continue
                pdf = papers / (pid + ".pdf")
                if pdf.exists() and file_digest(pdf) != digest:
                    raise ValueError("Local PDF differs from official archive")
                if not pdf.exists():
                    pdf.write_bytes(data)
                questions = [{"id": f"sciegqa-{n}", "text": q["query"], "answer": q["answer"],
                              "status": "answerable", "evidence": gold_regions(doc, q, pid),
                              "source_row_zero_based": n}
                             for n, q in sorted(groups[pid], key=lambda item: order_key(item[1]["query"]))[:4]]
                selected.append({"paper_id": pid, "pdf_sha256": digest, "pdf_path": str(pdf), "pages": len(doc),
                                 "title": title, "archive_member": member.name, "questions": questions})
                ids.add(pid)
                titles.add(source_title(title))
                hashes.add(digest)
            if len(selected) == 4:
                break
    dev_file = ROOT / "artifacts/v3/manifest.json"
    development = {p["paper_id"]: [q["id"] for q in p["questions"] if q["status"] == "answerable"]
                   for p in load_json(dev_file)["splits"]["dev"]}
    atomic_json(dest, {"frozen_utc": now(), "source": BASE, "revision": REV, "source_hashes": SOURCE,
                       "protocol_sha256": file_digest(OUT / "protocol.md"), "prior_manifests_sha256":
                       {name: file_digest(ROOT / name) for name in previous_manifests},
                       "extension_protocol_sha256": file_digest(OUT / "extension.md") if extend else None,
                       "initial_manifest_sha256": file_digest(OUT / "manifest.json") if extend else None,
                       "development_manifest_sha256": file_digest(dev_file), "development_qids": development,
                       "splits": {"holdout": selected}})
    print("Development:", len(development), sum(map(len, development.values())))
    print("Holdout:", [(p["paper_id"], p["pages"], len(p["questions"])) for p in selected])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--extend", action="store_true")
    freeze(parser.parse_args().extend)
