"""Freeze a text-evidence subset of the official human-annotated SciEGQA benchmark."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import tarfile
from urllib.request import urlopen

import pymupdf

from .pdf_dataset_v3 import atomic_json, now, source_title
from paperlens.ranking.qasper import file_digest, input_paths, load_json

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("E:/PaperLensCache/pdf-domain-v4")
OUT = ROOT / "artifacts/v4"
REV = "9bdca77be633cc3259d7e3739d35b38ab00bf5d9"
BASE = f"https://huggingface.co/datasets/Yuwh07/SciEGQA-Bench/resolve/{REV}/"
SOURCE = {
    "PDF.tar": "d15569aefec7339ebd360a19d946b384b5ced07b8ffda941f0dfa3494b9f7a16",
    "SciEGQA_Bench.jsonl": "338b701830495b984acca753e5b5065b35a7566c308f2d5c81f76b8401a3053f",
}


def order_key(value):
    return sha256(("phase10/20261204/" + value).encode()).hexdigest()


def assets(cache):
    cache.mkdir(parents=True, exist_ok=True)
    for name, digest in SOURCE.items():
        path = cache / name
        if not path.is_file():
            part = path.with_suffix(".partial")
            with urlopen(BASE + name, timeout=45) as source, part.open("wb") as target:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    target.write(chunk)
            if file_digest(part) != digest:
                raise ValueError(f"Downloaded bytes differ for {name}")
            part.replace(path)
        if file_digest(path) != digest:
            raise ValueError(f"Cached bytes differ for {name}")


def historical_ids(cache):
    sources = input_paths(cache.parent / "qasper")
    historic = [json.loads(path.read_text(encoding="utf-8")) for path in sources.values()]
    ids = {pid for split in historic for pid in split}
    titles = {source_title(p["title"]) for split in historic for p in split.values()}
    pdf_digests = {p.stem for p in (ROOT / ".local/library/pdf").glob("*.pdf")}
    old_pdfs = load_json(ROOT / "artifacts/v3/manifest.json")
    pdf_digests.update(p["pdf_sha256"] for split in old_pdfs["splits"].values() for p in split)
    smoke = load_json(ROOT / "benchmarks/pdf_regression_v2.json")
    pdf_digests.update(d["sha256"] for d in smoke["documents"])
    ids.add("2406.09414")
    return ids, titles, pdf_digests


def gold_regions(doc, row, pid):
    found = {}
    for number, boxes in zip(row["evidence_page"], row["rel_bbox"], strict=True):
        for box in boxes:
            coords = [v / 1000 for v in box]
            identifier = f"{pid}/{number}/" + ",".join(f"{p:.7f}" for p in coords)
            if identifier in found:
                continue
            text = ""
            if (1 <= number <= len(doc) and len(coords) == 4 and
                    0 <= coords[0] < coords[2] <= 1 and 0 <= coords[1] < coords[3] <= 1):
                page = doc[number - 1]
                words = []
                for *bounds, token, _block, _line, _word in page.get_text("words"):
                    rect = pymupdf.Rect(*bounds) * page.rotation_matrix
                    x = (rect.x0 + rect.x1) / (2 * page.rect.width)
                    y = (rect.y0 + rect.y1) / (2 * page.rect.height)
                    if coords[0] <= x <= coords[2] and coords[1] <= y <= coords[3]:
                        words.append(token)
                text = " ".join(words)
            verified = len(text.split()) >= 8
            found[identifier] = {"id": identifier, "text": text, "annotated_page": number,
                "annotated_bbox": coords, "mapping_status": "matched" if verified else "unverified",
                "locations": [{"page_index": number - 1, "bbox": coords}] if verified else []}
    if not found:
        raise ValueError("Human-labeled example missing its source region")
    return list(found.values())


def freeze(cache=CACHE, out=OUT):
    dest = out / "external_manifest.json"
    if dest.is_file():
        raise FileExistsError(dest)
    assets(cache)
    records = [json.loads(x) for x in (cache / "SciEGQA_Bench.jsonl").read_text(encoding="utf8").splitlines()]
    by_id = defaultdict(list)
    for index, row in enumerate(records):
        by_id[row["doc_name"]].append((index, row))
    ids, titles, pdf_digests = historical_ids(cache)
    selected, audit = [], []
    with tarfile.open(cache / "PDF.tar", "r:") as archive:
        pdfs = {Path(m.name).name.split("_", 1)[0]: m for m in archive.getmembers()
                if m.isfile() and m.name.lower().endswith(".pdf")}
        for pid in sorted(by_id, key=order_key):
            grouped = by_id[pid]
            expressions = [(k, q) for k, q in grouped if all(
                x.lower() == "text" for page in q["subimg_type"] for x in page)]
            category = grouped[0][1]["category"]
            note = {"paper_id": pid, "category": category, "all_questions": len(grouped),
                    "text_only_questions": len(expressions)}
            audit.append(note)
            if category not in {"cs", "eess", "stat"} or len(expressions) < 3:
                note["status"] = "outside_topic_or_question_count"
                continue
            if len(selected) == 10:
                note["status"] = "after_target"
                continue
            member = pdfs.get(pid)
            if not member:
                note["status"] = "no_paired_pdf"
                continue
            data = archive.extractfile(member).read()
            digest = sha256(data).hexdigest()
            with pymupdf.open(stream=data, filetype="pdf") as doc:
                title = Path(member.name).stem.split("_", 1)[1].replace("_", " ")
                if (pid in ids or digest in pdf_digests or source_title(title) in titles or
                        source_title(doc.metadata.get("title") or title) in titles):
                    note["status"] = "historical_overlap"
                    continue
                note["pages"] = len(doc)
                if not 4 <= len(doc) <= 22:
                    note["status"] = "outside_page_budget"
                    continue
                path = cache / "papers" / f"{pid}.pdf"
                path.parent.mkdir(exist_ok=True)
                if path.exists() and file_digest(path) != digest:
                    raise ValueError(f"Unexpected existing PDF bytes for {pid}")
                if not path.exists():
                    path.write_bytes(data)
                questions = [{"id": f"sciegqa-{index}", "source_row_zero_based": index,
                    "text": q["query"], "answer": q["answer"], "status": "answerable",
                    "evidence": gold_regions(doc, q, pid)}
                    for index, q in sorted(expressions, key=lambda pair: order_key(pair[1]["query"]))[:4]]
                selected.append({"paper_id": pid, "title": title, "category": category, "pages": len(doc),
                    "pdf_sha256": digest, "pdf_path": str(path), "archive_member": member.name,
                    "paper_source": f"https://arxiv.org/abs/{pid}", "questions": questions})
                pdf_digests.add(digest)
                note["status"] = "selected"
    questions = [q for paper in selected for q in paper["questions"]]
    stats = {"papers": len(selected), "questions": len(questions),
             "regions": dict(Counter(e["mapping_status"] for q in questions for e in q["evidence"])),
             "papers_checked_against_official_qasper_ids": len(ids) - 1,
             "papers_checked_against_normalized_qasper_titles": len(titles)}
    atomic_json(dest, {"created_utc": now(), "protocol_sha256": file_digest(ROOT / "benchmarks/v4/protocol.md"),
        "source": BASE, "revision": REV, "source_sha256": SOURCE, "stats": stats, "paper_audit": audit,
        "annotation": "SciEGQA benchmark human questions and regions; PDF word-center text is automatic",
        "splits": {"holdout": selected}})
    print(json.dumps(stats), file_digest(dest), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=CACHE)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    freeze(args.cache, args.out)
