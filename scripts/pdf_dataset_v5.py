"""Freeze the Phase 11 source PDFs and official human-labelled evidence without reading rankings."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import tarfile
import pymupdf

from scripts.pdf_dataset_v4 import CACHE, ROOT, REV, SOURCE, BASE, assets, historical_ids, gold_regions
from scripts.pdf_dataset_v3 import atomic_json, now, source_title
from paperlens.ranking.qasper import load_json, file_digest

OUT = ROOT / "artifacts/v5"

def key(value):
    return sha256(("phase11/" + value).encode()).hexdigest()

def freeze():
    path = OUT / "new_manifest.json"
    if path.exists():
        raise FileExistsError(path)
    assets(CACHE)
    pids, titles, hashes = historical_ids(CACHE)
    old = load_json(ROOT / "artifacts/v4/external_manifest.json")["splits"]["holdout"]
    for p in old:
        pids.add(p["paper_id"])
        hashes.add(p["pdf_sha256"])
        titles.add(source_title(p["title"]))
    grouped = defaultdict(list)
    for n,line in enumerate((CACHE / "SciEGQA_Bench.jsonl").read_text(encoding="utf8").splitlines()):
        q = json.loads(line)
        if q["category"] in {"cs","eess","stat"} and all(x.lower()=="text" for page in q["subimg_type"] for x in page):
            grouped[q["doc_name"]].append((n,q))
    selected = []
    dest = CACHE.parent / "pdf-domain-v5" / "papers"
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(CACHE/"PDF.tar", "r:") as arc:
        members = {Path(m.name).name.split("_",1)[0]:m for m in arc.getmembers() if m.isfile() and m.name.endswith(".pdf")}
        for pid in sorted(grouped, key=key):
            if pid in pids or pid not in members or len(grouped[pid])<3:
                continue
            member = members[pid]
            data = arc.extractfile(member).read()
            digest = sha256(data).hexdigest()
            title = Path(member.name).stem.split("_",1)[1].replace("_"," ")
            with pymupdf.open(stream=data,filetype="pdf") as doc:
                if digest in hashes or source_title(title) in titles or source_title(doc.metadata.get("title") or title) in titles or not 4<=len(doc)<=14:
                    continue
                pdf = dest/(pid+".pdf")
                if pdf.exists() and file_digest(pdf)!=digest:
                    raise ValueError("Existing file collision")
                if not pdf.exists():
                    pdf.write_bytes(data)
                questions = [{"id":f"sciegqa-{n}","text":q["query"],"answer":q["answer"],"status":"answerable",
                    "evidence":gold_regions(doc,q,pid),"source_row_zero_based":n}
                    for n,q in sorted(grouped[pid],key=lambda item:key(item[1]["query"]))[:3]]
                selected.append({"paper_id":pid,"pdf_sha256":digest,"pdf_path":str(pdf),"pages":len(doc),
                    "title":title,"archive_member":member.name,"questions":questions})
            if len(selected)==3:
                break
    atomic_json(path,{"frozen_utc":now(),"source":BASE,"revision":REV,"source_hashes":SOURCE,
        "protocol_sha256":file_digest(ROOT/"benchmarks/v5/protocol.md"),"splits":{"holdout":selected},
        "excluded_phase10":[p["paper_id"] for p in old],"historical_questions_sha256":file_digest(ROOT/"artifacts/v4/external_manifest.json")})
    print([(p["paper_id"],p["pages"],len(p["questions"])) for p in selected],flush=True)
if __name__=="__main__":
    freeze()
