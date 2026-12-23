"""Verify content hashes and report coverage without invoking a model."""
import argparse
from collections import Counter
import hashlib
import json

from .corpus import BASE, CACHE, LICENSE, record

MANIFEST = BASE.parent / "artifacts/general_eval/dataset.json"


def read(split):
    return list(map(json.loads, (BASE/f"{split}.jsonl").read_text(encoding="utf8").splitlines()))


def summarize(split, verify_pdf):
    questions, papers = read(split), read(split+"_papers")
    if verify_pdf:
        for p in papers:
            if not (CACHE/(p["id"]+".pdf")).is_file() or record(p["id"]) != p:
                raise ValueError(f"Missing or changed source for {p['id']}")
    return dict(
        questions=len(questions),
        domains=Counter(q["domain"] for q in questions),
        clusters=Counter(q["cluster"] for q in questions),
        kinds=Counter(q["kind"] for q in questions),
        cited_papers_per_question=Counter(len({r["paper_id"] for r in q["refs"]}) for q in questions),
        reference_facts=Counter(r["kind"] for q in questions for r in q["refs"]),
        papers=len(papers),
        years=Counter(p["year"] for p in papers),
        layouts=Counter(label for p in papers for label in p["layout"]),
        blocks=Counter(b["kind"] for p in papers for b in p["blocks"]),
    )


def bibliography():
    entries = ["# Corpus attribution", "",
               f"Excerpts are licensed under [CC BY 4.0]({LICENSE}). "
               "They have been selected, split into blocks and normalized for retrieval. "
               "Original rights remain with the respective authors or publishers. "
               "ACL publications are copyright of the Association for Computational Linguistics."]
    for split, title in (("dev","Development"),("test","Held out")):
        entries.extend(["",f"## {title}", ""])
        for p in read(split+"_papers"):
            entries.append(f'- `{p["id"]}` {", ".join(p["authors"])} ({p["year"]}). '
                           f'[{p["title"]}]({p["url"]}). {p["publication"]}.')
    return ("\n".join(entries)+"\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-pdf",action="store_true",help="Re-extract all cached publications")
    args = parser.parse_args()
    files = ("dev.jsonl","dev_papers.jsonl","test.jsonl","test_papers.jsonl","scholar_cs.jsonl")
    stats = dict(sha256={name:hashlib.sha256((BASE/name).read_bytes()).hexdigest() for name in files})
    for split in ("dev","test"):
        stats[split] = summarize(split,args.verify_pdf)
    for path,data in ((MANIFEST,(json.dumps(stats,indent=2,sort_keys=True)+"\n").encode()),
                      (BASE/"SOURCES.md",bibliography())):
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f"Does not match frozen {path.name}")
        else:
            path.write_bytes(data)
        print("Verified", path.name)


if __name__ == "__main__":
    main()
