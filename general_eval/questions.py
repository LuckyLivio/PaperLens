"""Source-first QA annotations. Each target is checked against its specific source block."""
from pathlib import Path
import json
import sys

from .corpus import BASE, DEV, TEST, save

DOMAINS = {
    "machine_learning":"pruning conformal gnn",
    "robotics":"robotics",
    "computer_vision":"segmentation vision-transformers detection",
    "natural_language_processing":"summary translation retrieval grammar",
    "systems_databases":"database storage parallel",
    "acoustics":"sound speech",
    "scientific_computing":"pde",
    "astronomy":"astronomy",
}


def build(split):
    groups=DEV if split=="dev" else TEST
    papers={p["id"]:p for p in map(json.loads,(BASE/f"{split}_papers.jsonl").read_text(encoding="utf-8").splitlines())}
    rows=[]
    for line in (BASE/f"{split}.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        group,kind,topic,criterion,*spec=line.split("|")
        ids=groups[group].split()
        refs=[]
        for target in spec:
            letter,index,value=target.split(":",2)
            pid=ids["abc".index(letter)] if letter in {"a","b","c"} else letter
            b=papers[pid]["blocks"][int(index)]
            answer,*aliases=value.split(";")
            if answer.casefold() not in b["text"].casefold():
                raise ValueError((group, pid, answer, b["text"]))
            refs.append(dict(paper_id=pid,quote=b["text"],answer=answer,
                             aliases=aliases,page=b["page"],kind=b["kind"]))
        assert (len({r["paper_id"] for r in refs})>=2 if kind!="unanswerable" else not refs)
        assert kind in {"fact","numeric","comparison","survey","conflict","unanswerable"}
        domain=next(k for k,v in DOMAINS.items() if group in v.split())
        rows.append(dict(id=f"{split}-{len(rows)+1:02d}",topic=topic,domain=domain,
                         cluster=group,kind=kind,refs=refs,rubric=[criterion]))
    assert len(set(r["topic"] for r in rows))==len(rows)
    save(split+".jsonl",rows)


if __name__=="__main__":
    build(sys.argv[1])
