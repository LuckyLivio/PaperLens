"""Fetch a bounded CPU-only paper pool for the separate ScholarQA-CS pilot."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter

from research.literature import search
from .corpus import BASE

LOCAL = BASE.parent / ".local/agent21"
OUT = LOCAL / "scholar_corpus.jsonl"
REPORT = BASE.parent / "artifacts/general_eval/scholar_sources.json"
SOURCES = ["arxiv", "crossref"]
SEARCH_LIMIT = 16
INCLUDE_LIMIT = 8
# Topic rewrites from the prompts. No rubric facts, answer keys, or paper IDs.
QUERIES = {
    "scholar-000": ("python type inference and datasets", "type inference for Python"),
    "scholar-032": ("ontology for automatic text summarization", "ontology text summarization and learning"),
    "scholar-039": ("citation graph language models scientific", "citation graph for language models"),
    "scholar-062": ("large language models robot planning", "LLMs for robot task planning"),
    "scholar-108": ("active learning large language models", "active learning fine-tuning language models"),
}


def keys(p):
    title = re.sub(r"\W+", "", p["title"].casefold())
    return {"title:" + title} | {k + ":" + p[k].casefold() for k in ("id","doi") if p.get(k)}


def digest(data):
    return sha256(data).hexdigest()


def restore(log):
    """Resolve the frozen list, allowing no substitution if the sources drift."""
    if OUT.exists():
        data = OUT.read_bytes()
        if digest(data) != log["corpus_sha256"]:
            raise ValueError("The existing local pool differs from the source manifest")
        print("Local pool matches manifest", digest(data))
        return
    rows = []
    for case in log["cases"]:
        papers = []
        candidates = {}
        for step in case["searches"]:
            result = search(step["query"], limit=log["search_limit"], sources=log["sources"])
            print(case["id"], "replay", result["errors"])
            candidates.update({p["id"]:p for p in result["papers"]})
        for ref in case["retained"]:
            def matches(paper):
                return bool(paper and paper["id"]==ref["id"] and paper["title"]==ref["title"]
                            and digest(paper["abstract"].encode())==ref["abstract_sha256"])
            p = candidates.get(ref["id"])
            if not matches(p):
                identifier = ref["url"].split("/abs/")[-1] if ref["source"]=="arxiv" else ref["doi"]
                result = search(identifier, limit=1, sources=[ref["source"]])
                p = next(iter(result["papers"]),None)
                if not matches(p):
                    raise ValueError(f"Unresolved or changed record {ref['id']}. {result['errors']}")
            papers.append(p)
        rows.append(dict(id=case["id"],papers=papers))
    data = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows).encode()
    if digest(data) != log["corpus_sha256"]:
        raise ValueError("Source metadata changed. Strict reconstruction failed.")
    OUT.write_bytes(data)
    print("Restored", len(rows), "cases", digest(data))


def build():
    LOCAL.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    if REPORT.exists():
        return restore(json.loads(REPORT.read_bytes()))
    if OUT.exists():
        raise FileExistsError("No source report. Preserve the existing local pool.")
    seen = set()
    for split in ("dev", "test"):
        for p in map(json.loads, (BASE/f"{split}_papers.jsonl").read_text(encoding="utf8").splitlines()):
            seen.update(keys(p))
    log = dict(started=datetime.now(timezone.utc).isoformat(), sources=SOURCES,
               search_limit=SEARCH_LIMIT, include_limit=INCLUDE_LIMIT, cases=[])
    rows = []
    for qid, queries in QUERIES.items():
        chosen = []
        case = dict(id=qid, searches=[], retained=[])
        log["cases"].append(case)
        for query in queries:
            if len(chosen)>=INCLUDE_LIMIT:
                break
            start = perf_counter()
            try:
                result = search(query, limit=SEARCH_LIMIT, sources=SOURCES)
            except Exception as exc:
                result = dict(errors=[type(exc).__name__], papers=[], calls=None, cache_hits=None)
            dropped = Counter()
            case["searches"].append(dict(query=query, seconds=round(perf_counter()-start,3),
                calls=result["calls"], cache_hits=result["cache_hits"], errors=result["errors"],
                returned=[p["id"] for p in result["papers"]], excluded=dropped))
            for rank, p in enumerate(result["papers"],1):
                if len(chosen)>=INCLUDE_LIMIT:
                    dropped["capacity"] += 1
                elif not p["abstract"].strip():
                    dropped["metadata_only"] += 1
                elif keys(p) & seen:
                    dropped["duplicate_or_overlap"] += 1
                else:
                    chosen.append(p)
                    seen.update(keys(p))
                    case["retained"].append(dict(
                        **{k:p[k] for k in ["id","title","year","url","doi","source","license"]},
                        abstract_sha256=digest(p["abstract"].encode()), rank=rank, search=len(case["searches"])))
            print(qid, query, result["errors"], len(chosen), flush=True)
        rows.append(dict(id=qid, papers=chosen))
    data = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows).encode()
    OUT.write_bytes(data)
    log.update(finished=datetime.now(timezone.utc).isoformat(), corpus_sha256=digest(data))
    REPORT.write_bytes((json.dumps(log,ensure_ascii=False,indent=2)+"\n").encode())


if __name__ == "__main__":
    build()
