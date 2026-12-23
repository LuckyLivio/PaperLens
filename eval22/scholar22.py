"""Replay the 2.1 ScholarQA-CS input catalog only. No network, model or scoring."""

import json
from hashlib import sha256
from pathlib import Path

from research.documents import abstract_cards

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("scholar22_manifest.json")
QUESTIONS = ROOT / "general_eval/scholar_cs.jsonl"
CATALOG = ROOT / ".local/agent21/scholar_corpus.jsonl"


def _rows(path, expected):
    if not path.exists():
        raise FileNotFoundError(f"缺少已固定的输入 {path.name}，请参阅 eval22/SCHOLAR22.md")
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"输入指纹不一致，禁止替换来源 · {path.name}")
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def rubrics():
    """The original expert rubric, weights and case metadata, for post-run assessment only."""
    manifest = json.loads(MANIFEST.read_text("utf8"))
    items = _rows(QUESTIONS, manifest["questions_sha256"])
    return {q["id"]: q for q in items}


def batches():
    """Yield papers, pool and {id, topic}, one isolated eight-paper catalog per question."""
    manifest = json.loads(MANIFEST.read_text("utf8"))
    catalogs = _rows(CATALOG, manifest["catalog_sha256"])
    questions = rubrics()
    for case, entry in zip(manifest["cases"], catalogs, strict=True):
        qid = case["id"]
        q = questions[qid]
        papers = entry["papers"]
        if entry["id"] != qid or [p["id"] for p in papers] != case["paper_ids"]:
            raise ValueError(f"文献顺序与原始检索池不符 · {qid}")
        pool = [e for p in papers for e in abstract_cards(p)]
        signature = sha256("\n".join(e["id"] for e in pool).encode()).hexdigest()
        if len(pool) != case["num_cards"] or signature != case["ordered_cards_sha256"]:
            raise ValueError(f"摘要证据顺序或原文发生变化 · {qid}")
        yield papers, pool, {"id": qid, "topic": q["topic"]}


def corpus(qid=None):
    """Return the catalog inventory, optionally restricted to one question.

    Use batches() for paired evaluation. Searching the global inventory would
    change the document pool and therefore invalidate the same-source comparison.
    """
    papers, pool, questions = [], [], []
    for docs, cards, q in batches():
        if qid is None or q["id"] == qid:
            papers.extend(docs)
            pool.extend(cards)
            questions.append(q)
    if not questions:
        raise KeyError(qid)
    return papers, pool, questions


if __name__ == "__main__":
    for docs, blocks, item in batches():
        print(item["id"], len(docs), "abstracts", len(blocks), "cards")
