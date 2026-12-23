"""Shared trained ranker, with an optional exact PostgreSQL shortlist for long PDFs."""

import os
import re
from threading import RLock

from paperlens.app import QWEN_REVISION
from paperlens.rank_v2.runtime import ExperimentalRanker
from paperlens.ranking.features import Paragraph
from paperlens.ranking.hybrid import fuse_ranks
from paperlens.ranking.runtime import Ranker, create_encoder

from . import CACHE, ROOT
from .checks import FACETS, MEASURE, numeric, relevant, terms, words

EMBED = os.getenv("PAPERLENS_QWEN_DIR") or CACHE / "models" / f"Qwen3-Embedding-0.6B-{QWEN_REVISION}"
stable = Ranker(ROOT / "artifacts/model", EMBED)
model = ExperimentalRanker(ROOT / "artifacts/v2/models", "challenger.json")
gpu = RLock()


def rank(query, rows, ranker, index=None):
    if not rows:
        return []
    blocks = {e["id"]: e for e in rows}
    paragraphs = [Paragraph(e["id"], e["text"], (), str(e["page"])) for e in rows]
    with gpu:
        if ranker == "bm25":
            return [blocks[i] | dict(score=s) for i, s in stable.rank(query, paragraphs, "bm25", len(rows))]
        if stable.encoder is None:
            stable.encoder = create_encoder(stable._metadata(), stable.model_dir, EMBED)
            stable.encoder.batch_size = 12
        if index:
            vecs = stable.encoder.encode([p.text for p in paragraphs])
            q = stable.encoder.encode([query], query=True)[0]
            nearest = index(query, rows, vecs, q)
            if len(rows) > 64:
                lex = [i for i, _ in stable.rank(query, paragraphs, "bm25", 64)]
                shortlist = {x["paragraph_id"] for x in fuse_ranks(lex, nearest, 64)}
                paragraphs = [p for p in paragraphs if p.id in shortlist]
        results = model.compare(stable, query, paragraphs, len(paragraphs))["results"]
        return [
            blocks[r["paragraph_id"]] | dict(score=r["score"], cosine=r["comparison"]["qwen_cosine"])
            for r in results
        ]


def choose(topic, ranked, k, simple=False):
    """Return a bounded pool. Deduplicate within papers while retaining independent sources."""
    if simple:
        return ranked[:k]
    unique, seen = [], set()
    for e in ranked:
        token = " ".join(e["text"].lower().split())
        if token in seen:
            continue
        seen.add(token)
        unique.append(e)
    return unique[:k]


def analyze(topic, rows, simple=False):
    if not rows or simple:
        return rows[:1]
    if MEASURE.search(topic):
        # Prefer evidence mentioning both the metric and its conditions.
        def support(e):
            return (
                relevant(topic, e),
                any("." in n or "%" in n for n in numeric(e["text"])),
                bool(numeric(e["text"])),
                len(terms(topic) & words(e["text"])),
                e["score"],
            )

        return [max(rows, key=support)]
    relevant_rows = [e for e in rows if relevant(topic, e)]
    if not relevant_rows:
        return rows[:1]
    chosen = [relevant_rows[0]]
    for pattern in FACETS.values():
        candidate = next((e for e in relevant_rows if re.search(pattern, e["text"], re.I)), None)
        if candidate and candidate not in chosen:
            chosen.append(candidate)
    return chosen[:3]
