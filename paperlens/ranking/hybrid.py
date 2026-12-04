"""Fixed-budget retrieval over the same reconstructed PDF paragraph IDs."""

from math import isfinite


HYBRID = "paperrank-hybrid"
CONTROL = "qwen-hybrid"
HYBRID_METHODS = (HYBRID, CONTROL)
RRF_K = 60


def fuse_ranks(lexical_ids, semantic_ids, budget, *, k=RRF_K):
    """Reciprocal rank fusion; one vote per retriever and paragraph ID."""
    if budget < 1 or k <= 0:
        raise ValueError("Candidate budget and RRF constant must be positive")
    lexical = {pid: rank for rank, pid in enumerate(dict.fromkeys(lexical_ids), 1)}
    semantic = {pid: rank for rank, pid in enumerate(dict.fromkeys(semantic_ids), 1)}
    rows = []
    for pid in lexical.keys() | semantic.keys():
        ranks = (lexical.get(pid), semantic.get(pid))
        score = sum(1 / (k + rank) for rank in ranks if rank is not None)
        rows.append({"paragraph_id": pid, "bm25_rank": ranks[0], "semantic_rank": ranks[1], "rrf_score": score})
    rows.sort(key=lambda row: (-row["rrf_score"], row["paragraph_id"]))
    return [row | {"fusion_rank": i} for i, row in enumerate(rows[:budget], 1)]


def rerank_rows(fused, scores):
    """Use only joint-encoder scores for the final order; ties retain fusion order."""
    rows = []
    for row, score in zip(fused, scores, strict=True):
        if not isfinite(score):
            raise ValueError("The reranker produced a non-finite score")
        rows.append(row | {"reranker_score": float(score)})
    rows.sort(key=lambda row: (-row["reranker_score"], row["fusion_rank"]))
    return [row | {"final_rank": i} for i, row in enumerate(rows, 1)]


def search_hybrid(stable, uniform, scorer, query, paragraphs, method, *, budget, instruction, limit):
    if method not in HYBRID_METHODS:
        raise ValueError("Unknown hybrid retrieval method")
    if not paragraphs:
        return {"results": [], "shortlist_count": 0}
    count = len(paragraphs)
    texts = {p.id: p.text for p in paragraphs}
    if len(texts) != count:
        raise ValueError("Duplicate paragraph ID in document")
    lexical = [pid for pid, _ in stable.rank(query, paragraphs, "bm25", count)]
    if method == HYBRID:
        compared = uniform.compare(stable, query, paragraphs, count)
        semantic = [hit["paragraph_id"] for hit in compared["results"]]
    else:
        semantic = [pid for pid, _ in stable.rank(query, paragraphs, "qwen", count)]
    fused = fuse_ranks(lexical, semantic, budget)
    scores = scorer.score(query, [texts[row["paragraph_id"]] for row in fused], instruction=instruction)
    ordered = rerank_rows(fused, scores)
    return {"results": [
        {"paragraph_id": row["paragraph_id"], "score": row["reranker_score"],
         "retrieval": {key: value for key, value in row.items() if key != "paragraph_id"}}
        for row in ordered[:limit]
    ], "shortlist_count": len(fused)}
