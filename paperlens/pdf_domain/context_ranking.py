"""Rank structural evidence either throughout retrieval or only at joint scoring."""

from collections import defaultdict

from paperlens.ranking import Paragraph
from paperlens.ranking.cross_encoder import PAIR_FORMAT, QwenReranker
from paperlens.ranking.hybrid import HYBRID, HYBRID_METHODS, fuse_ranks, rerank_rows, search_hybrid


def _paragraphs(rows):
    return [Paragraph(row["paragraph_id"], row["text"], tuple(row["section_path"]), row["section_id"])
            for row in rows]


class _CheckedScorer:
    def __init__(self, scorer):
        self.scorer = scorer

    def score(self, query, passages, *, instruction):
        model = self.scorer
        if isinstance(model, QwenReranker) and passages:
            model.load()
            inputs = [PAIR_FORMAT.format(instruction=instruction, query=query, document=p) for p in passages]
            ids = model.tokenizer(inputs, truncation=False, return_attention_mask=False, verbose=False)["input_ids"]
            room = model.max_length - len(model.prefix) - len(model.suffix)
            if any(len(row) > room for row in ids):
                raise ValueError("Question and full evidence exceed the reranker input limit. Shorten the question.")
        return model.score(query, passages, instruction=instruction)


def rank_context_hybrid(query, base, assembled, method, *, ranker, uniform, scorer, config, strategy, limit=30):
    """Both stages use the same budget, passage text, checkpoint, instruction and yes/no scoring."""
    if method not in HYBRID_METHODS:
        raise ValueError("Expected a hybrid retrieval method")
    scorer = _CheckedScorer(scorer)
    budget, instruction = config["budget"], config["instruction"]
    if strategy == "before_recall":
        return search_hybrid(ranker, uniform, scorer, query, _paragraphs(assembled), method,
                             budget=budget, instruction=instruction, limit=limit)
    if strategy != "before_rerank":
        raise ValueError("Unknown context assembly strategy")
    texts = {row["paragraph_id"]: row["text"] for row in assembled}
    if len(texts) != len(assembled):
        raise ValueError("Evidence IDs must be unique")
    targets = defaultdict(list)
    for unit in assembled:
        uid = unit["paragraph_id"]
        for anchor in dict.fromkeys(unit.get("assembly_anchor_ids", [uid])):
            targets[anchor].append(uid)
    candidates = _paragraphs(base)
    if not candidates:
        return {"results": [], "shortlist_count": 0}
    count = len(candidates)
    lexical = [pid for pid, _ in ranker.rank(query, candidates, "bm25", count)]
    if method == HYBRID:
        compared = uniform.compare(ranker, query, candidates, count)
        semantic = [hit["paragraph_id"] for hit in compared["results"]]
    else:
        semantic = [pid for pid, _ in ranker.rank(query, candidates, "qwen", count)]
    shortlist = {}
    for anchor in fuse_ranks(lexical, semantic, count):
        anchor_id = anchor["paragraph_id"]
        for uid in targets[anchor_id]:
            if uid not in shortlist:
                shortlist[uid] = anchor | {"paragraph_id": uid, "anchor_id": anchor_id,
                                           "anchor_fusion_rank": anchor["fusion_rank"],
                                           "fusion_rank": len(shortlist) + 1}
            if len(shortlist) == budget:
                break
        if len(shortlist) == budget:
            break
    scores = scorer.score(query, [texts[uid] for uid in shortlist], instruction=instruction)
    ordered = rerank_rows(shortlist.values(), scores)
    return {"results": [{"paragraph_id": row["paragraph_id"], "score": row["reranker_score"],
                         "retrieval": {k: v for k, v in row.items() if k != "paragraph_id"}}
                        for row in ordered[:limit]], "shortlist_count": len(shortlist)}
