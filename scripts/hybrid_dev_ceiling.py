"""Cost/recall diagnostic on the first frozen development paper with >30 paragraphs."""
from time import perf_counter

from paperlens.pdf_domain.matching import EvidencePanel
from paperlens.pdf_domain.ranking import token_counter
from paperlens.pdf_domain.reconstruct import reconstruct_document
from paperlens.ranking.cross_encoder import QwenReranker
from paperlens.ranking.qasper import file_digest, load_json
from paperlens.ranking.runtime import Ranker
from .hybrid_benchmark import INSTRUCTIONS, OUT, ROOT, inputs, metrics, save


def main():
    out = OUT / "dev_full_candidate.json"
    if out.exists():
        raise FileExistsError(out)
    selection = load_json(OUT / "selection.json")
    count = token_counter(Ranker(ROOT / "artifacts/model"))
    scorer = QwenReranker(device="cuda", max_length=1024, batch_size=8)
    scorer.load()
    for paper, document, questions in inputs(OUT, "dev"):
        rows = reconstruct_document(document, count_tokens=count)["paragraphs"]
        if len(rows) <= 30:
            continue
        ids = [r["paragraph_id"] for r in rows]
        texts = [r["text"] for r in rows]
        costs = [count(t) for t in texts]
        cases = []
        for q in questions:
            start = perf_counter()
            scores = scorer.score(q["text"], texts, INSTRUCTIONS[selection["instruction_key"]])
            ranked = [p for p, _ in sorted(zip(ids, scores), key=lambda item: (-item[1], item[0]))]
            ms = (perf_counter() - start) * 1000
            cases.append({"qid": q["id"], "ranks": ranked, "joint_ms": ms,
                "metrics": metrics(EvidencePanel(q["evidence"], rows), ids, costs, ranked, 30)})
        save(out, {"selection_sha256": file_digest(OUT / "selection.json"), "paper_id": paper, "pool": len(ids),
            "selection_rule": "first development paper in immutable order with >30 reconstructed paragraphs",
            "cases": cases})
        return
    raise ValueError("No eligible diagnostic paper")


if __name__ == "__main__":
    main()
