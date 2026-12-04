import numpy as np

from paperlens.rank_v2.mining import MiningDocument
from paperlens.ranking.features import Paragraph


def test_mining_protects_evidence_and_matches_control_budget():
    texts = [
        ("a", "an exact gold evidence paragraph with the specific reference phrase", "s1"),
        ("b", "another annotator supplied a separate supporting fact", "s2"),
        ("c", "an exact gold evidence paragraph with the specific reference phrase", "s1"),
        ("d", "evidence alignment ambiguous in the source", "s1"),
        ("e", "the specific reference phrase appears in other context", "s2"),
        ("f", "some other high semantic rank text", "s1"),
        ("g", "some other high lexical rank tokens", "s2"),
        ("h", "additional paragraph in the primary section", "s1"),
        ("i", "far from any retrieval relevance", "s3"),
    ]
    doc = MiningDocument(Paragraph(pid, text, (section,), section) for pid, text, section in texts)
    q = {"id": "q1", "gold": ["a", "b"], "ambiguous_ids": ["d"],
         "extractive_answer_phrases": ["the specific reference phrase"]}
    x = np.column_stack((np.arange(9)[::-1], [3, 2, 1, 4, 5, 6, 9, 8, 0]))
    hard, stats = doc.mine(q, x, 17)
    random, _ = doc.mine(q, x, 17, "random")
    assert hard == doc.mine(q, x, 17)[0]
    assert len(hard) == len(random) > 0
    assert {row.positive for row in hard} == {0, 1}
    assert not {0, 1, 2, 3}.intersection(row.negative for row in [*hard, *random])
    weights = [r.weight for r in hard if r.negative == 4]
    assert weights and all(weight == .25 for weight in weights)
    assert stats["excluded_ambiguous_evidence"] == stats["excluded_evidence_duplicate"] == 1
    assert len({(r.positive, r.negative) for r in hard}) == len(hard)
    assert all(item.group == "random" for item in random)
