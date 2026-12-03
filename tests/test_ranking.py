from collections import Counter

import numpy as np
import pytest

from paperlens.ranking import Paragraph, Ranker
from paperlens.ranking.experiment import CandidateCase, build_triplets, hit_metrics
from paperlens.ranking.features import DocumentFeatures, length_statistics, order
from paperlens.ranking.model import make_head
from paperlens.ranking.qasper import Paper, extract_paper


def nested_annotation(evidence, unanswerable=False):
    return {"answer": {"evidence": evidence, "unanswerable": unanswerable}}


def test_qasper_alignment_keeps_disjoint_failures_and_positive_union():
    p = extract_paper("paper", {
        "title": "Test",
        "abstract": "",
        "full_text": {"section_name": ["Intro", "Methods ::: Setup"],
                      "paragraphs": [["Text   A", "Duplicate"], ["Text B", "Duplicate"]]},
        "qas": [
            {"question_id": "good", "question": "What helps?", "answers": [
                nested_annotation(["Text A", "Duplicate", "FLOAT SELECTED: table"]),
                nested_annotation(["Text B"]),
                nested_annotation(["Other"], unanswerable=True),
            ]},
            {"question_id": "visual", "question": "Which rows?", "answers": [
                nested_annotation(["FLOAT SELECTED: table"]),
            ]},
            {"question_id": "unanswered", "question": "What is unsaid?", "answers": [
                nested_annotation([], unanswerable=True),
            ]},
            {"question_id": "unmatched", "question": "What is missing?", "answers": [
                nested_annotation(["Evidence not found"]),
            ]},
        ],
    })
    assert p.questions[0].gold == {"paper/s001/p000", "paper/s002/p000"}
    assert p.paragraphs[2].section_path == ("Methods", "Setup")
    assert len(p.questions) == 1
    assert {k: p.counts[k] for k in (
        "evidence_ambiguous", "evidence_matched_exact", "evidence_matched_whitespace_nfkc",
        "excluded_visual_only", "excluded_unanswerable", "excluded_no_aligned_text", "mixed_text_visual_questions",
    )} == dict.fromkeys((
        "evidence_ambiguous", "evidence_matched_exact", "evidence_matched_whitespace_nfkc",
        "excluded_visual_only", "excluded_unanswerable", "excluded_no_aligned_text", "mixed_text_visual_questions",
    ), 1)


def test_feature_neighbors_stop_at_section_boundaries_and_headings_can_be_absent():
    class LocalVectors:
        def encode(self, texts, query=False):
            mapping = {"Q": [1, 0], "a": [1, 0], "b": [0.5, 0.866], "c": [0, 1], "Heading": [0.6, 0.8]}
            return np.asarray([mapping[t] for t in texts], dtype=np.float32)

    paragraphs = (
        Paragraph("a", "a", ("Heading",), "01"),
        Paragraph("b", "b", ("Heading",), "01"),
        Paragraph("c", "c", (), "02"),
    )
    document = DocumentFeatures(paragraphs, LocalVectors(), length_statistics(paragraphs))
    features = document.for_query("Q")
    assert features.shape == (3, 6)
    np.testing.assert_allclose(features[:, 2], [0.6, 0.6, 0])
    np.testing.assert_allclose(features[:, 3], [0, 0.5, 1])
    np.testing.assert_allclose(features[:, 4], 0)
    np.testing.assert_allclose(features[:, 5], [0.5, 1, 0])


def test_triplets_are_repeatable_and_exclude_matching_or_near_duplicate_text():
    ids = tuple(str(i) for i in range(12))
    p = tuple(Paragraph(i, f"term-{i}", (), "section") for i in ids)
    # Add a near duplicate with a Jaccard score above the boundary.
    p = (Paragraph("0", "wide coverage for difficult questions independently evaluated", (), "section"),
         Paragraph("1", "wide coverage for difficult questions independently evaluated and", (), "section"),
         Paragraph("2", "wide coverage for difficult questions independently evaluated", (), "section"), *p[3:])
    case = CandidateCase("paper", "q", "What?", ids, frozenset(["0"]), np.arange(72, dtype=np.float32).reshape(12, 6))
    paper = Paper("paper", "Title", p, (), {}, [])
    _, _, first = build_triplets([case], [paper])
    _, _, second = build_triplets([case], [paper])
    assert first == second
    assert len(first) == 8
    assert {i["candidate_negative_id"] for i in first}.isdisjoint({"0", "1", "2"})
    assert Counter(i["negative_sampling"] for i in first) == {"bm25": 2, "semantic": 2, "random": 4}


def test_ranking_ties_metrics_and_small_head(tmp_path):
    assert order(["b", "c", "a"], np.array([0, 2, 0])) == [1, 2, 0]
    metrics, positions = hit_metrics({"a", "f"}, ["a", "b", "c", "d", "e", "f"])
    assert positions == [1, 6]
    assert metrics["mrr"] == metrics["hit@5"] == 1
    assert metrics["recall@1"] == metrics["recall@5"] == 0.5
    assert sum(p.numel() for p in make_head(6).parameters()) == 257
    ranker = Ranker(tmp_path)
    candidates = [Paragraph("p0", "A sample", (), "0"), Paragraph("p1", "Different", (), "0")]
    assert ranker.rank("sample", candidates, method="bm25")[0][0] == "p0"
    with pytest.raises(ValueError, match="unavailable"):
        ranker.rank("sample", candidates, method="paperrank")
