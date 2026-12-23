"""Inference-independent contracts for paired comparisons and masked grading."""

from copy import deepcopy

import pytest

from eval26.metrics import compare, estimate, holm
from eval26.rank_report import metrics_for
from eval26.semantic import blinded, counts, validate
from eval26.statistics import exact_sign, harmonic, paired


def row(n, ok=True, *, required=2):
    return {
        "id": str(n),
        "kind": "fact" if required else "missing",
        "facts": required,
        "cluster": str(n // 2),
        "n_calc": 0,
        "complete": int(ok),
        "legacy_complete": int(ok),
        "refusal": bool(not required and ok or required and not ok),
        "published": 1 if required and ok else 0,
        "hits": list(range(required)) if ok else [],
        "legacy_hits": list(range(required)) if ok else [],
        "semantic": {
            "complete": int(ok),
            "statements": 1,
            "supported": int(ok),
            "atoms": 2,
            "relevant": 2 if ok and required else 0,
            "extraneous": 0,
            "wrong_source": 0,
            "contradiction": 0,
            "ungrounded": 2 if not ok else 0,
            "links": 1,
            "useful_links": int(ok),
            "hits": required if ok else 0,
        },
    }


def test_cluster_swap_only_four_distinct_outcomes():
    result = paired(["same", "same", "other"], [[0, 1]] * 3, [[1, 1]] * 3, exact=True)
    assert result["n"] == 3 and result["groups"] == 2
    assert result["valid_swaps"] == 4
    assert result["p_cluster"] == 0.5 and result["p_sign"] == 0.25
    assert result["ci_diff"] == [1, 1] and result["valid_resamples"] == 10000
    assert exact_sign(0, 0) == 1


def test_harmonic_is_on_micro_counts_with_no_credit_for_refusing_all():
    result = paired(
        ["X", "Y"],
        [[0, 0, 0, 3], [0, 0, 0, 1]],
        [[1, 1, 2, 3], [2, 3, 0, 1]],
        fn=harmonic,
        exact=True,
    )
    assert result["a"] == 0
    assert result["b"] == pytest.approx(0.6)
    # Splitting the topics leaves one arm at 2/3, the other at 0.
    assert result["p_cluster"] == 1
    assert "p_sign" not in result


def test_incomplete_pairs_or_changed_labels_stop():
    a = [row(1), row(2)]
    for b in [a[::-1], a[:-1], [row(1), row(2, required=3)]]:
        with pytest.raises(ValueError):
            estimate(a, b, "strict")
    with pytest.raises(ValueError):
        compare([row(1), row(1)], a)
    with pytest.raises(ValueError):
        paired(["x"], [[float("nan"), 1]], [[0, 1]])


def test_fact_refusal_and_holm_correction():
    a = [row(0), row(1, False), row(2, required=0)]
    b = [row(0), row(1), row(2, False, required=0)]
    results = compare(a, b)["effects"]
    assert results["strict"]["difference"] == 0
    assert results["strict_answerable"]["difference"] == 0.5
    assert results["refusal"]["difference"] == -1
    assert results["false_rejection"]["a"] == 0.5
    assert results["strict_recall"]["counts"] == [[2, 4], [4, 4]]
    assert results["fact_f1"]["holm"] >= results["fact_f1"]["p_cluster"]
    assert holm({"a": 0.025, "b": 0.03, "c": 0.80}) == pytest.approx(
        {"a": 0.075, "b": 0.075, "c": 0.80}
    )


def example():
    q = {
        "id": "q",
        "topic": "q",
        "rubric": "explain",
        "paper_ids": ["P"],
        "refs": [
            {"atom": "measurement", "paper_id": "P", "page": 1, "quote": "source"}
        ],
        "calculations": [{"refs": [0]}],
    }
    r = {
        "id": "q",
        "topic": "q",
        "mapping": {"native": "P"},
        "evidence": [{"id": "e", "text": "source", "paper_id": "native", "page": 1}],
        "insights": [
            {
                "text": "Measurement and computation",
                "status": "supported",
                "origin": "writer",
                "evidence_ids": ["e"],
            },
            {
                "text": "Rejected",
                "status": "insufficient",
                "origin": "writer",
                "evidence_ids": ["e"],
            },
        ],
    }
    return [q], {"alpha": [r], "beta": [deepcopy(r)]}, {"P": "Title"}


def test_packets_do_not_leak_sources_or_automatic_marks():
    cases, key = blinded(*example())
    assert sorted(key.values()) == [("alpha", "q"), ("beta", "q")]
    assert len(cases) == 2 and len(cases[0]["claims"]) == 1
    assert cases[0]["sources"] == [
        {"code": "E1", "paper": "P1", "page": 1, "text": "source"}
    ]
    assert all(
        s not in repr(cases) for s in ["alpha", "beta", "native", "writer", "Rejected"]
    )
    x, _ = blinded(*example(), audit=True)
    assert x[0]["claims"][0]["text"] == "Rejected"
    q, arms, titles = example()
    arms["alpha"][0]["evidence"] *= 2
    with pytest.raises(ValueError, match="Duplicate"):
        blinded(q, arms, titles)


def test_atomic_labels_refer_to_real_sources_and_computation_requires_inputs():
    q = blinded(*example())[0][0]
    mark = {
        "case": q["case"],
        "atoms": ["SS"],
        "links": ["Y"],
        "hits": [0],
        "computed": [0],
        "complete": 1,
        "why": "ok",
    }
    assert counts(q, mark)["supported"] == 1
    mixed = counts(q, mark | {"atoms": ["SECUM"], "complete": 0})
    assert (
        mixed["atoms"] == 5 and mixed["supported"] == 0 and mixed["wrong_source"] == 1
    )
    for change in [
        {"hits": []},
        {"computed": []},
        {"atoms": ["SM"]},
        {"hits": [0, 0]},
        {"links": ["N"]},
        {"links": ["YY"]},
        {"complete": True},
    ]:
        with pytest.raises(ValueError):
            validate(q, mark | change)


def test_rank_denominator_is_full_document_not_truncated_order():
    class Catalog:
        def targets(self, *args):
            return {"e0": [0], "e1": [1], "e2": []}

    r = {
        "mapping": {},
        "audit": {
            "rank": {
                "pool": ["e1", "e0", "e2"],
                "selected": ["e1"],
                "orders_full": {"x": [0, 1, 2]},
            },
            "context": ["e2"],
        },
    }
    q = {"id": "q", "refs": [{}, {}]}
    cards = {k: {} for k in ("e0", "e1", "e2")}
    metrics = metrics_for(r, q, {}, cards, Catalog(), "2.6")
    assert metrics["x"]["ndcg10"] == 1
    assert metrics["selected"]["ndcg10"] == pytest.approx(0.6131471927654584)
    assert metrics["selected"]["r5"] == 0.5
    assert metrics["context"]["mrr"] == 0
    r["audit"]["context"] = ["missing"]
    with pytest.raises(ValueError):
        metrics_for(r, q, {}, cards, Catalog(), "2.6")
    m = metrics_for(r, q, {}, cards, Catalog(), "2.5")
    assert m["context"]["unknown"] == 1 and m["context"]["r5"] == 0
