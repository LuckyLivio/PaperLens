"""Contract and guard tests. Mock probabilities exercise routing only. No downloads."""

from collections import Counter

import pytest

from eval22.ground_cases import cases
from eval22.ground_compound import samples
from research import grounding


def cited(premise, text=None, **overrides):
    return {
        "paper_id": "paper-a",
        "source_id": "paper-a",
        "title": "A study of decoding",
        "evidence_id": "quote-1",
        "premise": premise,
        "text": text or premise,
        **overrides,
    }


@pytest.mark.parametrize("missing", ["paper_id", "source_id", "text", "premise", "evidence_id"])
def test_required_fields(missing):
    row = cited("The decoder is fast.")
    row.pop(missing)
    (result,) = grounding.ground([row], nli=False)
    assert set(result) == {"status", "reason", "nli"}
    assert result["status"] == "insufficient" and result["reason"] and result["nli"] is None


def test_no_source_pooling(monkeypatch):
    def no_call(pairs):
        pytest.fail(f"Unexpected inference on mismatched sources: {pairs}")

    monkeypatch.setattr(grounding.sem, "predict", no_call)
    evidence = [
        cited("The decoder is fast.", paper_id="wrong-paper"),
        cited("The framework predicts counts.", "Paper A and Paper B predict counts."),
        cited("AxNet predicts counts.", "BeeNet predicts counts."),
        cited(
            "This model predicts counts.", "This model predicts counts in 23 ms.", context="Latency is 23 ms."
        ),
    ]
    assert [r["status"] for r in grounding.ground(evidence)] == ["insufficient"] * len(evidence)


def test_offline_paraphrase_cannot_be_declared_supported():
    rows = [cited("The model reduces latency."), cited("The model reduces latency.", "The model is faster.")]
    assert [v["status"] for v in grounding.ground(rows, nli=False)] == ["supported", "insufficient"]
    assert grounding.ground([]) == []


@pytest.mark.parametrize(
    "source,claim,status",
    [
        ("Latency on a CPU was 6 ms.", "Latency on a GPU was 8 ms.", "insufficient"),
        ("We measured recall on subtask A.", "We measured recall on subtask B.", "insufficient"),
        ("The test split had 80% recall.", "The validation split had 82% recall.", "insufficient"),
        ("We measured 13 FPS in 2020.", "We measured 13 FPS in 2022.", "insufficient"),
        ("Accuracy improved after training.", "Accuracy improved before training.", "insufficient"),
        ("Accuracy was 63%.", "Throughput was 63 FPS.", "insufficient"),
        ("Macro F1 was 75%.", "Micro F1 was 75%.", "insufficient"),
        ("Latency was 7 ms.", "Latency was 7 seconds.", "conflict"),
        ("Latency ranged from 5 to 9 ms.", "Latency was exactly 9 ms.", "insufficient"),
        ("Caching was associated with lower cost.", "Caching caused lower cost.", "insufficient"),
        ("Accuracy may improve.", "Accuracy improves.", "insufficient"),
        ("The network supports streaming.", "The network does not support streaming.", "conflict"),
        ("Recall increased by 8%.", "Recall decreased by 8%.", "conflict"),
        (
            "Accuracy reached 85% in 2021 and 90% in 2022.",
            "Accuracy reached 90% in 2021 and 85% in 2022.",
            "conflict",
        ),
        ("The method uses text.", "The method uses text and requires 3 GB.", "insufficient"),
    ],
)
def test_constraints_without_model(source, claim, status):
    (result,) = grounding.ground([cited(source, claim)], nli=False)
    assert result["status"] == status and result["nli"] is None


def test_split_predicate_has_same_subject_and_source(monkeypatch):
    premise = "The decoder uses caching for streaming."
    text = "The decoder uses caching and supports switching languages."

    def predict(pairs):
        assert pairs == [
            (premise, text),
            (premise, "The decoder uses caching"),
            (premise, "The decoder supports switching languages."),
        ]
        return [[0.01, 0.98, 0.01], [0.01, 0.96, 0.03], [0.11, 0.61, 0.28]]

    monkeypatch.setattr(grounding.sem, "predict", predict)
    rows = grounding.ground([cited(premise, text), cited(premise, text)])
    assert rows[0] == rows[1]
    assert rows[0]["status"] == "insufficient" and rows[0]["nli"] == 0.61


def test_whole_sentence_is_still_required(monkeypatch):
    def predict(pairs):
        assert len(pairs) == 3
        return [[0.01, 0.649, 0.341], [0.01, 0.95, 0.04], [0.01, 0.95, 0.04]]

    monkeypatch.setattr(grounding.sem, "predict", predict)
    (result,) = grounding.ground([cited("The cache is fast. The model is efficient.")])
    assert result["status"] == "insufficient"


def test_stable_order_and_thresholds(monkeypatch):
    def predict(pairs):
        assert len(pairs) == 2
        return [[0.02, 0.65, 0.33], [0.82, 0.05, 0.13]]

    monkeypatch.setattr(grounding.sem, "predict", predict)
    rows = grounding.ground(
        [
            cited("The macro F1 score reached 80%.", "The F1macro score reached 80%."),
            cited("This case lacks a valid reference.", source_id="wrong"),
            cited("The decoder works.", "The decoder failed."),
        ]
    )
    assert [v["status"] for v in rows] == ["supported", "insufficient", "conflict"]
    assert [v["nli"] for v in rows] == [0.65, None, 0.05]


def test_inference_failure_is_not_support(monkeypatch):
    def fail(pairs):
        raise OSError("No model available")

    monkeypatch.setattr(grounding.sem, "predict", fail)
    (result,) = grounding.ground([cited("The cache improves latency.")])
    assert result["status"] == "insufficient" and result["nli"] is None


def test_development_sources_and_transformations():
    first, second = list(cases()), list(samples())
    assert Counter(r["expected"] for r in first) == {"supported": 18, "conflict": 12, "insufficient": 34}
    assert Counter(r["expected"] for r in second) == {"supported": 8, "conflict": 8, "insufficient": 8}
    assert not {r["row"]["evidence_id"] for r in first} & {r["row"]["evidence_id"] for r in second}
    assert len({r["id"] for r in first + second}) == len(first + second)
    assert all(r["page"] > 0 and r["url"].startswith("https://") for r in second)
