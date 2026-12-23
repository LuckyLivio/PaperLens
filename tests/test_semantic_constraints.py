"""Independent CPU-only checks. All examples are synthetic, no model or benchmark inputs."""

import pytest

from research import intent, measures, semantics, synthesis
from research.documents import card


@pytest.mark.parametrize(
    "surface,normalized",
    [
        ("F1macro", "macro F1"),
        ("F-1 macro", "macro F1"),
        ("macro-averaged F1", "macro F1"),
        ("F1_micro", "micro F1"),
        ("weighted F1-score", "F1weighted"),
        ("mean intersection over union", "mIoU"),
        ("frames per second", "FPS"),
    ],
)
def test_equivalent_metric_names(surface, normalized):
    assert semantics.canonical(surface) == semantics.canonical(normalized)
    before = f"The {surface} score was 62.5 on split A."
    after = f"The {normalized} score was 62.5 on split A."
    # An empty verdict leaves entailment to a separate semantic check.
    assert semantics.guard(before, after)[0] == ""


@pytest.mark.parametrize(
    "premise,claim",
    [
        ("The F1macro score is 71%.", "The micro F1 score is 71%."),
        ("Latency is 18 ms.", "Latency is 18 seconds."),
        ("Latency is 20–35 ms.", "Latency is 20–36 ms."),
        ("The change was −3%.", "The change was 3%."),
        ("The method is not robust.", "The method is robust."),
    ],
)
def test_direct_conflicts(premise, claim):
    status, reason = semantics.guard(premise, claim)
    assert status == "conflict" and reason


def test_range_preserved():
    premise = "Latency was 20–35 ms."
    assert semantics.guard(premise, "Latency was 20 to 35 milliseconds.")[0] == ""
    assert semantics.guard(premise, "Latency was exactly 35 ms.")[0] in {"insufficient", "conflict"}


@pytest.mark.parametrize(
    "before,after",
    [
        ("Pixel 8", "Pixel 7"),
        ("RTX 4090", "RTX 4080"),
        ("CPU", "GPU"),
        ("subtask A", "subtask B"),
        ("split A", "split B"),
        ("fold 2", "fold 3"),
        ("dataset Alpha", "dataset Beta"),
        ("COCO", "LVIS"),
    ],
)
def test_different_conditions_are_not_numeric_conflicts(before, after):
    source = f"Accuracy on {before} was 85%."
    claim = f"Accuracy on {after} was 79%."
    assert semantics.guard(source, claim)[0] == "insufficient"


@pytest.mark.parametrize(
    "premise,claim",
    [
        ("Caching is associated with higher recall.", "Caching causes higher recall."),
        ("Caching improves recall.", "Caching always improves recall."),
        ("Caching could improve recall.", "Caching improves recall."),
        ("Caching might increase throughput.", "Caching increases throughput."),
        ("Recall increased by up to 8%.", "Recall increased by 8%."),
        ("Recall increased by at least 8%.", "Recall increased by at most 8%."),
        ("The speed was approximately 10 FPS.", "The speed was 10 FPS."),
    ],
)
def test_unsupported_strengthening(premise, claim):
    assert semantics.guard(premise, premise)[0] == ""
    assert semantics.guard(premise, claim)[0] == "insufficient"


@pytest.mark.parametrize("device", ["在 Pixel 8 上", "在Pixel 8上"])
def test_topic_and_focused_query(device):
    topic = f"{device}，RedNet 和 BlueNet 哪个更快，是否一定更准？"
    spec = intent.objective(topic)
    assert spec["universal"]
    assert set(spec["entities"]) == {"RedNet", "BlueNet"}
    assert semantics.devices(" ".join(spec["devices"])) == {"pixel8"}
    known = [{"title": "RedNet: fast decoding", "abstract": "Unrelated excerpt."}]
    assert intent.gap_query(topic, known, []) == "BlueNet"
    assert intent.gap_query(topic, known, ["BlueNet"]) != "BlueNet"


def table(cells):
    return card(
        "source",
        "\n".join(" | ".join(r) for r in cells),
        page=4,
        bbox=[0.1, 0.2, 0.8, 0.5],
        kind="table",
        cells=cells,
        aligned=True,
        table_number="2",
        caption="Table 2: Test set.",
    )


SPEED = "Compare RedNet and BlueNet speed on Pixel 8."


def test_same_column_only_and_correct_direction():
    e = table(
        [
            ["Model", "FPS / GPU", "FPS / Pixel 8", "Latency (ms) / Pixel 8"],
            ["BlueNet", "300", "25", "40"],
            ["RedNet-L", "501", "81", "12"],
            ["RedNet", "260", "50", "20"],
        ]
    )
    cols = list(measures.columns(SPEED, e))
    assert [v["column"] for v in cols] == [2, 3]
    assert [v["values"] for v in cols] == [[50, 25], [20, 40]]
    assert all(v["rows"] == [3, 1] and v["names"][v["winner"]] == "RedNet" for v in cols)
    assert not synthesis.requirement(SPEED, [e], cols)


@pytest.mark.parametrize(
    "rows",
    [
        [["RedNet", "20"], ["BlueNet-S", "25"]],
        [["RedNet", "20"], ["BlueNet", "25"], ["BlueNet", "27"]],
        [["RedNet", "20"], ["BlueNet", ""]],
        [["RedNet", "20"], ["BlueNet", "<25"]],
        [["RedNet", "20"], ["BlueNet", "24–25"]],
        [["RedNet", "20 ms"], ["BlueNet", "25 s"]],
    ],
)
def test_no_ambiguous_row_or_qualified_values(rows):
    e = table([["Method", "FPS / Pixel 8"], *rows])
    assert not list(measures.columns(SPEED, e))


def test_no_comparison_across_row_groups():
    e = table([["Model", "FPS / Pixel 8"], ["BlueNet", "25"], ["RedNet", "50"]])
    e["row_context"] = {"1": "Batch size 1:", "2": "Batch size 64:"}
    assert not list(measures.columns(SPEED, e))


def test_metric_specific_question():
    e = table([["Model", "micro F1", "F1macro"], ["RedNet", "70", "81"], ["BlueNet", "75", "79"]])
    selected, _ = measures.analyze("Compare RedNet and BlueNet on macro F1.", [e])
    assert len(selected) == 1
    assert selected[0]["column"] == 2
    assert selected[0]["values"] == [81, 79]


def test_calculation_verification_recomputes_row_indices(monkeypatch):
    e = table([["Model", "FPS / Pixel 8"], ["BlueNet", "25"], ["RedNet", "50"]])
    rows, _ = measures.statements(SPEED, [e])
    assert len(rows) == 1
    item = rows[0] | {"changed": True, "status": "unchecked", "dependencies": ["source"]}
    state = {
        "topic": SPEED,
        "evidence": [e],
        "insights": [item],
        "warnings": [],
        "analysis": {"synthesis_plan": {"missing": ""}},
        "papers": [{"id": "source"}],
    }

    def no_nli(pairs):
        assert not pairs
        return []

    monkeypatch.setattr(semantics, "predict", no_nli)
    assert synthesis.verify(state)["insights"][0]["status"] == "supported"
    item["coordinate"]["rows"].reverse()
    checked = synthesis.verify(state)["insights"][0]
    assert checked["locator"] and checked["status"] != "supported"


@pytest.mark.parametrize(
    "question,text",
    [
        (SPEED, "A single GPU encodes one image in 6 ms."),
        (SPEED, "Pixel 8 is discussed. Only GPU throughput was measured."),
        ("What is macro F1?", "The micro F1 score was 92%."),
        ("How many joules per sample?", "Training takes 1 hour."),
        ("What is accuracy with 3 workers?", "Accuracy was 81% with 5 workers."),
        ("What is accuracy with 3 workers?", "Accuracy was 81% with 13 workers."),
        ("Report both precision and recall.", "Precision was 81%."),
    ],
)
def test_unmet_requirement(question, text):
    assert synthesis.requirement(question, [card("p", text)])
