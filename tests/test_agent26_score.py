"""Scoring controls on public development annotations. These are not model outputs."""

from copy import deepcopy

import pytest

from eval26.devset import base_files
from eval26.scoring import Scorer, with_geometry
from eval26.scoring.check_dev import (
    load_records,
    probe,
    scoring_inputs,
    source_controls,
)
from eval26.scoring.numbers import result_mentions, validate_calculation
from general_eval import metrics as legacy


@pytest.fixture(scope="module")
def data():
    if any(not p.is_file() for p, _ in base_files().values()):
        pytest.skip("Restore the public 2.4/2.5 development PDFs for coordinate tests")
    s, paths = scoring_inputs()
    rows, mapping = source_controls(s, paths)
    return s, {i: probe(q, s, rows, mapping) for i, q in s.questions.items()}


def example(data, qid):
    s, cases = data
    return s, deepcopy(cases[qid])


def test_all_dev_control_bindings(data, monkeypatch):
    scorer, examples = data
    assert len(examples) == 46
    monkeypatch.setattr(legacy, "source", lambda split: scorer.pool.corpus)
    count = checks = 0
    for qid, row in examples.items():
        got = scorer.score(row)
        q = scorer.questions[qid]
        assert got["complete"], (qid, got)
        assert got["hits"] == list(range(len(q["refs"])))
        assert got["calculation_hits"] == list(range(len(q["calculations"])))
        count += len(got["hits"])
        checks += len(got["calculation_hits"])
        cards = [
            e | {"paper_id": row["mapping"][e["paper_id"]]} for e in row["evidence"]
        ]
        old = legacy.score(q | {"id": "dev-validation"}, cards, row["insights"])
        assert got["legacy_hits"] == old["hits"]["cited"]
        assert got["legacy_complete"] == old["complete"]
    assert (count, checks) == (135, 15)


def test_wrong_source_missing_link_and_ambiguous_identity(data):
    s, r = example(data, "dev26-04")
    r["insights"][0]["evidence_ids"] = r["insights"][-1]["evidence_ids"]
    assert 0 not in s.score(r)["hits"]
    s, r = example(data, "dev26-04")
    r["insights"][0]["evidence_ids"] = []
    assert "unresolved_citation" in s.score(r)["reasons"]
    s, r = example(data, "dev26-04")
    r["evidence"].append(r["evidence"][0].copy())
    assert not s.score(r)["complete"]
    s, r = example(data, "dev26-04")
    native = r["evidence"][0]["paper_id"]
    r["mapping"][native] = r["mapping"][r["evidence"][-1]["paper_id"]]
    assert not s.score(r)["complete"]
    s, r = example(data, "dev26-04")
    r["evidence"][0]["page"] += 1
    assert not s.score(r)["complete"]


def test_unverified_or_unlocated_text(data):
    s, r = example(data, "dev26-10")
    r["evidence"][0]["text"] += " New material that does not occur in the paper."
    assert not s.score(r)["complete"]
    s, r = example(data, "dev26-10")
    r["evidence"][0]["bbox"] = [0, 0, 0.02, 0.02]
    assert not s.score(r)["complete"]
    s, r = example(data, "dev26-10")
    r["insights"][0]["status"] = "conflict"
    assert not s.score(r)["complete"]


def test_source_block_selection(data):
    s, r = example(data, "dev26-12")
    q = s.questions[r["id"]]
    locs = [
        t.loc | {"source_block": t.loc["block"], "block": -1} for t in s.labels[q["id"]]
    ]
    check = Scorer([q], list(s.pool.papers.values()), locs)
    assert check.score(r)["complete"]
    locs[0]["source_block"] = -1
    with pytest.raises(ValueError, match="Locator"):
        Scorer([q], list(s.pool.papers.values()), locs)


def test_fail_closed_on_mismatched_pdf(data):
    files = base_files()
    papers = load_records("papers")
    target = papers[0]
    wrong = next(path for pid, (path, _) in files.items() if pid != target["id"])
    with pytest.raises(ValueError, match="Wrong PDF"):
        with_geometry([target], {target["id"]: wrong})


@pytest.mark.parametrize("status", ["conflict", "insufficient", "unchecked"])
def test_only_visible_supported_atoms_count(data, status):
    s, r = example(data, "dev26-05")
    r["insights"][0]["status"] = status
    assert not s.score(r)["complete"]
    assert 0 not in s.score(r)["hits"]


def test_conflicting_premise_must_be_explicitly_corrected(data):
    s, r = example(data, "dev26-05")
    r["insights"][0]["text"] = "The overview includes a 30% missing rate."
    r["insights"][1]["text"] = "The construction paragraph includes a 20% rate."
    out = s.score(r)
    assert out["hits"] == [0, 1] and not out["correction"] and not out["complete"]
    r["insights"][0]["text"] = "笔记不正确。实验概述写的中间缺失率是30%。"
    assert s.score(r)["complete"]


@pytest.mark.parametrize(
    "origin,status,text",
    [
        ("gap", "insufficient", ""),
        ("gap", "insufficient", "No answer."),
        ("gap", "insufficient", "未获得可解析、可定位的回答。"),
        ("gap", "insufficient", "证据不足，解析失败。"),
        ("gap", "insufficient", "Generation failed. No data in these papers."),
        ("gap", "insufficient", "Evidence"),
        ("model", "insufficient", "These papers do not report that comparison."),
        ("gap", "supported", "These papers do not report that comparison."),
    ],
)
def test_empty_rejected_or_failed_output_is_not_refusal(data, origin, status, text):
    s, r = example(data, "dev26-11")
    r["insights"] = [
        {"origin": origin, "status": status, "text": text, "evidence_ids": []}
    ]
    got = s.score(r)
    assert not got["refusal"] and not got["complete"]


def test_scoped_abstention_requires_no_supported_answer_and_no_error(data):
    s, r = example(data, "dev26-16")
    r["insights"][0]["text"] = (
        "所选论文没有报告同一检查点下的配对结果，无法计算准确率差。"
    )
    assert s.score(r)["refusal"] and s.score(r)["complete"]
    assert not s.score(r | {"insights": []})["complete"]
    assert not s.score(r | {"error": "backend load failed"})["complete"]
    assert not s.score(r | {"topic": "another question"})["complete"]
    r["insights"].append(
        {
            "text": "The difference is zero.",
            "origin": "model",
            "status": "supported",
            "evidence_ids": [],
        }
    )
    assert not s.score(r)["refusal"]


@pytest.mark.parametrize(
    "mutation",
    [
        "unit",
        "mapping",
        "row",
        "column",
        "value",
        "number",
        "bbox",
        "row_headers",
        "column_headers",
        "error_bar",
        "wrong_source_unit",
        "table",
        "page",
        "text",
    ],
)
def test_table_word_row_and_column_binding(data, mutation):
    s, r = example(data, "dev26-03")
    target = s.labels[r["id"]][0]
    e = next(e for e in r["evidence"] if e["id"] == r["insights"][0]["evidence_ids"][0])
    cell = next(x for x in e["observations"] if x["value"] == target.ref["answer"])
    if mutation == "unit":
        r["insights"][0]["text"] = "The DAIMC ACC is 47.46 seconds."
    elif mutation == "mapping":
        r["mapping"].pop(e["paper_id"])
    elif mutation == "number":
        e["table_number"] = "999"
    elif mutation == "bbox":
        cell["bbox"] = [0, 0, 0.01, 0.01]
    elif mutation in ("row_headers", "column_headers"):
        cell[mutation] = [h | {"bbox": [0, 0, 0.01, 0.01]} for h in cell[mutation]]
    elif mutation == "error_bar":
        cell["value"] = "100±" + target.ref["answer"]
    elif mutation == "wrong_source_unit":
        cell["value"] = target.ref["answer"] + " ms"
    elif mutation == "table":
        e["caption"] = "Table 999. Wrong table."
    elif mutation == "page":
        e["page"] += 1
    elif mutation == "text":
        e["text"] = target.ref["answer"]
    else:
        cell[mutation] = "wrong"
    out = s.score(r)
    assert 0 not in out["hits"] and not out["complete"]


def test_same_token_different_physical_row_fails(data):
    s, r = example(data, "dev26-13")
    e = next(e for e in r["evidence"] if e["id"] == r["insights"][2]["evidence_ids"][0])
    repeated = [x for x in e["observations"] if x["value"] == "0.00"]
    assert len(repeated) > 1
    cell = next(x for x in repeated if x["row"].split(" / ")[-1] == "10")
    wrong = next(x for x in repeated if x["row"] != cell["row"])
    cell["bbox"] = wrong["bbox"]
    assert 2 not in s.score(r)["hits"]


def test_cell_context_is_not_a_second_citation(data):
    from research.accuracy.sources import measurement

    s, examples = data
    checked = 0
    for qid, r in examples.items():
        for index, t in enumerate(s.labels[qid]):
            if t.cell is None:
                continue
            eid = r["insights"][index]["evidence_ids"][0]
            e = next(e for e in r["evidence"] if e["id"] == eid)
            if not e.get("observations"):
                continue
            exact = []
            for obs in e["observations"]:
                if not t.observation_hit(e, obs):
                    continue
                card = measurement(e, obs)
                matches = s.targets(qid, [card], r["mapping"])[card["id"]]
                assert matches == [index], (qid, index, matches)
                exact.append(card)
            assert len(exact) == 1
            checked += 1
    assert checked == 34


@pytest.mark.parametrize(
    "bad",
    [
        "7.40 GB",
        "PIMVC consumed 7.40 MB.",
        "PIMVC consumed -7.40 GB.",
        "PIMVC consumed 11.58 GB ± 7.40 GB.",
        "PIMVC standard deviation = 7.40 GB.",
        "PIMVC 3.68 GB and ToRES 7.40 GB on SUNRGB-D.",
    ],
)
def test_wrong_operand_sentence(data, bad):
    s, r = example(data, "dev26-01")
    r["insights"][0]["text"] = bad
    assert 0 not in s.score(r)["hits"]
    assert not s.score(r)["complete"]


@pytest.mark.parametrize(
    "bad",
    [
        "The change is −3.72 MB.",
        "The change is +3.72 GB.",
        "−3.72 GB",
        "The change is −3.72.",
        "The difference is −3.726 GB.",
        "The difference = 7.40 GB − 3.68 GB = −3.72 GB.",
        "The difference = 7.40 − 3.68 = −3.72 GB.",
        "The difference = 3.68 + 7.40 = −3.72 GB.",
        "The difference = 4.68 − 8.40 = −3.72 GB.",
        "The difference is not −3.72 GB.",
        "The difference has an uncertainty of −3.72 GB.",
    ],
)
def test_signed_units_direction_precision_and_context(data, bad):
    s, r = example(data, "dev26-01")
    r["insights"][-2]["text"] = bad
    got = s.score(r)
    assert got["calculation_hits"] == [1] and not got["complete"]


@pytest.mark.parametrize(
    "good",
    [
        "The change is −3.7200 GB.",
        "变化为−3.72GB。",
        "Difference = 3.68 GB − 7.40 GB = −3.72 GB.",
    ],
)
def test_equivalent_precision_and_unicode(data, good):
    s, r = example(data, "dev26-01")
    r["insights"][-2]["text"] = good
    assert s.score(r)["complete"]


def test_finer_precision_uses_unrounded_reference(data):
    s, r = example(data, "dev26-01")
    r["insights"][-1]["text"] = "Relative change = −50.2752 %."
    assert s.score(r)["complete"]
    r["insights"][-1]["text"] = "Relative change = −50.2754 %."
    assert not s.score(r)["complete"]


@pytest.mark.parametrize("unit", ["percent", "%", "points", "％", "秒"])
def test_percentage_points_not_percent(data, unit):
    s, r = example(data, "dev26-03")
    r["insights"][-1]["text"] = f"Change = +3.63 {unit}."
    assert not s.score(r)["complete"]
    r["insights"][-1]["text"] = "NMI 变化为 +3.63 个百分点。"
    assert s.score(r)["complete"]


def test_all_operands_and_distinct_result_required(data):
    s, r = example(data, "dev26-08")
    r["insights"][-1]["evidence_ids"].pop()
    assert not s.score(r)["calculation_hits"]
    s, r = example(data, "dev26-13")
    r["insights"].pop(3)
    assert not s.score(r)["complete"]
    s, r = example(data, "dev26-13")
    r["insights"][-1]["text"] = "The ICUL inference component took 20.00 seconds."
    assert not s.score(r)["complete"]


def test_unidentified_formula_does_not_prove_source_values(data):
    s, r = example(data, "dev26-01")
    r["insights"] = r["insights"][-2:]
    r["insights"][0]["text"] = "Difference: 3.68 GB − 7.40 GB = −3.72 GB."
    r["insights"][1]["text"] = (
        "Relative change: (3.68 GB − 7.40 GB) / 7.40 GB × 100 = −50.27%."
    )
    out = s.score(r)
    assert not out["hits"] and not out["complete"]


@pytest.mark.parametrize("chinese", [False, True])
def test_bilingual_numeric_formatter_roundtrip(data, chinese):
    """Exercise presentation only. These annotated controls never enter inference."""
    from types import SimpleNamespace

    from research.accuracy.compute import experiment_text, terms_for_result
    from research.accuracy.sources import measurement

    scorer, cases = data
    checked = 0
    for qid, original in cases.items():
        q = scorer.questions[qid]
        if not q["calculations"]:
            continue
        row = deepcopy(original)
        cards = {e["id"]: e for e in row["evidence"]}
        citations = {eid: e for eid, e in cards.items() if e["kind"] == "text"}
        entries = {}
        for index, t in enumerate(scorer.labels[qid]):
            if not t.cell:
                continue
            claim = row["insights"][index]
            e = cards[claim["evidence_ids"][0]]
            cell = next(o for o in e["observations"] if t.observation_hit(e, o))
            view = measurement(e, cell)
            citations[view["id"]] = view
            val = SimpleNamespace(
                number=cell["number_text"], unit=cell.get("unit", ""), context=()
            )
            entries[index] = val, view["id"]
            claim.update(
                text=experiment_text(view, cell, val, chinese),
                evidence_ids=[view["id"]],
            )
        row["evidence"] = list(citations.values())
        for offset, c in enumerate(q["calculations"], len(q["refs"])):
            values = [entries[i][0] for i in c["refs"]]
            ids = [entries[i][1] for i in c["refs"]]
            expression = c | {
                "unit": {"percentage points": "pp", "x": "×"}.get(c["unit"], c["unit"])
            }
            row["insights"][offset].update(
                text=terms_for_result(expression, values, chinese), evidence_ids=ids
            )
        check = scorer.score(row)
        assert check["complete"], (qid, chinese, check)
        checked += len(check["calculation_hits"])
    assert checked == 15


def test_reversed_division_and_factor_unit(data):
    s, r = example(data, "dev26-21")
    r["insights"][-1]["text"] = "Speedup = 0.95 s / 1.69 s = 1.78x."
    assert not s.score(r)["complete"]
    r["insights"][-1]["text"] = "Speedup = 1.69s / 0.95s = 1.78×."
    assert s.score(r)["complete"]
    r["insights"][-1]["text"] = "Speedup = 1.78%."
    assert not s.score(r)["complete"]


def test_integrity_check_recomputes_instead_of_trusting_reference():
    for q in load_records("questions"):
        for c in q.get("calculations", []):
            exact = validate_calculation(c, q["refs"])
            assert list(
                result_mentions(f"Result = {c['result']} {c['unit']}.", c, exact)
            )
            with pytest.raises(ValueError, match="recomputation"):
                validate_calculation(c | {"result": "100000"}, q["refs"])
            with pytest.raises(ValueError, match="recomputation"):
                validate_calculation(c | {"atol": "2"}, q["refs"])
            with pytest.raises(ValueError, match="Operand"):
                validate_calculation(
                    c | {"operands": ["100000", *c["operands"][1:]]}, q["refs"]
                )


def independent_headers():
    """A made-up PDF word fixture. No workbench table or inferred metadata."""
    from eval26.scoring.axes import Word

    words = []

    def line(height, group, start, stride, values):
        for i, token in enumerate(values.split()):
            left = start + i * stride
            words.append(Word(left, height, left + 10, height + 8, token, group))

    line(0, 0, 55, 60, "Score Latency")
    line(10, 0, 10, 30, "Trial 0.1 0.2 0.1 0.2")
    line(20, 1, 10, 30, "Alpha 11 13 17 19")
    line(30, 1, 10, 30, "Beta 21 23 27 29")
    line(40, 1, 10, 30, "Gamma 31 13 37 39")
    indices = [7, 9, 4, 0]
    loc = {
        "word_indices": indices,
        "table_words_xy": [[words[i].text, words[i].x0, words[i].y0] for i in indices],
        "cell_bbox": [70, 20, 80, 28],
    }
    return words, loc, {"answer": "13"}


@pytest.mark.parametrize(
    "left,right,contradiction",
    [
        ("alpha under score / 0.1 at ", "", True),
        ("在 latency / 0.2 条件下，alpha 的值为 ", "", True),
        ("the value was ", " for beta on score / 0.2.", True),
        ("表中数值 ", " 对应 beta 的 score / 0.2。", True),
        ("alpha under score / 0.2 at ", "", False),
        ("evaluated at the specified rate ", "", False),
        ("the statistic was ", " for alpha under score / 0.2.", False),
        ("the statistic was ", ", beta under score / 0.2 was 23.", False),
        ("gamma under score / 0.2 at ", "", False),
        ("unlike alpha, beta under score / 0.2 at ", "", False),
        ("zeta under score / 0.2 at ", "", False),
        ("beta under the test setting returned ", "", False),
    ],
)
def test_independent_word_scope(left, right, contradiction):
    from eval26.scoring.axes import index

    binding = index(*independent_headers())
    assert binding and binding.contradicts(left, right) is contradiction


@pytest.mark.parametrize(
    "flaw", ["label", "word_index", "raw_cell", "target", "geometry"]
)
def test_unconfirmed_layout_does_not_introduce_new_veto(flaw):
    from dataclasses import replace

    from eval26.scoring.axes import index

    words, loc, ref = independent_headers()
    if flaw == "label":
        loc["table_words_xy"][2][0] = "0.9"
    elif flaw == "word_index":
        loc["word_indices"][0] = 1000
    elif flaw == "raw_cell":
        loc["cell_bbox"] = [100, 20, 110, 28]
    elif flaw == "target":
        ref["answer"] = "99"
    else:
        words[7] = replace(words[7], block=9)
    assert index(words, loc, ref) is None


def test_no_variant_uses_an_unmarked_axis(data):
    engine, _ = data
    checks = [
        t.axis_check for targets in engine.labels.values() for t in targets if t.cell
    ]
    assert len(checks) == 34 and all(checks)
