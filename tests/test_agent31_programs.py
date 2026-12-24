from types import SimpleNamespace

import pytest

from research import desk26
from research.accuracy import pipeline, programs, report
from research.accuracy.policy import Policy
from research.accuracy.values import Entry


def entry(
    row,
    column,
    number,
    *,
    table=1,
    paper="p",
    r=1,
    c=1,
    unit="s",
    caption="Runtime on Scene15, A100, protocol X",
    panel="",
):
    row = (row,) if isinstance(row, str) else row
    column = (column,) if isinstance(column, str) else column
    box = [0.1, 0.1, 0.2, 0.2]
    cell = {
        "cell_id": f"{paper}-{table}-{r}-{c}",
        "r": r,
        "c": c,
        "row": " / ".join(row),
        "column": " / ".join(column),
        "row_headers": [{"text": x, "bbox": box} for x in row],
        "column_headers": [{"text": x, "bbox": box} for x in column],
        "unit": unit,
        "number_text": number,
        "value": number,
        "bbox": box,
        "row_bbox": box,
        "column_bbox": box,
    }
    view = {
        "id": f"t-{paper}-{table}",
        "paper_id": paper,
        "table_id": f"t-{paper}-{table}",
        "table_number": str(table),
        "page": 1,
        "caption": f"Table {table}. {caption}",
        "panel": panel,
        "observations": [cell],
        "kind": "table",
        "bbox": box,
    }
    return Entry(view, cell, 0, [])


def together(*entries):
    for e in entries:
        e.view["observations"] = [
            x.cell for x in entries if x.view["table_id"] == e.view["table_id"]
        ]
    return {f"V{i}": e for i, e in enumerate(entries, 1)}


def op(name, *codes, unit="s"):
    return {
        "op": name,
        "codes": list(codes),
        "unit": unit,
        "digits": 2,
        "lower_is_better": False,
    }


def group(metric, operations, observations=("V1", "V2")):
    return {
        "metric": metric,
        "operations": operations,
        "observations": list(observations),
    }


def choice(*groups):
    return {"groups": list(groups), "missing": ""}


PAPERS = [{"id": "p", "title": "Local Study", "authors": []}]


def compile_one(topic, book, operation, *, metric="runtime", rows=()):
    return programs.compile_groups(
        topic,
        book,
        choice(group(metric, [operation], book)),
        papers=PAPERS,
        rows=rows,
        expected_calculation=True,
    )


def test_operation_local_bindings_do_not_relabel_shared_operand():
    a = entry("Alpha", "Scene15", "6")
    b = entry("Beta (ours)", "Scene15", "3", r=2)
    c = entry("Alpha", "Scene20", "2", c=2)
    book = together(a, b, c)
    report = programs.run(
        "Compare Alpha and Beta on Scene15, and Alpha on Scene15 and Scene20",
        PAPERS,
        book,
        choice(
            group(
                "runtime",
                [op("subtract", "V1", "V2"), op("subtract", "V1", "V3")],
                book,
            )
        ),
        "cpu",
    )
    formulas = [v for v in report["insights"] if v["kind"] == "calculation"]
    assert not report["issues"]
    assert [f["calculation"]["result"] for f in formulas] == ["3.00", "4.00"]
    assert [f["calculation"]["binding"]["axis"] for f in formulas] == ["row", "column"]
    assert [f["calculation"]["binding"]["codes"] for f in formulas] == [
        ["V1", "V2"],
        ["V1", "V3"],
    ]


@pytest.mark.parametrize(
    "right",
    [
        {"column": "Scene20"},
        {"paper": "q", "table": 2},
        {"table": 2, "caption": "Runtime on Scene15, H100, protocol X"},
        {"table": 2, "caption": "Runtime on Scene15, A100, protocol Y"},
        {"table": 2, "caption": "Runtime on Scene20, A100, protocol X"},
        {"table": 2, "caption": "Median runtime on Scene15, A100, protocol X"},
        {"unit": "GB"},
        {"unit": "%"},
        {"panel": "Different test split"},
    ],
)
def test_incompatible_controls_rejected_even_with_comparable_true(right):
    a = entry("Alpha", "Scene15", "6")
    other = {"column": "Scene15", "r": 2} | right
    b = entry("Beta", number="3", **other)
    out, issues, _ = compile_one(
        "Compare Alpha and Beta runtime on Scene15",
        together(a, b),
        op("subtract", "V1", "V2") | {"comparable": True},
    )
    assert not out["calculations"] and issues


def test_count_wrong_column_and_missing_reference_feed_a_single_retry(monkeypatch):
    cells = together(
        entry(("# Deletions", "10"), "Method", "5", caption="Update time"),
        entry(
            ("# Inference Runs", "20"),
            "Method (20 Deletions)",
            "32",
            table=2,
            caption="Inference time",
        ),
        entry(
            ("# Inference Runs", "20"),
            "Method (10 Deletions)",
            "13",
            table=2,
            caption="Inference time",
            c=2,
        ),
    )
    evidence = [
        {
            "id": "scope",
            "paper_id": "p",
            "page": 1,
            "bbox": [0.1, 0.2, 0.5, 0.22],
            "kind": "text",
            "text": "Compare Method costs: update time (Table 1) and inference time using the updated model (Table 2).",
        }
    ]
    q = "For Method, add update time for 10 deletions and the total for 20 inference runs."
    options = iter(
        [
            choice(group("time", [op("add", "V1", "V2"), op("add", "V1", "V99")])),
            choice(group("time", [op("add", "V1", "V3")], ("V1", "V3"))),
        ]
    )
    attempts = []

    def fake_plan(_client, _body, **kwargs):
        attempts.append(kwargs)
        return next(options)

    monkeypatch.setattr(programs, "plan", fake_plan)
    monkeypatch.setattr(
        pipeline.compute,
        "make_input",
        lambda *_a, **_k: ("Fixture source coordinates", cells),
    )
    report = pipeline.select_numbers(
        SimpleNamespace(name="cpu"),
        q,
        PAPERS,
        evidence,
        {"kind": "calculation", "query": q},
        Policy(revision="accuracy-31a"),
    )
    assert len(attempts) == len(report["attempts"]) == 2
    assert any(
        "V2" in message and "20 Deletions" in message and "expected 10" in message
        for message in attempts[1]["feedback"]
    )
    assert any(
        "V99" in message and "missing" in message.lower()
        for message in attempts[1]["feedback"]
    )
    assert report["computed"] == 1 and not report["issues"]
    formula = next(
        f["calculation"] for f in report["insights"] if f["kind"] == "calculation"
    )
    assert formula["result"] == "18.00"
    assert formula["binding"]["scope_sources"] == ["scope"]


def test_reselection_stops_after_second_error(monkeypatch):
    a = entry("Alpha", "Scene15", "6")
    b = entry("Beta", "Scene15", "0", r=2)
    book = together(a, b)
    attempts = []

    def fake(*args, **kwargs):
        attempts.append(kwargs)
        return choice(group("runtime", [op("divide", "V1", "V2", unit="x")]))

    monkeypatch.setattr(programs, "plan", fake)
    q = "Alpha time divided by Beta time on Scene15."
    report = pipeline.select_program(
        SimpleNamespace(name="cpu"),
        q,
        PAPERS,
        [],
        {"kind": "calculation", "query": q},
        "",
        book,
    )
    assert len(attempts) == 2 and not report["computed"]
    assert any("denominator" in message.lower() for message in attempts[1]["feedback"])


def test_percentage_points_are_not_percentages():
    book = together(
        entry("Alpha", "ECE", "20", unit="%"), entry("Beta", "ECE", "10", unit="%", r=2)
    )
    for name, unit in [
        ("percentage_points", "%"),
        ("subtract", "%"),
    ]:
        out, issues, _ = compile_one(
            "Alpha minus Beta ECE in percentage points",
            book,
            op(name, "V1", "V2", unit=unit),
            metric="ECE",
        )
        assert not out["calculations"] and issues
    out, issues, _ = compile_one(
        "Alpha minus Beta ECE in percentage points",
        book,
        op("percentage_points", "V1", "V2", unit="pp"),
        metric="ECE",
    )
    assert out["calculations"] and not issues


def test_relative_change_and_explicit_denominator():
    book = together(
        entry("Alpha", "Scene15", "20"), entry("Beta", "Scene15", "10", r=2)
    )
    out, issues, _ = compile_one(
        "Alpha relative to Beta runtime relative change",
        book,
        op("percentage", "V1", "V2", unit="%"),
    )
    assert not out["calculations"] and any("relative change" in s for s in issues)
    out, issues, _ = compile_one(
        "Alpha time divided by Beta time", book, op("divide", "V2", "V1", unit="x")
    )
    assert not out["calculations"] and any("order" in s for s in issues)


@pytest.mark.parametrize("scope", ["dataset", "hardware", "protocol", "statistic"])
def test_cross_table_mean_cannot_vary_an_experimental_control(scope):
    book = together(
        entry(
            "Solver",
            "Score",
            "20",
            unit="%",
            caption=f"Score of {scope} Alpha on controlled benchmark",
        ),
        entry(
            "Solver",
            "Score",
            "10",
            unit="%",
            table=2,
            caption=f"Score of {scope} Beta on controlled benchmark",
        ),
    )
    out, issues, _ = compile_one(
        f"Mean Score across {scope} Alpha and Beta",
        book,
        op("mean", "V1", "V2", unit="%"),
        metric="Score",
    )
    assert not out["calculations"] and issues


def test_cross_table_mean_requires_a_shared_metric_and_task():
    book = together(
        entry(
            "Solver",
            "Score",
            "20",
            unit="%",
            caption="Score of method Alpha on controlled benchmark",
        ),
        entry(
            "Solver",
            "Score",
            "10",
            unit="%",
            table=2,
            caption="Score of method Beta on controlled benchmark",
        ),
    )
    out, issues, audits = compile_one(
        "Mean Score across methods Alpha and Beta",
        book,
        op("mean", "V1", "V2", unit="%"),
        metric="Score",
    )
    assert out["calculations"] and not issues and audits[0]["axis"] == "caption"


def test_reverse_transfer_column_rejected():
    book = together(
        entry("Alpha", "Cl→Pr", "20"), entry("Beta", "Pr→Cl", "10", r=2, c=2)
    )
    out, issues, _ = compile_one(
        "Compare Alpha and Beta runtime on Cl→Pr", book, op("subtract", "V1", "V2")
    )
    assert not out["calculations"] and any(
        "Wrong source-to-target column" in s for s in issues
    )


def _scenes():
    return together(
        entry("Alpha", "Scene15", "6"),
        entry("Beta", "Scene15", "3", r=2),
        entry("Alpha", "Scene20", "9", c=2),
        entry("Beta", "Scene20", "1", r=2, c=2),
    )


def _run(topic, book, *groups, query=""):
    return programs.run(topic, PAPERS, book, choice(*groups), "cpu", query=query)


def _results(report):
    return [
        v["calculation"]["result"]
        for v in report["insights"]
        if v["kind"] == "calculation"
    ]


@pytest.mark.parametrize("query", ["", "Compute Alpha minus Beta on Scene20."])
def test_explicit_dataset_leaf_and_original_question(query):
    q = (
        "Alpha减Beta在Scene15的运行时间。"
        if query
        else "Subtract Beta runtime from Alpha on Scene15."
    )
    book = _scenes()
    bad = _run(
        q,
        book,
        group("runtime", [op("subtract", "V3", "V4")], ("V3", "V4")),
        query=query,
    )
    good = _run(q, book, group("runtime", [op("subtract", "V1", "V2")]), query=query)
    assert not bad["computed"] and not bad["readings"] and bad["issues"]
    assert _results(good) == ["3.00"] and not good["issues"]


def test_explicit_operator_and_subtract_from_order():
    book = _scenes()
    divided = "Alpha time divided by Beta time on Scene15."
    subtract = "Subtract Beta runtime from Alpha on Scene15."
    assert not _run(divided, book, group("runtime", [op("subtract", "V1", "V2")]))[
        "computed"
    ]
    assert _results(
        _run(divided, book, group("runtime", [op("divide", "V1", "V2", unit="x")]))
    ) == ["2.00"]
    assert not _run(subtract, book, group("runtime", [op("subtract", "V2", "V1")]))[
        "computed"
    ]
    assert not _run(
        subtract, book, group("runtime", [op("divide", "V1", "V2", unit="x")])
    )["computed"]


def test_distinct_deletion_counts_are_scoped_per_operation():
    book = together(
        entry("Alpha", "Runtime (10 deletions)", "6"),
        entry("Beta", "Runtime (10 deletions)", "3", r=2),
        entry("Alpha", "Runtime (20 deletions)", "9", c=2),
        entry("Beta", "Runtime (20 deletions)", "1", r=2, c=2),
    )
    first = group("runtime", [op("subtract", "V1", "V2")])
    second = group("runtime", [op("subtract", "V3", "V4")], ("V3", "V4"))
    original = "Subtract Beta from Alpha after 10 deletions."
    out = _run(
        "Subtract Beta from Alpha after 10 deletions, then separately after 20 deletions.",
        book,
        first,
        second,
    )
    assert _results(out) == ["3.00", "8.00"] and not out["issues"]
    assert ["deletion=10" in x["setting"] for x in out["alignment"]["operations"]] == [
        True,
        False,
    ]
    query = "Subtract Beta from Alpha after 20 deletions."
    assert _results(_run(original, book, first, query=query)) == ["3.00"]
    assert not _run(original, book, second, query=query)["computed"]


def test_pure_lookup_requires_printed_explicit_count():
    out = _run(
        "What is Alpha runtime after 10 deletions?",
        _scenes(),
        group("runtime", [], ("V1",)),
    )
    assert not out["readings"] and any(
        "Missing source binding" in x for x in out["issues"]
    )


def test_caption_does_not_make_recall_a_precision_operand():
    cap = "Precision and Recall on a controlled benchmark"
    book = together(
        entry("Alpha", "Precision", "0.8", unit="", caption=cap),
        entry("Beta", "Precision", "0.5", unit="", r=2, caption=cap),
        entry("Alpha", "Recall", "0.1", unit="", c=2, caption=cap),
        entry("Beta", "Recall", "0.05", unit="", r=2, c=2, caption=cap),
    )
    q = "Subtract Beta Precision from Alpha Precision."
    bad = _run(
        q, book, group("Precision", [op("subtract", "V3", "V4", unit="")], ("V3", "V4"))
    )
    assert not bad["computed"] and not bad["readings"] and bad["issues"]
    assert _results(
        _run(q, book, group("Precision", [op("subtract", "V1", "V2", unit="")]))
    ) == ["0.30"]


def test_distinct_validated_units_and_precision_are_not_deduplicated():
    out = _run(
        "Subtract Beta from Alpha on Scene15; report seconds and milliseconds.",
        _scenes(),
        group(
            "runtime",
            [
                op("subtract", "V1", "V2"),
                op("subtract", "V1", "V2", unit="ms"),
                op("subtract", "V1", "V2"),
            ],
        ),
    )
    assert _results(out) == ["3.00", "3000.00"] and not out["issues"]


def test_retry_prefers_valid_request_over_larger_wrong_proposal(monkeypatch):
    valid = op("divide", "V1", "V2", unit="x")
    replies = iter(
        [
            choice(
                group(
                    "runtime",
                    [valid, op("subtract", "V1", "V2"), op("subtract", "V1", "V99")],
                )
            ),
            choice(group("runtime", [valid])),
        ]
    )
    monkeypatch.setattr(programs, "plan", lambda *_a, **_k: next(replies))
    q = "Alpha time divided by Beta time on Scene15."
    out = pipeline.select_program(
        SimpleNamespace(name="cpu"),
        q,
        PAPERS,
        [],
        {"kind": "calculation"},
        "",
        _scenes(),
    )
    assert _results(out) == ["2.00"] and not out["issues"]
    assert len(out["attempts"]) == 2 and len(out["attempts"][0]["issues"]) == 2


def test_chinese_literal_baseline_remains_bound_without_retrieval_translation():
    book = together(
        entry("Baseline", "Runtime", "20"), entry("Alpha", "Runtime", "10", r=2)
    )
    out = _run(
        "计算 Alpha 的时间占基线的百分之几。",
        book,
        group("runtime", [op("percentage", "V2", "V1", unit="%")]),
    )
    assert _results(out) == ["50.00"] and not out["issues"]


def test_partial_plan_reports_uncovered_explicit_count():
    book = together(
        entry("Alpha", "Runtime (10 deletions)", "6"),
        entry("Beta", "Runtime (10 deletions)", "3", r=2),
    )
    out = _run(
        "Subtract Beta from Alpha after 10 deletions, then separately after 20 deletions.",
        book,
        group("runtime", [op("subtract", "V1", "V2")]),
    )
    assert _results(out) == ["3.00"]
    assert any("requested deletion=20" in x for x in out["issues"])


def _v2(topic, book, source, operations, *, label="", lookups=(), missing=""):
    return programs.run(
        topic,
        PAPERS,
        book,
        {
            "groups": [
                {
                    "source_metric": source,
                    "result_label": label,
                    "lookup_codes": list(lookups),
                    "operations": operations,
                }
            ],
            "missing": missing,
        },
        "cpu",
        v2=True,
    )


@pytest.mark.parametrize(
    "question",
    [
        "用 Beta 为基数，计算改用 Alpha 后的相对时间变化。",
        "计算 Alpha 的相对时间变化，以 Beta 为基数。",
        "Calculate the relative runtime change of Alpha relative to Beta.",
        "Calculate the percentage change in runtime from Beta to Alpha.",
        "Calculate the percentage change in runtime to Alpha from Beta.",
    ],
)
def test_v2_explicit_relative_baseline(question):
    book = _scenes()
    correct = _v2(
        question, book, "runtime", [op("relative_change", "V1", "V2", unit="%")]
    )
    assert _results(correct) == ["100.00"] and not correct["issues"]
    reverse = _v2(
        question, book, "runtime", [op("relative_change", "V2", "V1", unit="%")]
    )
    assert not reverse["computed"] and any(
        "baseline" in issue for issue in reverse["issues"]
    )
    extra = _v2(question, book, "runtime", [op("subtract", "V1", "V2")])
    assert not extra["computed"] and extra["issues"]
    negative = together(
        entry("Alpha", "Scene15", "2"), entry("Beta", "Scene15", "4", r=2)
    )
    assert _results(
        _v2(
            question, negative, "runtime", [op("relative_change", "V1", "V2", unit="%")]
        )
    ) == ["-50.00"]


def test_v2_codes_are_authoritative_and_lookup_is_independent():
    q = "Alpha runtime divided by Beta runtime on Scene15."
    book = _scenes()
    report = _v2(
        q,
        book,
        "runtime",
        [op("divide", "V1", "V2", unit="x")],
        label="Speedup",
        lookups=("Alpha", "V99"),
    )
    assert _results(report) == ["2.00"] and report["readings"] == 2
    assert (
        report["issues"]
        and report["alignment"]["operations"][0]["result_label"] == "Speedup"
    )
    report = _v2(q, book, "runtime", [op("divide", "V1", "V99", unit="x")])
    assert not report["computed"] and not report["readings"] and report["issues"]
    report = _v2(
        "Alpha runtime after 10 deletions?",
        book,
        "runtime",
        [],
        lookups=("V1",),
        missing="10 deletions",
    )
    assert not report["readings"] and report["issues"]


def test_v2_label_cannot_override_leaf_metric_and_pp_alias():
    caption = "Precision and Recall on a controlled benchmark"
    book = together(
        entry("Alpha", "Precision", "80", unit="%", caption=caption),
        entry("Beta", "Precision", "50", unit="%", r=2, caption=caption),
        entry("Alpha", "Recall", "10", unit="%", c=2, caption=caption),
        entry("Beta", "Recall", "5", unit="%", r=2, c=2, caption=caption),
    )
    q = "Alpha minus Beta Precision in percentage points."
    for codes, unit in [(("V3", "V4"), "percentage_points"), (("V1", "V2"), "%")]:
        bad = _v2(
            q,
            book,
            "Precision",
            [op("subtract", *codes, unit=unit)],
            label="Precision change",
        )
        assert not bad["computed"] and bad["issues"]
    good = _v2(
        q,
        book,
        "Precision",
        [op("subtract", "V1", "V2", unit="percentage_points")],
        label="Precision change",
    )
    assert _results(good) == ["30.00"] and not good["issues"]


def test_v2_result_labels_do_not_count_duplicates():
    q = "Alpha minus Beta FID."
    book = together(
        entry("Alpha", "FID", "3.85", unit=""),
        entry("Beta", "FID", "4.47", r=2, unit=""),
    )
    raw = {
        "source_metric": "FID",
        "lookup_codes": [],
        "operations": [op("subtract", "V1", "V2", unit="")],
    }
    report = programs.run(
        q,
        PAPERS,
        book,
        {"groups": [raw | {"result_label": name} for name in ("FID", "FID change")]},
        "cpu",
        v2=True,
    )
    assert _results(report) == ["-0.62"] and not report["issues"]


def test_v2_schema_prompt_and_profile_routing(monkeypatch):
    q = "Alpha runtime divided by Beta runtime on Scene15."
    book = _scenes()
    monkeypatch.setattr(
        pipeline.compute, "make_input", lambda *_a, **_k: ("book", book)
    )

    def complete(_client, _stage, role, _body, schema, _budget):
        assert '"source_metric":"runtime"' in role and '"observations":' not in role
        group_schema = schema["properties"]["groups"]["items"]
        assert set(group_schema["required"]) == {
            "source_metric",
            "result_label",
            "lookup_codes",
            "operations",
        }
        return {
            "groups": [
                {
                    "source_metric": "runtime",
                    "result_label": "Speedup",
                    "lookup_codes": [],
                    "operations": [op("divide", "V1", "V2", unit="x")],
                }
            ],
            "missing": "",
        }

    monkeypatch.setattr(programs.req, "complete", complete)
    report = pipeline.select_numbers(
        SimpleNamespace(name="cpu"),
        q,
        PAPERS,
        [],
        {"kind": "calculation", "query": q},
        Policy(revision="accuracy-31b"),
    )
    assert (
        _results(report) == ["2.00"]
        and report["alignment"]["version"] == programs.VERSION_V2
    )


def test_v2_only_publishes_requested_operations_but_allows_explicit_multiple():
    book = together(entry("Alpha", "Scene15", "12"), entry("Beta", "Scene15", "8", r=2))
    operations = [
        op("relative_change", "V1", "V2", unit="%"),
        op("divide", "V1", "V2", unit="x"),
        op("mean", "V1", "V2"),
    ]
    topic = "Calculate the percentage change in runtime from Beta to Alpha."
    report = _v2(topic, book, "Runtime", operations)
    assert _results(report) == ["50.00"]
    assert all(
        any(f"Operation {name!r}" in issue for issue in report["issues"])
        for name in ("divide", "mean")
    )
    multi = _v2(
        topic
        + " Also give Alpha runtime divided by Beta runtime and the mean runtime of Alpha and Beta.",
        book,
        "Runtime",
        operations,
    )
    assert _results(multi) == ["50.00", "1.50", "10.00"] and not multi["issues"]
    legacy = _run(topic, book, group("Runtime", operations))
    assert _results(legacy) == ["50.00", "1.50", "10.00"] and not legacy["issues"]


def test_v2_source_and_result_label_cannot_replace_requested_precision():
    cap = "Precision and Recall"
    book = together(
        entry("Alpha", "Precision", "73", unit="%", caption=cap),
        entry("Beta", "Precision", "63", r=2, unit="%", caption=cap),
        entry("Alpha", "Recall", "51", c=2, unit="%", caption=cap),
        entry("Beta", "Recall", "44", r=2, c=2, unit="%", caption=cap),
    )
    topic = "Alpha minus Beta Precision in percentage points."
    bad = _v2(
        topic,
        book,
        "Recall",
        [op("subtract", "V3", "V4", unit="percentage_points")],
        label="Precision change",
        lookups=("V3", "V4"),
    )
    assert (
        not bad["computed"]
        and not bad["readings"]
        and any(
            "does not match the original question" in issue for issue in bad["issues"]
        )
    )
    good = _v2(
        topic,
        book,
        "Precision",
        [op("subtract", "V1", "V2", unit="percentage_points")],
        label="Precision change",
    )
    assert _results(good) == ["10.00"] and not good["issues"]
    both = topic + " Also give the Recall readings for Alpha and Beta."
    assert _v2(both, book, "Recall", [], lookups=("V3", "V4"))["readings"] == 2
    extra = _v2(
        both,
        book,
        "Recall",
        [op("subtract", "V3", "V4", unit="percentage_points")],
        label="Precision change",
    )
    assert not extra["computed"] and any(
        "was not requested" in issue for issue in extra["issues"]
    )


def proposal(source, operations=(), lookups=()):
    return {
        "source_metric": source,
        "result_label": "",
        "operations": list(operations),
        "lookup_codes": list(lookups),
    }


def test_v3_rate_condition_cannot_supply_cell_measurement():
    book = together(
        entry(
            "Scene15",
            ("50% missing rate", "NMI"),
            "26.32",
            unit="%",
            caption="Scene15 NMI with 50% missing rate",
        ),
        entry(
            "Scene15",
            "Missing rate (%)",
            "10",
            unit="%",
            table=2,
            caption="Runtime experiment settings",
        ),
        entry(
            "Scene15",
            "Missing rate (%)",
            "50",
            unit="%",
            table=3,
            caption="Clustering evaluation settings",
        ),
        entry(
            "Scene15",
            ("50% missing rate", "Score"),
            "55",
            unit="%",
            table=4,
            caption="Runtime experiment scores at 50% missing rate",
        ),
        entry(
            "Scene15",
            "50% missing rate",
            "55",
            unit="%",
            table=5,
            caption="Runtime experiment scores at 50% missing rate",
        ),
    )
    topic = "Give the runtime and identify the missing rate used for timing."
    old = _v2(topic, book, "rate", [], lookups=("V1",))
    assert old["readings"] == 1 and not old["issues"]
    result = programs.run(
        topic, PAPERS, book, choice(proposal("rate", lookups=book)), "cpu", v3=True
    )
    assert result["alignment"]["version"] == programs.VERSION_V3
    assert result["readings"] == 1 and result["insights"][0]["cell_code"] == "V2"
    assert len(result["issues"]) == 4 and all(
        "not inherited from a condition" in issue for issue in result["issues"]
    )
    # The percentage condition still works when NMI is the requested measurement.
    nmi = programs.run(
        "Read NMI at 50% missing rate.",
        PAPERS,
        book,
        choice(proposal("NMI", lookups=("V1",))),
        "cpu",
        v3=True,
    )
    assert nmi["readings"] == 1 and not nmi["issues"]


TOTAL = "Budget one update for 10 deletions, then a total of 20 inference runs. For Alpha and Beta separately, give their update and inference times, add them and say which has the smaller total."


def total_fixture(beta="12", beta_runs="20"):
    book = together(
        entry(("# Deletions", "10"), "Alpha", "5", caption="Update time"),
        entry(
            ("# Inference Runs", "20"), "Alpha", "6", table=2, caption="Inference time"
        ),
        entry(("# Deletions", "10"), "Beta", "0", c=2, caption="Update time"),
        entry(
            ("# Inference Runs", beta_runs),
            "Beta (10 Deletions)",
            beta,
            table=2,
            c=2,
            caption="Inference time",
        ),
        entry(
            ("# Inference Runs", "20"),
            "Beta (20 Deletions)",
            "27",
            table=2,
            c=3,
            caption="Inference time",
        ),
    )
    rows = [
        {
            "id": "scope",
            "paper_id": "p",
            "page": 1,
            "bbox": [0.1, 0.2, 0.5, 0.22],
            "kind": "text",
            "text": "Alpha and Beta costs: update time (Table 1) and inference time (Table 2).",
        }
    ]
    return book, rows


def total_proposal(second="V4"):
    return proposal(
        "time",
        [op("add", "V1", "V2"), op("add", "V3", second)],
        ("V1", "V2", "V3", second),
    )


def test_v3_only_qualified_components_relax_duplicate_lookup():
    book, rows = total_fixture()

    def go(*plans, v3=True):
        return programs.run(
            TOTAL, PAPERS, book, choice(*plans), "cpu", rows=rows, v2=True, v3=v3
        )

    old = go(total_proposal(), v3=False)
    assert _results(old) == ["11.00", "12.00"] and len(old["issues"]) == 3
    valid = go(total_proposal())
    assert _results(valid) == ["11.00", "12.00"] and not valid["issues"]
    a, b = valid["alignment"]["operations"]
    assert a["component_controls"] == {
        "update": {"deletion": ["10"]},
        "inference": {"inference run": ["20"]},
    }
    assert b["component_controls"]["inference"] == {
        "deletion": ["10"],
        "inference run": ["20"],
    }
    assert "Alpha has a shorter total time than Beta. [P1 · p.1]" in final_synthesis(
        TOTAL, valid
    )
    wrong = go(total_proposal("V5"))
    assert _results(wrong) == ["11.00"]
    assert any("V5" in i and "expected 10" in i for i in wrong["issues"])
    assert "has a shorter total" not in final_synthesis(TOTAL, wrong)
    standalone = go(total_proposal(), proposal("time", lookups=("V1",)))
    assert any(
        "V1" in i and "Missing source binding for inference run=20" in i
        for i in standalone["issues"]
    )


def final_synthesis(topic, result, profile="accuracy-31c"):
    spec = report.attach(topic, {"facets": []}, {})
    return desk26.finish(
        {
            "topic": topic,
            "settings": {"accuracy_profile": profile},
            "slot_plan": spec,
            "papers": PAPERS,
            "insights": result["insights"],
            "evidence": result["evidence"],
            "previous_matrix": {},
            "charts": [],
            "claims": [],
        }
    )["synthesis"]


@pytest.mark.parametrize(
    "variant",
    [
        "tie",
        "missing evidence",
        "other row",
        "legacy",
        "not requested",
        "possibly partial list",
    ],
)
def test_v3_does_not_add_an_unsupported_total_conclusion(variant):
    book, rows = total_fixture(
        beta="11" if variant == "tie" else "12",
        beta_runs="10" if variant == "other row" else "20",
    )
    topic = TOTAL
    if variant == "not requested":
        topic = TOTAL.replace(" and say which has the smaller total", "")
    if variant == "possibly partial list":
        topic = TOTAL.replace(
            "For Alpha and Beta separately", "For Gamma, Alpha and Beta separately"
        )
    result = programs.run(
        topic, PAPERS, book, choice(total_proposal()), "cpu", rows=rows, v3=True
    )
    if variant == "missing evidence":
        result["evidence"] = [e for e in result["evidence"] if e["id"] != "scope"]
    assert "has a shorter total" not in final_synthesis(
        topic, result, "accuracy-31b" if variant == "legacy" else "accuracy-31c"
    )


TOTAL_PREFIX = "For Alpha and Beta, add the update time for 10 deletions and the total inference time for 20 inference runs. "


@pytest.mark.parametrize(
    "question",
    [
        "Which method has the lower total time?",
        "Which method has the lowest total time?",
        "Which method has the fastest total time?",
        "Which method has the shortest total elapsed time?",
        "Which method's total runtime is shortest?",
        "哪种方法总耗时最短？",
        "哪一个方法的总用时更少？",
        "总运行时间上谁最快？",
        "哪个方法有最低的总耗时？",
    ],
)
@pytest.mark.parametrize(
    "scenario", ["valid", "tie", "zero", "wrong runs", "missing scope"]
)
def test_v3_recognizes_explicit_total_time_comparisons(question, scenario):
    book, rows = total_fixture(
        beta={"tie": "11", "zero": "0"}.get(scenario, "12"),
        beta_runs="10" if scenario == "wrong runs" else "20",
    )
    topic = TOTAL_PREFIX + question
    out = programs.run(
        topic, PAPERS, book, choice(total_proposal()), "cpu", rows=rows, v3=True
    )
    if scenario == "missing scope":
        out["evidence"] = [e for e in out["evidence"] if e["id"] != "scope"]
    expected = (
        "Alpha 的总耗时比 Beta 短。 [P1 · p.1]"
        if report.req.zh(question)
        else "Alpha has a shorter total time than Beta. [P1 · p.1]"
    )
    synthesis = final_synthesis(topic, out)
    if scenario == "valid":
        assert _results(out) == ["11.00", "12.00"] and not out["issues"]
        assert expected in synthesis
        for old_profile in ("accuracy-30a", "accuracy-31a", "accuracy-31b"):
            assert expected not in final_synthesis(topic, out, old_profile)
    else:
        if scenario in {"zero", "tie"}:
            assert _results(out) == ["11.00", "0.00" if scenario == "zero" else "11.00"]
            assert not out["issues"]
        assert (
            "has a shorter total time" not in synthesis
            and "的总耗时比" not in synthesis
        )


@pytest.mark.parametrize(
    "question",
    [
        "",
        "What is the total time for each method?",
        "Which method has the lowest total memory usage?",
        "Which method has the lowest component time, excluding the total?",
        "哪个方法的峰值内存最低？分别列出总耗时。",
    ],
)
def test_v3_only_concludes_total_time_when_requested(question):
    book, rows = total_fixture()
    topic = TOTAL_PREFIX + question
    out = programs.run(
        topic, PAPERS, book, choice(total_proposal()), "cpu", rows=rows, v3=True
    )
    assert _results(out) == ["11.00", "12.00"] and not out["issues"]
    synthesis = final_synthesis(topic, out)
    assert "has a shorter total time" not in synthesis and "的总耗时比" not in synthesis


DIRECTION = "在同一张表中，缺失视图比例为 30% 时，Alpha 与 Beta 的 ACC 与 NMI 是否同向变化？分别计算 Alpha 减去 Beta 的有符号百分点差。"


@pytest.mark.parametrize(
    "variant",
    [
        "opposite",
        "same",
        "zero",
        "mixed condition",
        "different table",
        "unsupported",
        "different metric",
    ],
)
def test_v3_final_synthesis_compares_only_matching_directions(variant):
    cap = "ACC, NMI and ECE with 30% missing views"
    second = "ECE" if variant == "different metric" else "NMI"
    axis = "A100" if variant == "mixed condition" else "H100"
    t = 2 if variant == "different table" else 1
    b = {"same": "68", "zero": "61"}.get(variant, "56")
    book = together(
        entry("Alpha", ("ACC", "H100", "0.3"), "70", unit="%", caption=cap),
        entry("Beta", ("ACC", "H100", "0.3"), "74", r=2, unit="%", caption=cap),
        entry(
            "Alpha", (second, axis, "0.3"), "61", c=2, table=t, unit="%", caption=cap
        ),
        entry(
            "Beta", (second, axis, "0.3"), b, r=2, c=2, table=t, unit="%", caption=cap
        ),
    )
    selection = choice(
        proposal("ACC", [op("percentage_points", "V1", "V2", unit="pp")]),
        proposal(second, [op("percentage_points", "V3", "V4", unit="pp")]),
    )
    result = programs.run(DIRECTION, PAPERS, book, selection, "cpu", v3=True)
    if variant == "unsupported":
        result["insights"][-1]["status"] = "insufficient"
    synthesis = final_synthesis(DIRECTION, result)
    if variant == "opposite":
        assert "ACC下降，NMI上升，两者变化方向相反。 [P1 · p.1]" in synthesis
        assert "变化方向相反" not in final_synthesis(DIRECTION, result, "accuracy-31b")
        project = {
            "topic": DIRECTION,
            "settings": {"accuracy_profile": "accuracy-31c"},
            "slot_plan": report.attach(DIRECTION, {"facets": []}, {}),
            "papers": PAPERS,
            "insights": result["insights"],
            "evidence": result["evidence"],
            "strong": {},
            "charts": [],
        }
        report.update(project)
        assert "变化方向相反" in project["synthesis"]
    elif variant == "same":
        assert "ACC下降，NMI下降，两者同向变化。" in synthesis
    else:
        assert "两者" not in synthesis


def test_v3_prompt_and_policy_routing(monkeypatch):
    book, rows = total_fixture()
    inputs = []

    def complete(_client, _stage, role, _body, schema, _limit):
        inputs.append((role, schema))
        return choice(total_proposal())

    monkeypatch.setattr(programs.req, "complete", complete)
    monkeypatch.setattr(
        pipeline.compute, "make_input", lambda *_a, **_k: ("fixture", book)
    )
    result = pipeline.select_numbers(
        SimpleNamespace(name="cpu"),
        TOTAL,
        PAPERS,
        rows,
        {"kind": "calculation", "query": TOTAL},
        Policy(revision="accuracy-31c"),
    )
    assert (
        not result["issues"] and result["alignment"]["version"] == programs.VERSION_V3
    )
    assert len(inputs) == 1 and inputs[0][1] == programs.PROPOSAL_V2
    assert "experimental condition, not the measurement" in inputs[0][0]


@pytest.mark.parametrize(
    "source, printed, target, operator, question, expected",
    [
        ("FID", "", "", "subtract", "Alpha minus Beta FID.", ("2.00", "")),
        ("FID", "", "empty", "subtract", "Alpha minus Beta FID.", None),
        ("FID", "", "  ", "subtract", "Alpha minus Beta FID.", None),
        ("FID", "", "dimensionless", "subtract", "Alpha minus Beta FID.", None),
        ("FID", "", None, "subtract", "Alpha minus Beta FID.", None),
        ("FID", "", "unknown-unit", "subtract", "Alpha minus Beta FID.", None),
        ("time", "s", "s", "subtract", "Alpha minus Beta time.", ("2.00", "s")),
        ("time", "s", "ms", "subtract", "Alpha minus Beta time.", ("2000.00", "ms")),
        (
            "FID",
            "%",
            "pp",
            "percentage_points",
            "Alpha minus Beta FID in percentage points.",
            ("2.00", "pp"),
        ),
        (
            "FID",
            "",
            "%",
            "relative_change",
            "Relative change in FID from Beta to Alpha.",
            ("100.00", "%"),
        ),
    ],
)
def test_v4_result_units(source, printed, target, operator, question, expected):
    book = together(
        entry("Alpha", source, "4", unit=printed, caption=source),
        entry("Beta", source, "2", unit=printed, caption=source, r=2),
    )
    selection = choice(proposal(source, [op(operator, "V1", "V2", unit=target)]))
    out = programs.run(question, PAPERS, book, selection, "cpu", v4=True)
    calcs = [i["calculation"] for i in out["insights"] if i["kind"] == "calculation"]
    if expected:
        assert not out["issues"]
        assert [(c["result"], c["unit"]) for c in calcs] == [expected]
    else:
        assert not calcs and out["issues"]
        assert "groups[0].operations[0].unit:" in out["issues"][0]
        assert '"unit":""' in out["issues"][0]
        if target == "unknown-unit":
            assert "Units are not compatible" in out["issues"][0]
    if target in {"empty", "dimensionless", "unknown-unit"}:
        old = programs.run(question, PAPERS, book, selection, "cpu", v3=True)
        assert old["alignment"]["version"] == programs.VERSION_V3
        assert _results(old) == (["2.00"] if target == "dimensionless" else [])
        if target == "unknown-unit":
            assert "Units are not compatible" in old["issues"]
        assert not any(
            "groups[0].operations[0].unit" in issue for issue in old["issues"]
        )


@pytest.mark.parametrize("corrected", [False, True])
def test_v4_retry_requires_model_to_fix_the_named_unit_field(monkeypatch, corrected):
    book = together(
        entry("Alpha", "FID", "4", unit="", caption="FID"),
        entry("Beta", "FID", "2", unit="", caption="FID", r=2),
    )
    calls = []

    def complete(_client, stage, role, body, schema, _limit):
        assert schema == programs.PROPOSAL_V2
        assert '{"op":"subtract","codes":["V1","V2"],"unit":"",' in role
        if calls:
            assert stage == "check cells"
            assert 'groups[1].operations[0].unit: invalid unit "empty"' in body
            assert 'use the JSON field "unit":""' in body
            assert "do not repeat an invalid value unchanged" in role
        unit = "" if calls and corrected else "empty"
        calls.append(stage)
        return choice(
            proposal("FID", lookups=book),
            proposal("FID", [op("subtract", "V1", "V2", unit=unit)]),
        )

    monkeypatch.setattr(programs.req, "complete", complete)
    monkeypatch.setattr(
        pipeline.compute, "make_input", lambda *_a, **_k: ("fixture", book)
    )
    topic = "Alpha minus Beta FID."
    out = pipeline.select_numbers(
        SimpleNamespace(name="cpu"),
        topic,
        PAPERS,
        [],
        {"kind": "calculation", "query": topic},
        Policy(revision="accuracy-31d"),
    )
    assert calls == ["locate cells", "check cells"] and len(out["attempts"]) == 2
    assert out["alignment"]["version"] == programs.VERSION_V4
    assert out["attempts"][0]["issues"]
    assert [t["groups"][1]["operations"][0]["unit"] for t in out["trials"]] == [
        "empty",
        "" if corrected else "empty",
    ]
    if corrected:
        assert not out["issues"] and _results(out) == ["2.00"]
    else:
        assert out["attempts"][1]["issues"] == out["attempts"][0]["issues"]
        assert not out["computed"] and out["issues"] and out["readings"] == 2


def test_v4_keeps_v3_comparison_synthesis():
    book, rows = total_fixture()
    out = programs.run(
        TOTAL, PAPERS, book, choice(total_proposal()), "cpu", rows=rows, v4=True
    )
    assert "Alpha has a shorter total time than Beta. [P1 · p.1]" in final_synthesis(
        TOTAL, out, "accuracy-31d"
    )


@pytest.mark.parametrize("corrected", [False, True])
def test_v4_unknown_unit_in_actual_planner_retry_prompt(monkeypatch, corrected):
    book = together(
        entry("Tuned", "FID", "3.85", unit="", caption="FID"),
        entry("Untuned", "FID", "4.47", unit="", caption="FID", r=2),
    )
    topic = "Tuned minus Untuned FID."
    calls = []

    def complete(_client, stage, role, body, _schema, _limit):
        calls.append((stage, role, body))
        unit = "" if len(calls) == 2 and corrected else "wibble"
        return choice(
            proposal("FID", lookups=("V1", "V2")),
            proposal("FID", [op("subtract", "V1", "V2", unit=unit)]),
        )

    monkeypatch.setattr(programs.req, "complete", complete)
    args = (
        SimpleNamespace(name="cpu"),
        topic,
        PAPERS,
        [],
        {"kind": "calculation", "query": topic},
        "fixture",
        book,
    )
    out = pipeline.select_program(*args, v4=True)
    assert [call[0] for call in calls] == ["locate cells", "check cells"]
    assert 'groups[1].operations[0].unit: invalid unit "wibble"' in calls[1][2]
    assert (
        '"unit":""' in calls[1][2] and "compatible with its result scale" in calls[1][2]
    )
    assert [trial["groups"][1]["operations"][0]["unit"] for trial in out["trials"]] == [
        "wibble",
        "" if corrected else "wibble",
    ]
    assert _results(out) == (["-0.62"] if corrected else [])
    assert (
        not out["issues"]
        if corrected
        else out["attempts"][0]["issues"]
        == out["attempts"][1]["issues"]
        == out["issues"]
    )
    calls.clear()
    legacy = pipeline.select_program(*args, v3=True)
    assert legacy["attempts"][0]["issues"][0] == "Units are not compatible"
    assert "groups[1].operations[0].unit" not in calls[1][2]


def test_v4_does_not_blame_output_unit_for_incompatible_operands():
    book = together(
        entry("Alpha", "time", "4", unit="s"),
        entry("Beta", "time", "2", unit="GB", r=2),
    )
    out = programs.run(
        "Alpha minus Beta time.",
        PAPERS,
        book,
        choice(proposal("time", [op("subtract", "V1", "V2")])),
        "cpu",
        v4=True,
    )
    assert not out["computed"] and "Units are not compatible" in out["issues"]
    assert not any("operations[0].unit" in issue for issue in out["issues"])


@pytest.mark.parametrize("operator", ["subtract", "percentage_points"])
def test_v4_percent_is_not_a_percentage_point_output(operator):
    book = together(
        entry("Alpha", "ACC", "80", unit="%", caption="ACC"),
        entry("Beta", "ACC", "70", unit="%", caption="ACC", r=2),
    )
    out = programs.run(
        "Alpha minus Beta ACC in percentage points.",
        PAPERS,
        book,
        choice(proposal("ACC", [op(operator, "V1", "V2", unit="%")])),
        "cpu",
        v4=True,
    )
    assert not out["computed"]
    assert 'groups[0].operations[0].unit: invalid unit "%"' in out["issues"][0]
    assert '"pp" for percentage points' in out["issues"][0]
