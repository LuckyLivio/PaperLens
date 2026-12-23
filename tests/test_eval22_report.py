"""CPU-only report checks. No official evaluation files or model execution."""

import csv
import gzip
import json
from io import BytesIO
from pathlib import Path

import pytest

from eval22 import report

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "general_eval/dev.jsonl"
RUN = ROOT / "artifacts/agent22/dev-small4.jsonl"


def contrast(values):
    left, right = {}, {}
    for j, (cluster, x, y) in enumerate(values):
        left[j] = {"cluster": cluster, "score": x}
        right[j] = {"cluster": cluster, "score": y}
    return report.paired(left, right, "score")


def test_bootstrap_resamples_whole_clusters():
    # The two possible singleton-cluster replicates are -1 and +1. Task-wise
    # resampling would concentrate around +0.8 and lose the negative extreme.
    rows = [("A", 1, 0)] * 9 + [("B", 0, 1)]
    result = contrast(rows)
    assert result["paired"] == 10 and result["clusters"] == 2
    assert result["mean_delta"] == pytest.approx(0.8)
    assert result["ci_low"] == -1 and result["ci_high"] == 1
    assert result == contrast(list(reversed(rows)))


def test_exact_sign_excludes_ties_and_missing():
    result = contrast([("A", 1, 0)] * 6 + [("B", 0.2, 0.2), ("C", None, 1), ("D", 1, None)])
    assert (result["wins"], result["ties"], result["losses"]) == (6, 1, 0)
    assert result["mean_delta"] == pytest.approx(6 / 7)
    assert result["paired"] == 7 and result["n_eff"] == 6
    assert result["p_two_sided"] == pytest.approx(2 / 64)
    assert result["clusters"] == 2


def test_no_comparable_values_or_only_one_cluster():
    empty = contrast([("A", None, 1)])
    assert empty["paired"] == 0 and empty["p_two_sided"] is None and empty["ci_low"] is None
    tied = contrast([("A", 0.4, 0.4), ("A", 0.8, 0.8)])
    assert tied["p_two_sided"] is None and tied["n_eff"] == 0 and tied["mean_delta"] == 0
    assert tied["ci_low"] is None and tied["ci_high"] is None


def test_old_scores_filter_model_only(monkeypatch):
    q = report.read_jsonl(QUESTIONS)[0]
    n = len(q["refs"])
    metrics = {k: None for k in report.QUALITY}
    metrics.update(complete=0, abstained=1, counts={"refs": n}, hits={"ranks": {}, "cited": []})
    keep = {"origin": "model", "status": "supported", "text": "A"}

    def check(question, cards, selected):
        assert question == q and cards == [] and selected == [keep]
        return metrics | {"cited_recall": 0.0}

    monkeypatch.setattr(report, "score", check)
    row = {
        "arm": "old",
        "id": q["id"],
        "topic": q["topic"],
        "metrics": metrics,
        "evidence": [],
        "insights": [keep, keep | {"status": "conflict"}, keep | {"origin": "extract"}],
        "seconds": 1.2,
        "budget": {"tokens": 0},
    }
    sample = report.observation(row, q)
    assert sample["model_cited_recall"] == 0.0
    assert sample["completion_tokens"] is None and sample["tokens"] == 0


@pytest.fixture
def development():
    if not RUN.exists():
        pytest.skip("Optional dev-small4 log is not present")
    return report.read_jsonl(RUN), report.read_jsonl(QUESTIONS)


def test_two_arms_missing_and_denominators(development):
    rows, qs = development
    # Duplicate a real run in memory, dropping one case in one arm only.
    both = [r | {"arm": "other"} for r in rows[1:]] + [
        r | {"arm": "full", "metrics": r["score"]} for r in rows
    ]
    both.append(rows[0] | {"arm": "initial"})
    summary, samples, groups = report.calculate(both, qs)
    assert summary["excluded_updates"] == {"initial": 1}
    assert summary["reference"] == "full" and len(summary["paired"]) == len(report.PRIMARY)
    assert summary["missing"] == {"other": [rows[0]["id"]]}
    assert len(samples) == 2 * len(rows) - 1
    full = summary["arms"]["full"]
    assert full["n"] == len(qs) == full["passed"] + full["failed"]
    assert full["passed"] == sum(r["score"]["complete"] for r in rows)
    assert full["pooled"]["cited_recall"]["denominator"] == sum(len(q["refs"]) for q in qs)
    assert full["valid_n"]["model_cited_recall"] == sum(bool(q["refs"]) for q in qs)
    assert full["valid_n"]["correct_refusal"] == sum(q["kind"] == "unanswerable" for q in qs)
    assert full["cost_totals"]["tokens"] == sum(r["budget"]["tokens"] for r in rows)
    assert all(x["wins"] == x["losses"] == 0 and x["mean_delta"] == 0 for x in summary["paired"])
    buffer = BytesIO()
    report.plot_intervals(summary, buffer)
    assert buffer.getvalue().startswith(b"\x89PNG")
    for field in ("all", "kind", "domain", "cluster", "scope"):
        split = [g for g in groups if g["arm"] == "other" and g["split_by"] == field]
        assert sum(g["n"] for g in split) == len(rows) - 1
        assert sum(g["missing"] for g in split) == 1


def test_bad_keys_do_not_silently_reweight(development):
    rows, qs = development
    with pytest.raises(ValueError, match="duplicated result"):
        report.calculate(rows + rows[:1], qs)
    with pytest.raises(ValueError, match="duplicated question"):
        report.calculate(rows, qs + qs[:1])
    with pytest.raises(ValueError, match="cluster"):
        report.calculate(rows, [q | {"cluster": ""} for q in qs])
    with pytest.raises(ValueError, match="Topic mismatch"):
        report.calculate([rows[0] | {"topic": "other topic"}], qs)


def test_gzip_and_plain_log_round_trip(development, tmp_path):
    rows, _ = development
    archive = tmp_path / "dev.jsonl.gz"
    archive.write_bytes(gzip.compress(RUN.read_bytes(), mtime=0))
    paths = tmp_path / "original", tmp_path / "compressed"
    plain = report.report(RUN, QUESTIONS, paths[0])
    gz = report.report(archive, QUESTIONS, paths[1])
    assert plain["arms"] == gz["arms"] and plain["main_rows"] == len(rows)
    for name in ("samples.csv", "failures.csv", "by_group.csv", "paired.csv", "overview.png"):
        assert (paths[0] / name).read_bytes() == (paths[1] / name).read_bytes()
    assert (paths[0] / "overview.png").read_bytes().startswith(b"\x89PNG")
    assert json.loads((paths[1] / "summary.json").read_text("utf8")) == gz
    assert "实际题数" in (paths[0] / "report.md").read_text("utf8")
    with (paths[1] / "samples.csv").open(encoding="utf-8-sig") as fp:
        assert len(list(csv.DictReader(fp))) == len(rows)
