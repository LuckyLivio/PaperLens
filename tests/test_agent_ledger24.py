"""Ledger contract checks use the frozen development logs. No formal data or inference."""

import csv
import json
from copy import deepcopy

import pytest

from eval24 import ledger


@pytest.fixture(scope="module")
def dev():
    tracks = {t: ledger.read(ledger.ARTIFACTS / f"dev-{t}.jsonl.gz") for t in ledger.DEV}
    questions = ledger.read(ledger.BASE / "dev/questions.jsonl")
    raw = ledger.index_tracks(tracks, questions, "dev", "dev")
    final = {ledger.key(r): r for r in ledger.read(ledger.ARTIFACTS / "all.jsonl.gz")}
    return tracks, questions, raw, final


def test_dev_ledger_reconciles_all_archived_usage(dev, tmp_path):
    _, _, raw, final = dev
    data, samples = ledger.run("dev")
    assert len(samples) == data["rows"] == len(raw) == 128
    assert len(data["arms"]) == 13
    assert sum(a["total_tokens"] for a in data["arms"]) == sum(r["budget"]["tokens"] for r in final.values())
    assert all(r["pipeline_seconds"] == final[ledger.key(r)]["seconds"] for r in samples)
    focus = next(a for a in data["arms"] if a["arm"] == "focus")
    assert (focus["llm_calls"], focus["two_calls"], focus["draft_length"]) == (18, 8, 1)
    assert (focus["draft_final"], focus["review_final"], focus["output_tokens"]) == (1029, 197, 14769)
    assert focus["combined_tps"] == pytest.approx(focus["output_tokens"] / focus["model_seconds"])
    assert focus["cold_n"] + focus["warm_n"] == 10
    assert focus["max_device_MiB"] > 0 and focus["max_torch_peak_MiB"] is None
    matrix = next(a for a in data["arms"] if a["arm"] == "matrix")
    assert matrix["max_torch_peak_MiB"] > 0 and matrix["model_seconds"] is None
    assert matrix["draft_output"] == matrix["output_tokens"] and matrix["draft_final"] is None
    ledger.write(tmp_path, data, samples)
    assert json.loads((tmp_path / "ledger.json").read_bytes()) == data
    assert "focus" in (tmp_path / "ledger.md").read_text("utf8")
    with (tmp_path / "samples.csv").open(encoding="utf-8-sig") as fp:
        assert len(list(csv.DictReader(fp))) == len(samples)


def test_dropped_length_output_keeps_cost_not_final_text(dev):
    _, _, raw, final = dev
    row = next(r for r in raw.values() if r["arm"] == "small" and r["usage"]["finish"] == "length")
    result = ledger.reconcile(row, final[ledger.key(row)], raw[row["id"], "matrix"])
    assert result["draft_empty"] == result["draft_length"] == result["no_parsed_result"] == 1
    assert result["draft_output"] == 2560 and result["total_tokens"] > 2560 and result["draft_final"] is None


def test_formal_design_checks_each_rotated_arm_without_opening_formal_files():
    questions = [{"id": str(i), "topic": f"fixture-{i}"} for i in range(54)]
    tracks = {}
    for track, arms in ledger.FORMAL.items():
        tracks[track] = [
            q | {"arm": arm, "seal": "fixture", "cold": i == 0 and j == 0}
            for i, q in enumerate(questions)
            for j, arm in enumerate(arms[i % len(arms) :] + arms[: i % len(arms)])
        ]
    assert len(ledger.index_tracks(tracks, questions, "heldout", "fixture")) == 54 * 6
    with pytest.raises(ValueError, match="row count"):
        ledger.index_tracks(tracks | {"oss": tracks["oss"][:-1]}, questions, "heldout", "fixture")
    with pytest.raises(ValueError, match="seal mismatch"):
        ledger.index_tracks(tracks, questions, "heldout", "different")
    tracks["oss"][1], tracks["oss"][2] = tracks["oss"][2], tracks["oss"][1]
    with pytest.raises(ValueError, match="order"):
        ledger.index_tracks(tracks, questions, "heldout", "fixture")


@pytest.mark.parametrize(
    "field", ["raw", "usage", "events", "budget", "evidence", "seconds", "slot_plan", "cold"]
)
def test_screen_cannot_change_generation_inputs_or_bill(dev, field):
    _, _, raw, final = dev
    key = next(k for k in raw if k[1] == "focus")
    altered = final[key] | {field: 0 if field == "seconds" else None}
    with pytest.raises(ValueError, match="changed"):
        ledger.match_screen(raw[key], altered)


@pytest.mark.parametrize("arm", ["oss", "small", "oss-guided", "read", "focus"])
def test_reordered_shortlist_detected_even_if_screen_agrees(dev, arm):
    _, _, raw, final = dev
    key = next(k for k in raw if k[1] == arm)
    changed = {"evidence": list(reversed(raw[key]["evidence"]))}
    with pytest.raises(ValueError, match="common"):
        ledger.reconcile(raw[key] | changed, final[key] | changed, raw[key[0], "matrix"])


def test_inconsistent_editor_bill_or_missing_screen_detected(dev):
    tracks, questions, raw, final = dev
    key = next(k for k, r in raw.items() if r["arm"] == "focus" and r["usage"].get("review"))
    usage = deepcopy(raw[key]["usage"])
    usage["review"]["output"] += 1
    with pytest.raises(ValueError, match="inconsistent output"):
        ledger.reconcile(raw[key] | {"usage": usage}, final[key] | {"usage": usage}, raw[key[0], "matrix"])
    with pytest.raises(ValueError, match="Missing screened"):
        ledger.audit(tracks, questions, list(final.values())[:-1], "dev", "dev")
    with pytest.raises(ValueError, match="duplicate screen"):
        ledger.audit(tracks, questions, [*final.values(), final[key]], "dev", "dev")


def test_card_mutation_detected_even_for_common_matrix(dev):
    _, _, raw, _ = dev
    r = next(x for x in raw.values() if x["arm"] == "matrix")
    altered = deepcopy(r)
    altered["evidence"][0]["text"] += " changed"
    with pytest.raises(ValueError, match="outside the paper pool"):
        ledger.check_sources({"matrix": [altered]}, ledger.read(ledger.BASE / "dev/papers.jsonl"))
