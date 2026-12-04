import json
from pathlib import Path

import pytest

from paperlens.laboratory import checkpoint, laboratory_payload


ROOT = Path(__file__).resolve().parents[1]


def test_laboratory_reports_separate_frozen_benchmarks():
    result = laboratory_payload(ROOT)
    qasper, pdf = result["qasper"], result["pdf"]
    assert [(row["papers"], row["questions"]) for row in qasper["splits"]] == [(823, 2098), (276, 888), (348, 1113)]
    assert qasper["previous_test_papers_excluded"] == 60
    assert qasper["contrasts"][0]["delta_mrr"] == pytest.approx(.06596491978)
    assert qasper["contrasts"][0]["paired_question_ci95"][0] > 0
    assert qasper["contrasts"][1]["paired_question_ci95"][0] < 0
    assert (pdf["papers"], pdf["questions"], pdf["unmapped_questions"]) == (14, 62, 11)
    assert (pdf["prior_v2_papers"], pdf["prior_v1_papers"]) == (13, 1)
    assert pdf["contrasts"][0]["mrr_delta"] == pytest.approx(.07698445232)
    assert pdf["contrasts"][0]["ci95"][0] > 0
    assert pdf["contrasts"][1]["ci95"][0] < 0 < pdf["contrasts"][1]["ci95"][1]
    assert [case["ranks"]["selected"] for case in pdf["examples"]] == [1, 3]


def test_epoch_records_and_actual_checkpoint_shapes():
    result = laboratory_payload(ROOT)
    assert {(run["group"], run["seed"]) for run in result["training"]["runs"]} == {
        (group, seed) for group in ("uniform", "hard") for seed in (17, 23, 41)
    }
    for run in result["training"]["runs"]:
        assert run["epoch_seconds"] == pytest.approx(sum(row["seconds"] for row in run["epochs"]))
        assert run["best_epoch"] in {row["epoch"] for row in run["epochs"]}
        assert run["first_step"]["output_update_l2"] > 0
    for model in result["checkpoints"]:
        assert model["recorded_parameters"] == 39489
        if not (ROOT / "artifacts" / "v2" / "models" / model["file"]).is_file():
            assert model["verification"] == "unavailable"
            continue
        assert model["verification"] == "verified"
        assert model["verified_parameters"] == sum(row["parameters"] for row in model["tensors"]) == 39489
        shapes = {row["name"]: row["shape"] for row in model["tensors"]}
        assert [shapes[name] for name in ("projection.weight", "hidden.0.weight", "hidden.3.weight", "output.weight")] == [
            [32, 1024], [64, 71], [32, 64], [1, 32]
        ]


def test_checkpoint_verification_distinguishes_missing_and_corrupt_file(tmp_path):
    meta = ROOT / "artifacts" / "v2" / "models" / "selected.json"
    metadata = json.loads(meta.read_text(encoding="utf-8"))
    (tmp_path / meta.name).write_text(json.dumps(metadata), encoding="utf-8")
    absent = checkpoint(tmp_path, "selected", "hard")
    assert absent["verification"] == "unavailable" and absent["verified_parameters"] is None
    (tmp_path / metadata["checkpoint"]).write_bytes(b"invalid checkpoint")
    corrupt = checkpoint(tmp_path, "selected", "hard")
    assert corrupt["verification"] == "failed" and corrupt["verified_parameters"] is None
