import gzip
import json

import pytest

from scripts.audit_agent31_run import export


def fixture(tmp_path):
    archive = tmp_path / "run.jsonl.gz"
    scores = tmp_path / "scores.jsonl"
    with gzip.open(archive, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"id": "sample", "topic": "Compare values", "status": "failed", "error": "timeout", "audit": {"numbers": {"trials": [{"unit": "wrong"}]}}}) + "\n")
    scores.write_text(json.dumps({"id": "sample", "complete": 0, "facts": 2, "hits": [], "n_calc": 1, "calculation_hits": []}) + "\n", encoding="utf-8")
    return archive, scores


def test_export_keeps_failure_denominator_and_pending_semantics(tmp_path):
    archive, scores = fixture(tmp_path)
    before = archive.read_bytes(), scores.read_bytes()
    out = export(archive, scores, tmp_path / "review.json")
    assert out["question_count"] == 1
    assert out["automatic"]["execution_failures"] == 1
    assert out["automatic"]["fact_total"] == 2
    assert out["citation_support_rate"] is None
    assert out["semantic_complete_rate"] is None
    assert out["questions"][0]["numeric_trials"] == [{"unit": "wrong"}]
    assert out["questions"][0]["semantic_audit"]["status"] == "pending"
    assert before == (archive.read_bytes(), scores.read_bytes())
    with pytest.raises(FileExistsError):
        export(archive, scores, tmp_path / "review.json")


def test_export_rejects_mismatched_scores(tmp_path):
    archive, scores = fixture(tmp_path)
    scores.write_text(json.dumps({"id": "other"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sets differ"):
        export(archive, scores, tmp_path / "review.json")
    assert not (tmp_path / "review.json").exists()


def test_export_rejects_duplicate_scores(tmp_path):
    archive, scores = fixture(tmp_path)
    scores.write_text(scores.read_text("utf-8") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        export(archive, scores, tmp_path / "review.json")
