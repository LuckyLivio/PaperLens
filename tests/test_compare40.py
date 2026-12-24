"""CPU-only checks for development-score provenance and read-only legacy pairing."""

import hashlib
import json

import pytest

from scripts import audit40, compare40


@pytest.mark.parametrize("component", ["questions", "locators", "papers"])
def test_changed_material_fails_even_with_an_unchanged_denominator(tmp_path, component):
    hashes = {}
    for name in ("prompts", "sources", "papers", "questions", "locators"):
        path = tmp_path / (name + ".jsonl")
        path.write_bytes(b'{"value":"first"}\n')
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    frozen = json.dumps({"role": "development", "sha256": hashes}).encode()
    (tmp_path / "manifest.json").write_bytes(frozen)
    assert audit40.materials_digest(tmp_path) == hashlib.sha256(frozen).hexdigest()
    (tmp_path / (component + ".jsonl")).write_bytes(b'{"value":"other"}\n')
    with pytest.raises(ValueError, match="scoring materials"):
        audit40.materials_digest(tmp_path)


def test_new_pair_rejects_mismatched_digests_without_loading_keys(monkeypatch):
    def counts(tag):
        return {
            "input": "same",
            "pdfs": "same",
            "summary": {"scoring": {}, "scoring_materials_sha256": tag * 64},
        }, []

    monkeypatch.setattr(compare40, "load", counts)
    monkeypatch.setattr(audit40, "regrade_legacy", lambda run: pytest.fail("legacy"))
    with pytest.raises(ValueError, match="materials differ"):
        compare40.compare("a", "b")
    with pytest.raises(ValueError, match="Invalid scoring"):
        compare40.compare("a", "")


@pytest.mark.parametrize("left,right", [("31D", "A"), ("P", "R"), ("B", "C")])
def test_local_historical_pair_regrades_without_writes(left, right):
    tags = ["26-DEV40-" + s for s in (left, right)]
    paths = [
        audit40.HOME / "runs" / (tag + suffix)
        for tag in tags
        for suffix in ("-audit.json", ".jsonl.gz")
    ]
    if not all(path.exists() for path in paths):
        pytest.skip("Private development archives not installed")
    before = [audit40.ledger.sha(p) for p in paths]
    result = compare40.compare(*tags)
    assert result["regraded"] == tags
    cohort = "pilot" if left == "P" else "development"
    assert result["scoring_materials_sha256"] == audit40.LEGACY_MANIFESTS[cohort]
    assert [audit40.ledger.sha(p) for p in paths] == before


def test_legacy_recheck_detects_swapped_fact_ids_even_if_hit_count_matches(
    tmp_path, monkeypatch
):
    tag = "26-DEV40-CPU"
    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr(audit40, "HOME", tmp_path)
    manifest = {"cohort": "pilot", "profile": "example"}
    (runs / (tag + "-manifest.json")).write_text(json.dumps(manifest))
    archive = runs / (tag + ".jsonl.gz")
    archive.write_bytes(b"fixture")
    summary = {
        "scoring": audit40.scoring_version(),
        "archive_sha256": audit40.ledger.sha(archive),
    }
    row = {"id": "q1", "run_id": "first", "hits": [1]}
    audit = {"summary": summary, "items": [row]}
    (runs / (tag + "-audit.json")).write_text(json.dumps(audit))
    run = {
        "run": tag,
        "policy": {"revision": manifest["profile"]},
        "summary": summary,
        "input": "same",
        "pdfs": "same",
        "records": [{"hits": 1}],
    }
    monkeypatch.setattr(audit40.ledger, "read", lambda path: [row])
    monkeypatch.setattr(audit40, "development", lambda *a, **kw: (None, "a" * 64))
    monkeypatch.setattr(audit40, "label", lambda row, judge: {"hits": [0]})
    with pytest.raises(ValueError, match="Local grading mismatch"):
        audit40.regrade_legacy(run)


def test_pair_requires_fixed_reader_controls(monkeypatch):
    def counts(tag):
        return {
            "input": "same",
            "pdfs": "same",
            "summary": {"scoring": {}, "scoring_materials_sha256": "a" * 64},
            "policy": {
                "revision": tag,
                "model": "fixed",
                "budget": 1200 if tag == "B" else 9800,
            },
        }, []

    monkeypatch.setattr(compare40, "load", counts)
    with pytest.raises(ValueError, match="runtime controls"):
        compare40.compare("A", "B")
