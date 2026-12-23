"""Validate the pilot references without fetching or scoring any answers."""
import hashlib
import json
from pathlib import Path
import re

BASE = Path(__file__).parent
REPORT = BASE.parent / "artifacts/general_eval/scholar_sources.json"
LOCAL = BASE.parent / ".local/agent21/scholar_corpus.jsonl"


def test_rubric_scope():
    pilot = list(map(json.loads,(BASE/"scholar_cs.jsonl").read_text(encoding="utf8").splitlines()))
    assert len(set(q["case_id"] for q in pilot)) == 5
    assert sum(len(q["rubric"]) for q in pilot) == 22
    for q in pilot:
        assert q["topic"] and all(q["rubric"])
        assert len(q["rubric"]) == len(q["weights"]) == len(q["names"])
        assert abs(sum(q["weights"]) - .60) < 1e-9
    report = json.loads(REPORT.read_bytes())
    assert [q["id"] for q in pilot] == [r["id"] for r in report["cases"]]


def test_pilot_disjoint_source_manifest():
    def keys(p):
        title = re.sub(r"\W+", "", p["title"].casefold())
        return {title, p["id"]} | ({p["doi"].casefold()} if p.get("doi") else set())
    used = set()
    for split in ("dev","test"):
        for p in map(json.loads,(BASE/f"{split}_papers.jsonl").read_text(encoding="utf8").splitlines()):
            used.update(keys(p))
    report = json.loads(REPORT.read_bytes())
    for case in report["cases"]:
        assert len(case["retained"]) == 8
        for p in case["retained"]:
            assert p["id"] in case["searches"][p["search"]-1]["returned"]
            assert "abstract" not in p and len(p["abstract_sha256"]) == 64
            assert not (keys(p) & used)
            used.update(keys(p))
    if LOCAL.exists():
        raw = LOCAL.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == report["corpus_sha256"]
        for row, case in zip(map(json.loads, raw.splitlines()), report["cases"], strict=True):
            assert row["id"] == case["id"]
            for p, ref in zip(row["papers"],case["retained"],strict=True):
                assert p["id"] == ref["id"] and p["abstract"]
                assert hashlib.sha256(p["abstract"].encode()).hexdigest() == ref["abstract_sha256"]
