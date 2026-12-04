import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from paperlens.app import Library
from paperlens.rank_v2.runtime import UNIFORM_METHOD
from paperlens.ranking.cross_encoder import ANSWER_INSTRUCTION, DEFAULT_INSTRUCTION
from paperlens.ranking.hybrid import CONTROL, HYBRID, fuse_ranks, rerank_rows


def test_rrf_deduplicates_votes_and_breaks_ties_by_id():
    lexical = ["b", "b", "a", "x"]
    semantic = ["a", "b", "y"]
    rows = fuse_ranks(lexical, semantic, 3)
    assert [row["paragraph_id"] for row in rows] == ["a", "b", "x"]
    assert rows[0]["rrf_score"] == rows[1]["rrf_score"] == 1 / 61 + 1 / 62
    assert rows[2]["semantic_rank"] is None and rows[2]["fusion_rank"] == 3
    assert len(fuse_ranks([], semantic, 20)) == 3
    ordered = rerank_rows(rows, [-2, -2, 3])
    assert [(r["paragraph_id"], r["final_rank"]) for r in ordered] == [("x", 1), ("a", 2), ("b", 3)]
    with pytest.raises(ValueError):
        rerank_rows(rows, [0])
    with pytest.raises(ValueError):
        rerank_rows(rows, [0, 0, float("nan")])


def test_search_dispatch_cache_isolation_and_location(tmp_path, monkeypatch):
    # Distinct deterministic test doubles verify dispatch without official GPU assets.
    selected = tmp_path / "selection.json"
    lib = Library(tmp_path / "data", "native", Path("python"), tmp_path, None, tmp_path,
                  tmp_path, hybrid_selection=selected)
    row = {"id": "c" * 64, "profile": lib.profile}
    doc_path = lib.document_json(row["id"])
    doc_path.parent.mkdir()
    source = {"block_id": "b0", "page_index": 3, "bbox": [.1, .2, .5, .6]}
    docs = [{"paragraph_id": pid, "text": t, "section_id": "s", "section_path": ["Section"],
             "sources": [source]} for pid, t in [("a", "first"), ("b", "second")]]
    doc_path.write_text(json.dumps({"paragraphs": docs}))
    calls = []

    def rank(query, paragraphs, method, limit):
        calls.append(method)
        return [(p.id, i) for i, p in enumerate(reversed(paragraphs), 1)]

    lib.rank_instance = SimpleNamespace(model_info=lambda: {"embedding_revision": "revision"},
                                        _metadata=lambda: {"embedding_config": {}, "encoder_sha256": "embed"},
                                        rank=rank)
    weights = b"synthetic fixture checkpoint"
    (tmp_path / "test.pt").write_bytes(weights)
    selection = {"checkpoint": "test.pt", "sha256": hashlib.sha256(weights).hexdigest(), "config": {"alpha": .08}}
    def compare(stable, query, paragraphs, count):
        calls.append(UNIFORM_METHOD)
        return {"results": [{"paragraph_id": p.id} for p in paragraphs]}
    lib.experimental[UNIFORM_METHOD] = ("v2_uniform", SimpleNamespace(directory=tmp_path,
        selection=lambda info: selection, compare=compare))
    signature = {"revision": "frozen", "batch_size": 8, "max_length": 1024, "files_sha256": {},
                 "template_sha256": "template", "padding": "left", "attention": "sdpa", "score": "yes-no",
                 "device": "test"}
    settings = {"budget": 20, "instruction_key": "answer", "instruction": ANSWER_INSTRUCTION,
                "batch_size": 8, "max_length": 1024, "rrf_k": 60, "scorer": dict(signature),
                "frozen_files": {"artifacts/v2/models/selected_random_only.pt": selection["sha256"]}}
    selected.write_text(json.dumps(settings))
    def score(query, passages, instruction):
        calls.append("joint")
        return [len(text) for text in passages]
    lib.cross_encoder = SimpleNamespace(fingerprint=lambda: dict(signature), score=score)
    monkeypatch.setattr(lib, "model_info", lambda: {})
    monkeypatch.setattr(lib, "embedding_identity", lambda: {"revision": "fixture"})
    monkeypatch.setattr(lib, "candidate_set", lambda doc, *_: doc["paragraphs"])

    def search(method=HYBRID, question="A question?", limit=1):
        return lib.search(row, question, method, limit, reconstruction=False)

    first = search()
    assert calls == ["bm25", UNIFORM_METHOD, "joint"]
    assert first["results"][0]["sources"] == [source]
    assert first["results"][0]["paragraph_id"] == "b"
    assert first["results"][0]["retrieval"]["final_rank"] == 1
    assert first["serving"]["weights_sha256"] == selection["sha256"]
    assert first["reconstruction"]["mode"] == "reconstructed"
    assert search()["cache_hit"] and calls.count("joint") == 1
    assert not search(CONTROL)["cache_hit"] and calls[-3:] == ["bm25", "qwen", "joint"]
    assert not search(question="Another question?")["cache_hit"]
    assert not search(limit=2)["cache_hit"]
    selected.write_text(json.dumps(settings | {"budget": 30, "instruction_key": "official", "instruction": DEFAULT_INSTRUCTION}))
    assert not search()["cache_hit"]
    signature["device"] = "another device"
    assert not search()["cache_hit"]
    doc_path.write_text(json.dumps({"paragraphs": docs[:1]}))
    assert search()["results"][0]["paragraph_id"] == "a"
    signature["batch_size"] = 4
    with pytest.raises(ValueError, match="frozen development selection"):
        search()
    signature["batch_size"] = 8
    (tmp_path / "test.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint"):
        search()
