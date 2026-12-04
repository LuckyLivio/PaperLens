"""Exercise structural evidence through recall, scoring, search, PDF locations and export."""

import hashlib
import json
from types import SimpleNamespace

import pytest
from paperlens.pdf_domain.context_ranking import rank_context_hybrid
from paperlens.ranking.cross_encoder import QwenReranker
from test_app import client, fixture_pdf


def row(pid, text, **kwargs):
    return {"paragraph_id": pid, "text": text, "section_id": "s", "section_path": ["Method"], **kwargs}


@pytest.mark.parametrize("strategy", ["before_recall", "before_rerank"])
@pytest.mark.parametrize("method", ["qwen-hybrid", "paperrank-hybrid"])
def test_joint_model_scores_full_text_on_both_paths(strategy, method):
    base = [row("i", "Introduction:"), row("j", "• First"), row("k", "Other.")]
    assembled = [row("ij", "Introduction:\n• First", assembly_anchor_ids=["i", "j"]),
                 row("k", "Other."), row("figure", "A caption.", assembly_anchor_ids=[])]
    calls = []
    def rank(_, paragraphs, name, limit):
        calls.append((name, [p.text for p in paragraphs]))
        return [(p.id, 1.0) for p in paragraphs[:limit]]
    def compare(ranker, q, paragraphs, n):
        return {"results": [{"paragraph_id": pid} for pid, _ in ranker.rank(q, paragraphs, "uniform", n)]}
    def score(_, passages, *, instruction):
        assert instruction == "frozen task"
        calls.append(("joint", passages))
        return list(range(len(passages), 0, -1))
    result = rank_context_hybrid("What steps?", base, assembled, method, ranker=SimpleNamespace(rank=rank),
                                 uniform=SimpleNamespace(compare=compare), scorer=SimpleNamespace(score=score),
                                 config={"budget": 2, "instruction": "frozen task"}, strategy=strategy)
    expected = assembled if strategy == "before_recall" else base
    assert calls == [("bm25", [p["text"] for p in expected]),
                     ("uniform" if method == "paperrank-hybrid" else "qwen", [p["text"] for p in expected]),
                     ("joint", [p["text"] for p in assembled[:2]])]
    assert result["shortlist_count"] == 2
    assert [p["paragraph_id"] for p in result["results"]] == ["ij", "k"]
    if strategy == "before_rerank":
        assert result["results"][1]["retrieval"]["anchor_fusion_rank"] == 3


def test_oversize_joint_request_fails_before_truncation():
    scorer = object.__new__(QwenReranker)
    scorer.load = lambda: None
    scorer.prefix, scorer.suffix, scorer.max_length = [0], [1], 32
    scorer.tokenizer = lambda inputs, **_: {"input_ids": [list(range(len(s))) for s in inputs]}
    scorer.score = lambda *_args, **_kw: pytest.fail("truncated passages must not be scored")
    candidates = [row("a", "Evidence.")]
    ranker = SimpleNamespace(rank=lambda *args: [("a", 1.)])
    with pytest.raises(ValueError, match="Shorten the question"):
        rank_context_hybrid("q" * 100, candidates, candidates, "qwen-hybrid", ranker=ranker,
                            uniform=None, scorer=scorer, config={"budget": 1, "instruction": "frozen"},
                            strategy="before_recall")


def test_assembly_api_cache_sources_and_export(tmp_path, monkeypatch):
    from paperlens.pdf_domain import ranking
    monkeypatch.setattr(ranking, "token_counter", lambda _: lambda s: len(s.split()))
    pdf = fixture_pdf()
    doc_id = hashlib.sha256(pdf).hexdigest()
    paragraphs, blocks = [], []
    for i, text in enumerate(("Our protocol has two stages:", "• Prepare the material.", "• Take measurements.")):
        pid = f"b{i}"
        source = {"block_id": pid, "page_index": 0, "bbox": [.1, .15+i*.05, .7, .19+i*.05],
                  "coordinate_space": "normalized_top_left"}
        paragraphs.append(row(pid, text, sources=[source]))
        blocks.append(row(pid, text, block_id=pid, type="text", source_type="text", location=source))
    with client(tmp_path) as api:
        lib = api.app.state.library
        path = lib.document_json(doc_id)
        path.parent.mkdir()
        path.write_text(json.dumps({"id": doc_id, "blocks": blocks, "paragraphs": paragraphs, "parser": {}}))
        assert api.post("/api/documents", files={"file": ("fixture.pdf", pdf, "application/pdf")}).is_success
        url = f"/api/documents/{doc_id}"
        query = {"query": "What stages?", "method": "bm25", "reconstruction": True}
        old = api.post(url+"/search", json=query).json()
        assert len(old["results"]) == 3
        def search():
            response = api.post(url+"/search", json=query | {"assembly": True})
            assert response.is_success, response.text
            return response.json()
        new = search()
        assert not new["cache_hit"] and new["reconstruction"]["assembly"] == "before_recall"
        assert search()["cache_hit"] and api.post(url+"/search", json=query).json()["cache_hit"]
        hit, = new["results"]
        assert hit["sources"] == [b["location"] for b in blocks]
        assert hit["text"] == "\n".join(p["text"] for p in paragraphs)
        export = query | {"profile": "reconstructed", "results": [{"paragraph_id": hit["paragraph_id"], "score": hit["score"]}]}
        assert api.post(url+"/export/json", json=export).status_code == 422
        export["assembly"] = "before_recall"
        assert api.post(url+"/export/json", json=export).json()["results"][0]["original_parts"] == hit["original_parts"]
        md = api.post(url+"/export/md", json=export).text
        assert all(p["text"] in md for p in paragraphs)
        parts = api.get(url+"/evidence-group", params={"group_id": hit["assembly_group_id"]}).json()["parts"]
        assert [p["sources"] for p in parts] == [hit["sources"]]
        assert api.get(url+"/evidence-group", params={"group_id": "nonexistent"}).status_code == 404
