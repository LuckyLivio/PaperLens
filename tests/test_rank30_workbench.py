from pathlib import Path

from research import slots


def test_workbench_reranker_uses_explicit_model_directory(monkeypatch, tmp_path):
    monkeypatch.setenv('PAPERLENS_RERANKER_DIR', str(tmp_path))
    slots.reranker.cache_clear()
    try:
        assert slots.reranker().model_dir == tmp_path
    finally:
        slots.reranker.cache_clear()


def test_workbench_reranker_keeps_original_default(monkeypatch):
    from paperlens.ranking.cross_encoder import REVISION
    monkeypatch.delenv('PAPERLENS_RERANKER_DIR', raising=False)
    slots.reranker.cache_clear()
    try:
        expected = slots.ranking.CACHE / 'models' / ('Qwen3-Reranker-0.6B-' + REVISION)
        assert slots.reranker().model_dir == Path(expected)
    finally:
        slots.reranker.cache_clear()
