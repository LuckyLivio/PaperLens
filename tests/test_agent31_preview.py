from pathlib import Path

import pytest

from scripts import preview_agent30


@pytest.mark.parametrize("namespace", ["../private", "production", "dev-../../x", "dev-", "dev-abc/def"])
def test_preview_rejects_non_development_namespace(monkeypatch, namespace):
    monkeypatch.setenv("PAPERLENS_PREVIEW_NAMESPACE", namespace)
    monkeypatch.setattr(preview_agent30, "configure", lambda *_: pytest.fail("Must not configure invalid namespace"))
    with pytest.raises(ValueError, match="isolated development"):
        preview_agent30.app()


def test_preview_preserves_default_and_allows_explicit_dev(monkeypatch):
    import paperlens.app
    seen = []
    monkeypatch.setattr(preview_agent30, "configure", lambda ns, v: seen.append((ns, v)) or Path("fixture"))
    monkeypatch.setattr(paperlens.app, "create_app", lambda options, **kwargs: options)
    monkeypatch.delenv("PAPERLENS_PREVIEW_NAMESPACE", raising=False)
    preview_agent30.app()
    monkeypatch.setenv("PAPERLENS_PREVIEW_NAMESPACE", "dev-26-numeric31e")
    preview_agent30.app()
    assert seen == [("dev-26-native30a", "2.6"), ("dev-26-numeric31e", "2.6")]
