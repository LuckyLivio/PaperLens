from types import SimpleNamespace

import pytest

from eval26 import native
from paperlens.ranking import cross_encoder
from research.accuracy import policy


class DescriptorCaptured(RuntimeError):
    pass


def test_direct_evaluate_seals_actual_profile(monkeypatch, tmp_path):
    configs = []
    monkeypatch.setattr(native, "LOCAL", tmp_path)
    monkeypatch.setattr(native, "configure", lambda *_: tmp_path)
    monkeypatch.setattr(native, "sha", lambda p: p.name)
    monkeypatch.setattr(
        native, "original_reranker", lambda _p: {"reranker": "official"}
    )
    monkeypatch.setenv("PAPERLENS_RERANKER_DIR", "unverified")

    def capture(_tag, _ids, cfg, **_kwargs):
        configs.append(cfg)
        raise DescriptorCaptured

    monkeypatch.setattr(native, "experiment", capture)
    with pytest.raises(DescriptorCaptured):
        native.evaluate(
            "26-AB30-BASE", "2.6", [], {}, namespace="dev-ab30-base", role="development"
        )
    with pytest.raises(DescriptorCaptured):
        native.evaluate(
            "26-NUMERIC31A",
            "2.6",
            [],
            {},
            namespace="dev-26-numeric31a",
            role="development",
            options={"accuracy_profile": "accuracy-31a"},
        )
    assert [c["profile"]["revision"] for c in configs] == [
        "accuracy-30a",
        "accuracy-31a",
    ]
    assert [c["options"]["accuracy_profile"] for c in configs] == [
        "accuracy-30a",
        "accuracy-31a",
    ]
    assert all("research/accuracy/programs.py" in c["code"] for c in configs)
    assert configs[1]["seal"] == {"reranker": "official"}
    with pytest.raises(ValueError, match="isolated dev namespace"):
        native.evaluate(
            "26-AB30-BASE",
            "2.6",
            [],
            {},
            namespace="dev-ab30-base",
            role="development",
            options={"accuracy_profile": "accuracy-31a"},
        )


@pytest.mark.parametrize("payload_mismatch", [False, True])
def test_saved_project_rejects_mismatched_profile(monkeypatch, payload_mismatch):
    files = {x: (x, x) for x in ("a", "b", "c")}
    monkeypatch.setattr(native, "sha", lambda p: p)
    receipt = SimpleNamespace(
        exists=lambda: True,
        read_bytes=lambda: b'{"id":"q","version":"2.6","project":"old"}',
    )
    settings = {"composer": "2.6", "reading": "accuracy-30a"}
    if payload_mismatch:
        settings.update(reading="accuracy-31a", profile26=policy.Policy().payload())
    project = {
        "topic": "q",
        "papers": [{"id": x, "digest": x} for x in files],
        "run_id": "oldrun",
        "settings": settings,
        "history": [{}],
    }
    store = SimpleNamespace(get=lambda _: project)
    req = {"id": "q", "topic": "q", "paper_ids": list(files)}
    with pytest.raises(ValueError, match="profile does not match"):
        native.project_for(
            None,
            store,
            req,
            files,
            receipt,
            "2.6",
            {"accuracy_profile": "accuracy-31a"},
        )
    if not payload_mismatch:
        assert native.project_for(
            None,
            store,
            req,
            files,
            receipt,
            "2.6",
            {"accuracy_profile": "accuracy-30a"},
        ) == ("old", True)


def test_forged_official_name_untrusted_weights(monkeypatch, tmp_path):
    import json

    manifest = json.loads(cross_encoder.SOURCE.read_bytes())
    hashes = {n: manifest["files"][n]["sha256"] for n in cross_encoder.INFERENCE_FILES}
    fingerprint = {
        "model": cross_encoder.MODEL_ID,
        "revision": cross_encoder.REVISION,
        "files_sha256": hashes.copy(),
    }
    monkeypatch.setattr(
        cross_encoder,
        "QwenReranker",
        lambda *_: SimpleNamespace(fingerprint=lambda: fingerprint),
    )
    assert native.original_reranker(tmp_path)["reranker"] == fingerprint
    fingerprint["files_sha256"]["model.safetensors"] = "bad"
    with pytest.raises(ValueError, match="pinned official"):
        native.original_reranker(tmp_path)
    (tmp_path / "paperrank_finetune.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="fine-tune manifest"):
        native.original_reranker(tmp_path)


def test_v2_evaluation_cannot_reuse_31a_run_tag():
    with pytest.raises(ValueError, match="new development run tag"):
        native.evaluate(
            "26-NUMERIC31A",
            "2.6",
            [],
            {},
            namespace="dev-26-numeric31a",
            role="development",
            options={"accuracy_profile": "accuracy-31b"},
        )


@pytest.mark.parametrize(
    "tag,version", [("26-NUMERIC31B", "2.6"), ("26-NUMERIC31C", "2.5")]
)
def test_v3_requires_distinct_development_tag_and_composer(tag, version):
    with pytest.raises(ValueError, match="ending in 31C|require the 2.6 workbench"):
        native.evaluate(
            tag,
            version,
            [],
            {},
            namespace="dev-" + tag.lower(),
            role="development",
            options={"accuracy_profile": "accuracy-31c"},
        )


def test_v3_profile_cannot_resume_v2_project():
    settings = {
        "composer": "2.6",
        "reading": "accuracy-31b",
        "profile26": policy.Policy(revision="accuracy-31b").payload(),
    }
    with pytest.raises(ValueError, match="profile does not match"):
        native.verify_run_profile(
            {"settings": settings}, "2.6", {"accuracy_profile": "accuracy-31c"}
        )


def test_v3_dev_descriptor_seals_report_and_original_ranker(monkeypatch, tmp_path):
    monkeypatch.setattr(native, "LOCAL", tmp_path)
    monkeypatch.setattr(native, "configure", lambda *_: tmp_path)
    monkeypatch.setattr(native, "sha", lambda p: p.name)
    monkeypatch.setattr(native, "original_reranker", lambda _: {"reranker": "official"})

    def capture(_tag, _ids, cfg, **_kwargs):
        assert cfg["profile"]["revision"] == "accuracy-31c"
        assert cfg["seal"] == {"reranker": "official"}
        assert "research/accuracy/report.py" in cfg["code"]
        raise DescriptorCaptured

    monkeypatch.setattr(native, "experiment", capture)
    monkeypatch.setenv("PAPERLENS_RERANKER_DIR", "unverified")
    with pytest.raises(DescriptorCaptured):
        native.evaluate(
            "26-NUMERIC31C",
            "2.6",
            [],
            {},
            namespace="dev-26-numeric31c",
            role="development",
            options={"accuracy_profile": "accuracy-31c"},
        )


def test_v4_requires_new_run_tag_and_rejects_v3_recovery():
    with pytest.raises(ValueError, match="ending in 31D"):
        native.evaluate(
            "26-NUMERIC31C",
            "2.6",
            [],
            {},
            namespace="dev-26-numeric31c",
            role="development",
            options={"accuracy_profile": "accuracy-31d"},
        )
    settings = {
        "composer": "2.6",
        "reading": "accuracy-31c",
        "profile26": policy.Policy(revision="accuracy-31c").payload(),
    }
    with pytest.raises(ValueError, match="profile does not match"):
        native.verify_run_profile(
            {"settings": settings}, "2.6", {"accuracy_profile": "accuracy-31d"}
        )
