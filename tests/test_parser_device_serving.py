"""Cover device routing and upgrades of previously parsed libraries."""

import asyncio
import json
import os
from pathlib import Path
import sys

import pytest

from paperlens.app import Library


def library(tmp_path, tier="standard"):
    return Library(tmp_path / "library", tier, Path(sys.executable), tmp_path,
                   None, tmp_path, tmp_path)


def row(lib, doc_id, state, profile):
    with lib.connect() as db:
        db.execute("INSERT INTO documents(id,name,state,created_at,profile) VALUES(?, 'test.pdf', ?, '', ?)",
                   (doc_id, state, profile))


def cache(lib, doc_id, profile, *, pages=(0, 1), tier="standard"):
    path = lib.document_json(doc_id, profile)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "id": doc_id, "parser": {"tier": tier, "device": "cpu", "pages": list(pages)},
        "source": {"sha256": doc_id, "page_count": 2},
        "pages": [{}, {}], "blocks": [], "paragraphs": [],
    }), encoding="utf-8")
    return path


def test_device_upgrade_preserves_ready_rows_and_retries_only_unfinished_work(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPERLENS_PARSER_DEVICE", "cpu")
    old = library(tmp_path)
    ready, broken, interrupted, failed, other_tier = (x * 64 for x in "abcde")
    for doc_id, state in ((ready, "ready"), (broken, "ready"), (interrupted, "parsing"),
                          (failed, "failed"), (other_tier, "ready")):
        row(old, doc_id, state, old.profile)
    good = cache(old, ready, old.profile)
    partial = cache(old, broken, old.profile, pages=(0,))
    other = cache(old, other_tier, old.profile, tier="basic")
    original = {path: path.read_bytes() for path in (good, partial, other)}

    monkeypatch.setenv("PAPERLENS_PARSER_DEVICE", "gpu")
    upgraded = library(tmp_path)
    assert upgraded.profile != old.profile
    assert upgraded.row(ready)["profile"] == old.profile
    assert upgraded.summary(upgraded.row(ready))["parser"]["device"] == "cpu"
    assert upgraded.row(failed)["state"] == "failed"
    assert {upgraded.queue.get_nowait() for _ in range(upgraded.queue.qsize())} == {broken, interrupted, other_tier}
    for doc_id in (broken, interrupted, other_tier):
        assert upgraded.row(doc_id)["profile"] == upgraded.profile
    upgraded.update(failed, "queued")
    assert upgraded.row(failed)["profile"] == upgraded.profile
    assert original == {path: path.read_bytes() for path in original}


def test_worker_uses_selected_parser_interpreter_and_device(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPERLENS_PARSER_DEVICE", "cpu")
    configured = library(tmp_path, tier="basic")
    doc_id = "a" * 64
    row(configured, doc_id, "queued", configured.profile)
    seen = []

    class Child:
        async def wait(self):
            return 1

    async def launch(*command, **_kwargs):
        seen.append(command)
        return Child()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    async def run_job():
        async with configured.compute_lock:
            job = asyncio.create_task(configured.parse(doc_id))
            await asyncio.sleep(0)
            assert configured.row(doc_id)["state"] == "queued"
            assert not seen
        await job

    asyncio.run(run_job())
    assert seen == [(str(configured.parser_python), "-m", "paperlens.parsing", str(configured.pdf_path(doc_id)),
                     str(configured.output_dir(doc_id)), "--tier", "basic", "--device", "cpu")]
    assert configured.row(doc_id)["state"] == "failed"


def test_platform_default_and_invalid_device(tmp_path, monkeypatch):
    monkeypatch.delenv("PAPERLENS_PARSER_DEVICE", raising=False)
    assert library(tmp_path).parser_device == ("gpu" if os.name == "nt" else "auto")
    monkeypatch.setenv("PAPERLENS_PARSER_DEVICE", "not-a-device")
    with pytest.raises(ValueError, match="PAPERLENS_PARSER_DEVICE"):
        library(tmp_path)
