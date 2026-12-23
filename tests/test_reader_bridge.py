"""Checks for provenance and source identity on the single-reader handoff."""

import json
import pytest
from research.reader_bridge import load_blocks, imported
from research import ROOT
from paperlens.parsing import COORDINATE_SPACE


def metadata():
    return {
        "id": "abc",
        "source": {"sha256": "abc", "page_count": 1},
        "pages": [{}],
        "parser": {"name": "MinerU", "pages": [0]},
        "blocks": [
            {
                "type": "text",
                "text": "A controlled geometry fixture for local import testing.",
                "block_id": "b",
                "location": {
                    "page_index": 0,
                    "bbox": [0.1, 0.1, 0.6, 0.3],
                    "coordinate_space": COORDINATE_SPACE,
                },
            }
        ],
    }


def test_preserve_version_and_coordinate_space():
    rows = load_blocks(metadata(), "abc", "book", 4, 1)
    assert len(rows) == 1
    assert (rows[0]["reader_block"], rows[0]["page"], rows[0]["version"]) == ("b", 1, 4)
    assert rows[0]["bbox"] == [0.1, 0.1, 0.6, 0.3]


@pytest.mark.parametrize(
    "field,bad",
    [
        ("page_index", 1),
        ("page_index", -1),
        ("bbox", [0, 1, 1, 0]),
        ("bbox", [0, 0, 1, 2]),
        ("coordinate_space", "pixels"),
    ],
)
def test_skip_invalid_reader_boxes(field, bad):
    doc = metadata()
    doc["blocks"][0]["location"][field] = bad
    with pytest.raises(ValueError):
        load_blocks(doc, "abc", "book", 1, 1)


@pytest.mark.parametrize("key", ["id", "parser", "pages", "source"])
def test_reject_incomplete_or_wrong_parse(key):
    doc = metadata()
    doc[key] = {"id": "other", "parser": {"name": "unknown"}, "pages": [], "source": {"sha256": "other"}}[key]
    with pytest.raises(ValueError):
        load_blocks(doc, "abc", "book", 1, 1)


def test_real_dpr_reader_artifact(tmp_path, monkeypatch):
    from research import documents
    from types import SimpleNamespace

    digest = "2abfc7991519be2b8ce30215905516fdb593218b7bf59e50ece0d8a088a7c4d5"
    paths = list((ROOT / ".local/research/reader/parsed").glob(digest + "-*/document.json"))
    if not paths:
        pytest.skip("Requires existing public DPR MinerU parse from the 2.0 smoke test")
    doc = next(
        (r for f in paths if (r := json.loads(f.read_text(encoding="utf8")))["parser"]["name"] == "MinerU"),
        None,
    )
    if not doc:
        pytest.skip("No local MinerU profile for DPR")
    source = ROOT / ".local/agent-demos/DPR.pdf"
    lib = SimpleNamespace(
        row=lambda d: dict(state="ready", sample=False, profile="local", name="DPR.pdf"),
        usable_parse=lambda d, p: True,
        pdf_path=lambda d: source,
        result=lambda d, p: doc,
    )
    monkeypatch.setattr(documents, "HOME", tmp_path)
    pid = "1" * 32
    book = imported(lib, pid, digest)
    assert book["parser"]["pages"] == 13 and book["parser"]["name"] == "MinerU"
    assert any(e.get("reader_block") and e["page"] == 1 for e in book["blocks"])
    assert any(e.get("cells") for e in book["blocks"])
    assert documents.pdf_path(pid, digest).read_bytes() == source.read_bytes()
    with pytest.raises(ValueError, match="hash"):
        imported(lib, pid, "2" * 64)
