"""Oracle-only source views over the frozen 2.5 diagnostic corpus.

Input consists of publisher text, source coordinates and *no* answer strings.
Never import this module from product code or from the new held-out study.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from research.documents import key

HERE = Path(__file__).resolve().parent
HIST = HERE.parents[1] / "eval25" / "heldout"
LOCAL = HERE.parents[1] / ".local" / "agent26" / "anchors"
SOURCE = HERE.parents[1] / ".local" / "agent25" / "heldout"


def sealed_rows(name):
    """Validate source bytes against the original manifest without loading labels."""
    raw = (HIST / name).read_bytes().replace(b"\r\n", b"\n")
    manifest = json.loads((HIST / "manifest.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != manifest["sha256"][name]:
        raise ValueError(f"Changed diagnostic file {name}")
    return [json.loads(line) for line in raw.splitlines()]


@lru_cache(maxsize=1)
def _pool():
    # Same IDs and visible fields as eval22.sealed.build_pool. No model import.
    pool = {}
    occurrences = defaultdict(int)
    for p in sealed_rows("papers.jsonl"):
        pid = p["id"]
        for i, block in enumerate(p["blocks"]):
            text, page = block["text"], block["page"]
            origin = key(pid, page, text)
            occurrence = occurrences[origin]
            occurrences[origin] += 1
            pool[pid, i] = {
                "id": key(origin, occurrence) if occurrence else origin,
                "paper_id": pid,
                "version": 1,
                "publisher_excerpt": True,
                "page": page,
                "text": text,
                "kind": block["kind"],
            }
    if len({r["id"] for r in pool.values()}) != len(pool) or len(pool) != 3141:
        raise ValueError("Unexpected source identity or count")
    return pool


@lru_cache(maxsize=1)
def _locations():
    locations = {f"held25-{i:02}": [] for i in range(1, 66)}
    for row in sealed_rows("locators.jsonl"):
        locations[row["id"]].append(row)
    return locations


# Additional publisher blocks needed for qualifications established in other
# paragraphs. These are document offsets, never prompt instructions or labels.
# See README for the evidence audit and reasons for each link.
_SUPPLEMENT = {
    ("joss-06181", 8): [4],
    ("v202-cohen23b", 10): [9],
    ("v202-cohen23b", 98): [97],
    ("v206-huang23c", 62): [61],
    ("v216-dai23a", 39): [38],
    ("v216-dai23a", 40): [38, 41],
}


def support_positions(locator):
    pid = locator["paper_id"]
    block = locator["block"]
    required = set(locator.get("context_blocks", [block]))
    required.update(_SUPPLEMENT.get((pid, block), ()))
    return [(pid, i) for i in sorted(required)]


def cards(qid: str, mode: str = "evidence") -> list[dict]:
    """Return source-ordered, unmodified cards. Empty for the nine no-gold cases.

    A and B select the same documents. A feeds them directly into the writer.
    B merely injects them into the initial candidate pool. C adds same-page
    neighbours. Use rendered() on C for the writing prompt only, then restore
    these source cards for citation checking and scoring.
    """
    if mode not in {"evidence", "retrieval", "context"}:
        raise ValueError(mode)
    pool = _pool()
    positions = {pos for loc in _locations()[qid] for pos in support_positions(loc)}
    if mode == "context":
        for pid, i in tuple(positions):
            for j in (i - 1, i + 1):
                if (pid, j) in pool and pool[pid, j]["page"] == pool[pid, i]["page"]:
                    positions.add((pid, j))
    return [pool[pos].copy() for pos in sorted(positions)]


def rendered(qid: str) -> list[dict]:
    """C prompt only. Preserve source identity while restoring PDF layout.

    Never score this display text as a verbatim block. Instead return to
    cards(qid, "context"), which has the same IDs, order and page numbers.
    """
    from .layout import linearize, read_tables

    view = cards(qid, "context")
    tables = {o["paper_id"] for o in _locations()[qid] if "table" in o}
    pool = _pool()
    layouts = {
        pool[pid, i]["id"]: linearize(table) for pid in tables for i, table in read_tables(pid).items()
    }
    return [row | {"text": layouts.get(row["id"], row["text"])} for row in view]
