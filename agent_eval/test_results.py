"""Verify the archived run without invoking a model or accessing the network."""
from collections import Counter
from datetime import datetime
from hashlib import sha256

from .data import BASE, cases, inputs
from .metrics import incremental, paired, summarize
from .run import LOCK, METHODS, OUTPUT, load, read_log


def test_chronology_and_data_integrity():
    lock = load(LOCK)
    dev, _ = read_log(lock["dev"])
    test, rows = read_log("test")
    assert dev["sha256"] == lock["dev_sha256"]
    assert test["snapshot"] == dev["snapshot"] == lock["snapshot"]
    assert dev["unchanged"] and test["unchanged"]
    stamps = [dev["finished"], lock["frozen"], test["started"], test["finished"]]
    assert list(map(datetime.fromisoformat, stamps)) == sorted(map(datetime.fromisoformat, stamps))
    for name in ("dev.jsonl", "test.jsonl", "metrics.py", "run.py", "protocol.md"):
        raw = (BASE/name).read_bytes().replace(b"\r\n", b"\n")
        assert sha256(raw).hexdigest() == lock["snapshot"]["files"]["agent_eval/"+name]
    assert len(rows) == len(METHODS)*60 + 50*2 + 2


def test_inputs_and_budget():
    _, rows = read_log("test")
    qs = {c["id"]:c for s in ("dev", "test") for c in cases(s)}
    keys = set()
    for row in rows:
        method, cid = row["method"], row["id"]
        assert (method, cid) not in keys
        keys.add((method, cid))
        assert cid.startswith("dev") == (method in ("cold", "warm"))
        topic, docs = inputs(qs[cid])
        if method == "initial":
            docs = docs[:1]
        state = row["result"]
        assert state["topic"] == row["topic"] == topic
        assert state["papers"] == [dict(version=1, access="abstract") | p for p in docs]
        assert not state["settings"]["online"]
        assert state["provider"] == "deterministic"
        assert state["settings"]["ranker"] == ("bm25" if method in ("single", "no_rank") else "paperrank")
        budget = state["budget"]
        assert budget["tokens"] == 0
        assert budget["retries"] <= 1
        assert budget["calls"] <= len(docs)*(1 + budget["retries"])
        counts = Counter(card["paper_id"] for card in state["evidence"])
        assert max(counts.values(), default=0) <= (4 if budget["retries"] or method == "update" else 2)


def test_recalculate_without_inference():
    _, rows = read_log("test")
    stats = load(OUTPUT/"test.json")
    qs = {c["id"]:c for c in cases("test")}
    groups = {m:{r["id"]:r for r in rows if r["method"] == m} for m in METHODS+["update"]}
    assert all(set(groups[m]) == set(qs) for m in METHODS)
    for m in METHODS:
        for key, value in summarize(groups[m].values(), qs).items():
            assert value == stats["methods"][m][key]
    assert paired(qs, groups["full"], groups["fixed"]) == stats["full_vs_fixed"]
    assert incremental(qs, groups["full"], groups["update"]) == stats["incremental"]
