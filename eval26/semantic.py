"""Blind answer packets, consistency checks and count-level semantic estimands."""

from __future__ import annotations

import argparse
import random
import re
from collections import Counter
from pathlib import Path

from .ledger import LOCAL, OUT, pack, read, sha

SEED = 260712
ATOM = frozenset("SEMCU")
LINK = frozenset("YN")


def visible(row):
    claims = []
    gaps = []
    for item in row.get("insights", []):
        if item.get("origin") == "gap" and item.get("status") == "insufficient":
            gaps.append(item["text"])
        elif item.get("status") == "supported" and item.get("origin") != "gap":
            claims.append(item)
    return claims, gaps


def packet(q, row, titles, *, audit=False):
    if row["id"] != q["id"] or row["topic"] != q["topic"]:
        raise ValueError("Question mismatch")
    docs = q["paper_ids"]
    labels = {pid: f"P{j}" for j, pid in enumerate(docs, 1)}
    index = {e["id"]: e for e in row.get("evidence", [])}
    if len(index) != len(row.get("evidence", [])):
        raise ValueError("Duplicate citation in product archive")
    selected, gaps = visible(row)
    if audit:
        selected = [
            i
            for i in row.get("insights", [])
            if i["status"] != "supported" and i["origin"] != "gap"
        ]
        gaps = []
    evidence = {}

    def ref(eid):
        if eid not in evidence:
            card = index.get(eid)
            if not card:
                data = {"unresolved": True}
            else:
                pid = row["mapping"].get(card["paper_id"])
                data = {
                    "paper": labels.get(pid, "?"),
                    "page": card.get("page", 0),
                    "text": card["text"],
                }
                if card.get("cells") and not card.get("observations"):
                    data["grid"] = card["cells"]
                if card.get("table_number"):
                    data["table"] = card["table_number"]
                if card.get("parent_id") and len(card.get("observations", [])) == 1:
                    cell = card["observations"][0]
                    data["target"] = [cell[k] for k in ("row", "column", "value")]
            evidence[eid] = {"code": f"E{len(evidence) + 1}", **data}
        return evidence[eid]["code"]

    claims = [
        {"text": i["text"], "cites": [ref(eid) for eid in i.get("evidence_ids", [])]}
        for i in selected
    ]
    gold = [
        {
            "paper": labels[r["paper_id"]],
            "page": r["page"],
            "fact": r["atom"],
            "anchor": r["quote"],
        }
        for r in q["refs"]
    ]
    return {
        "topic": q["topic"],
        "papers": {labels[pid]: titles[pid] for pid in docs},
        "rubric": q["rubric"],
        "facts": gold,
        "calculations": q.get("calculations", []),
        "claims": claims,
        "gaps": gaps,
        "sources": list(evidence.values()),
    }


def blinded(questions, arms, titles, *, audit=False, seed=SEED):
    questions = {q["id"]: q for q in questions}
    entries = []
    expected = None
    for name, rows in arms.items():
        ids = [r["id"] for r in rows]
        if len(set(ids)) != len(ids) or (expected is not None and ids != expected):
            raise ValueError("Unpaired answers")
        expected = ids
        for row in rows:
            qid = row["id"]
            data = packet(questions[qid], row, titles, audit=audit)
            if not audit or data["claims"]:
                entries.append((name, qid, data))
    random.Random(seed + int(audit)).shuffle(entries)
    prefix = "X" if audit else "B"
    key = {}
    cases = []
    for j, (name, qid, data) in enumerate(entries, 1):
        cid = f"{prefix}{j:04d}"
        cases.append({"case": cid, **data})
        key[cid] = (name, qid)
    return cases, key


def publish(cases, folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "packets.jsonl"
    text = "".join(pack(q) + "\n" for q in cases)
    if path.exists():
        if path.read_text("utf8") != text:
            raise ValueError("Blind packet changed")
    else:
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(text)
    print(
        "packets",
        len(cases),
        "statements",
        sum(len(q["claims"]) for q in cases),
        "links",
        sum(len(i["cites"]) for q in cases for i in q["claims"]),
        "sha",
        sha(path),
    )


def validate(q, mark):
    n = len(q["claims"])
    if mark.get("case") != q["case"] or set(mark) != {
        "case",
        "atoms",
        "links",
        "hits",
        "computed",
        "complete",
        "why",
    }:
        raise ValueError("Missing or unexpected rating fields")
    if not isinstance(mark["why"], str) or not mark["why"].strip():
        raise ValueError("Provide a short rationale")
    atoms, links = mark["atoms"], mark["links"]
    if not all(isinstance(a, list) and len(a) == n for a in (atoms, links)):
        raise ValueError("One atom string and one link string per claim")
    for j, (s, e, item) in enumerate(zip(atoms, links, q["claims"], strict=True)):
        if not isinstance(s, str) or not s or not set(s) <= ATOM:
            raise ValueError(f"Bad atom labels for claim {j}")
        if not isinstance(e, str) or len(e) != len(item["cites"]) or not set(e) <= LINK:
            raise ValueError(f"Bad citation labels for claim {j}")
        if set(s) & set("SE") and "Y" not in e:
            raise ValueError(
                f"Claim {j} has a supported atomic statement but no contributing source"
            )
    for field, source in (("hits", "facts"), ("computed", "calculations")):
        vals = mark[field]
        if (
            not isinstance(vals, list)
            or any(type(v) is not int for v in vals)
            or vals != sorted(set(vals))
            or not set(vals) <= set(range(len(q[source])))
        ):
            raise ValueError("Unknown or repeated reference")
        if vals and "S" not in "".join(atoms):
            raise ValueError("Fact credit requires a supported relevant answer")
    for index in mark["computed"]:
        if not set(q["calculations"][index]["refs"]) <= set(mark["hits"]):
            raise ValueError("Calculation credit needs the cited operands")
    done = mark["complete"]
    if type(done) is not int or done not in (0, 1):
        raise ValueError("Use 0/1 for completion")
    if done:
        if q["case"].startswith("X"):
            raise ValueError("Rejection audits do not count as answers")
        if q["facts"]:
            if (
                not n
                or len(mark["hits"]) != len(q["facts"])
                or len(mark["computed"]) != len(q["calculations"])
            ):
                raise ValueError(
                    "A complete answer requires every necessary fact and calculation"
                )
            if any(set(s) - set("SE") for s in atoms):
                raise ValueError(
                    "Unsupported extra content rules out a complete answer"
                )
        elif n or not q["gaps"]:
            raise ValueError("Require an explicit scoped refusal without assertions")


def counts(case, mark):
    validate(case, mark)
    units = Counter("".join(mark["atoms"]))
    supported = sum(set(t) <= set("SE") for t in mark["atoms"])
    evidence = Counter("".join(mark["links"]))
    return {
        "case": case["case"],
        "complete": mark["complete"],
        "statements": len(case["claims"]),
        "supported": supported,
        "atoms": units.total(),
        "relevant": units["S"],
        "extraneous": units["E"],
        "wrong_source": units["M"],
        "contradiction": units["C"],
        "ungrounded": units["U"],
        "useful_links": evidence["Y"],
        "links": evidence.total(),
        "hits": len(mark["hits"]),
        "facts": len(case["facts"]),
        "computed": len(mark["computed"]),
        "required": len(case["calculations"]),
        "gaps": len(case["gaps"]),
    }


def check(cases, path, *, partial=False):
    marks = read(path)
    items = {q["case"]: q for q in cases}
    assert len(items) == len(cases)
    seen = {}
    for mark in marks:
        code = mark["case"]
        if code in seen or code not in items:
            raise ValueError("Unexpected or repeated case " + code)
        try:
            seen[code] = counts(items[code], mark)
        except ValueError as exc:
            raise ValueError(f"{code} {exc}") from exc
    if not partial and set(items) != set(seen):
        raise ValueError(f"Missing {len(items) - len(seen)} cases")
    print("validated", len(seen), "/", len(items))
    return seen


def development(tags):
    from .devset import papers, questions

    titles = {pid: p["title"] for pid, p in papers().items()}
    return questions("all"), {a: read(OUT / f"{a}.jsonl.gz") for a in tags}, titles


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study")
    p.add_argument("tags", nargs="*")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--check")
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    if not re.fullmatch("[a-z0-9-]{1,42}", args.study):
        raise ValueError("Unexpected study name")
    folder = LOCAL / "masked" / args.study
    if args.check:
        check(read(folder / "packets.jsonl"), args.check, partial=args.partial)
    else:
        packets, _ = blinded(*development(args.tags), audit=args.audit)
        publish(packets, folder)
