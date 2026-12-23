"""Shared closed-corpus retrieval benchmark. Labels are only consumed by the scorer."""

import argparse, hashlib, json, time, sys
from pathlib import Path
from datetime import datetime, timezone
from langgraph.graph import StateGraph, START, END
from research import ranking, synthesis, intent
from research.documents import key
from research.engine import initial, State
from general_eval.metrics import score

BASE = Path(__file__).parent
ROOT = BASE.parent
OUT = ROOT / "artifacts/agent21"
METHODS = ("original", "single", "fixed", "full", "no_semantic", "no_target")


def corpus(split):
    papers = [json.loads(t) for t in (BASE / f"{split}_papers.jsonl").read_text("utf8").splitlines()]
    rows = []
    for p in papers:
        for block in p.pop("blocks"):
            rows.append(
                dict(
                    id=key(p["id"], block["page"], block["text"]),
                    paper_id=p["id"],
                    version=1,
                    publisher_excerpt=True,
                    **block,
                )
            )
    return papers, rows


def run(topic, method, papers, pool, previous=None):
    clock = time.perf_counter()
    events = []
    start = initial(
        dict(papers=papers, topic=topic, insights=(previous or {}).get("insights", [])),
        dict(
            generative=True,
            online=False,
            ranker="paperrank",
            adaptive=method in {"full", "no_semantic"},
            model=False,
            background=False,
        ),
        method,
    )

    def search(s):
        b = dict(s["budget"])
        query = topic if not b["retries"] else s["query_gap"]
        ranked = ranking.rank(query, pool, "paperrank")
        b["calls"] += 1
        if b["retries"]:
            chosen = list({r["id"]: r for r in (s["evidence"] + ranked[:12])}.values())
        else:
            chosen = ranked[:12]
        return dict(evidence=chosen, budget=b, detail=query)

    def analyze(s):
        if method == "single":
            mapping = {p["id"]: p["title"] for p in papers}
            selected = [
                [
                    dict(
                        id=e["id"],
                        text=synthesis.extract(topic, e) or e["text"][:400],
                        title=mapping[e["paper_id"]][:85],
                        paper=e["paper_id"],
                    )
                ]
                for e in s["evidence"][:6]
            ]
            plan = dict(
                tasks=[synthesis.unit("joint", "Retrieval-augmented answer", selected, topic, "one pass")],
                measurements=[],
                missing="",
            )
        else:
            plan = synthesis.analyze(s)
        return dict(analysis=dict(synthesis_plan=plan), detail=str(len(plan["tasks"])))

    def verify(s):
        return synthesis.verify(s, skip=method in ("single", "fixed", "no_semantic"))

    def supervise(s):
        b = s["budget"].copy()
        gaps = s["gaps"]
        names = intent.names(topic)
        text = " ".join(e["text"] for e in s["evidence"][:6]).lower()
        absent = [n for n in names if n.lower() not in text]
        query = ""
        if b["retries"] < 1 and b["tokens"] < 6000 and s["settings"]["adaptive"] and (absent or gaps):
            pieces = [
                v.strip()
                for v in __import__("re").split(r"\b(?:and|versus|but|while|whereas)\b|,|;", topic)
                if len(v.strip()) > 7
            ]
            query = (
                " ".join(absent)
                + " "
                + (pieces[-1] if len(pieces) > 1 else intent.searchable(topic) + " measurements limitations")
            )
            if query.strip() != topic:
                b["retries"] += 1
            else:
                query = ""
        return dict(budget=b, query_gap=query, route="retrieval" if query else "done", detail=query)

    def add(name, fn):
        def step(s):
            t = time.perf_counter()
            v = fn(s)
            events.append(
                dict(
                    node=name,
                    ms=round((time.perf_counter() - t) * 1000, 3),
                    detail=v.get("detail", ""),
                    tokens=v.get("budget", s["budget"])["tokens"] - s["budget"]["tokens"],
                )
            )
            return v

        g.add_node(name, step)

    if method == "original":
        data = search(start)
        evidence = data["evidence"]
        top = {}
        for r in evidence:
            top.setdefault(r["paper_id"], r)
        insights = [
            dict(
                id=key("quote", r["id"]),
                text=r["text"],
                status="supported",
                origin="extract",
                evidence_ids=[r["id"]],
            )
            for r in list(top.values())[:3]
        ]
        result = data | dict(insights=insights)
    else:
        g = StateGraph(State)
        add("retrieval", search)
        add("analysis_agent", analyze)
        add("writing", synthesis.compose)
        add("verification", verify)
        add("supervisor", supervise)
        g.add_edge(START, "retrieval")
        g.add_edge("retrieval", "analysis_agent")
        g.add_edge("analysis_agent", "writing")
        g.add_edge("writing", "verification")
        g.add_edge("verification", "supervisor")
        g.add_conditional_edges("supervisor", lambda s: s["route"], {"retrieval": "retrieval", "done": END})
        result = g.compile().invoke(start)
    elapsed = time.perf_counter() - clock
    return dict(
        method=method,
        topic=topic,
        seconds=elapsed,
        budget=result["budget"],
        events=events,
        warnings=result.get("warnings", []),
        insights=result["insights"],
        evidence=result["evidence"],
    )


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fingerprints():
    paths = [
        BASE / p
        for p in (
            "run21.py",
            "metrics.py",
            "protocol21.md",
            "dev.jsonl",
            "test.jsonl",
            "dev_papers.jsonl",
            "test_papers.jsonl",
        )
    ]
    paths += [
        ROOT / "research" / (m + ".py")
        for m in ("synthesis", "writer", "intent", "measures", "semantics", "engine", "provider", "ranking")
    ]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def comparable(r):
    return sorted((i["id"], i["text"], i["status"], tuple(i["evidence_ids"])) for i in r["insights"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["dev", "test", "freeze"])
    ap.add_argument("--label", default="dev")
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    import re

    if args.split == "dev" and (
        not re.fullmatch("[a-zA-Z0-9_-]+", args.label) or args.label.lower() in {"test", "pilot"}
    ):
        ap.error("Use a distinct local development run name")
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT / "freeze.json"
    if args.split == "freeze":
        with lock.open("x", encoding="utf8") as fp:
            json.dump(fingerprints(), fp, indent=2)
        return
    if args.split == "test":
        assert (
            json.loads(lock.read_text()) == fingerprints()
            and not args.limit
            and tuple(args.methods) == METHODS
        )
    import torch, transformers

    folder = ROOT / ".local/agent21"
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / ("test.jsonl" if args.split == "test" else args.label + ".jsonl")
    papers, rows = corpus(args.split)
    tasks = [json.loads(t) for t in (BASE / f"{args.split}.jsonl").read_text("utf8").splitlines()][
        : args.limit
    ]
    meta = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        python=sys.version,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        transformers=transformers.__version__,
        split=args.split,
        papers=len(papers),
        blocks=len(rows),
        methods=args.methods,
    )
    print(meta, flush=True)
    done = set()
    if log.exists():
        for line in log.read_text("utf8").splitlines():
            entry = json.loads(line)
            done.add((entry["id"], entry["arm"]))
    else:
        log.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    with log.open("a", encoding="utf8", newline="\n") as target:
        for n, q in enumerate(tasks):
            methods = list(args.methods)
            i = n % len(methods)
            for m in methods[i:] + methods[:i]:
                if (q["id"], m) in done:
                    continue
                row = run(q["topic"], m, papers, rows)
                row.update(id=q["id"], arm=m, metrics=score(q, row["evidence"], row["insights"]))
                target.write(json.dumps(row, ensure_ascii=False) + "\n")
                target.flush()
                print(
                    q["id"],
                    m,
                    round(row["seconds"], 2),
                    row["budget"]["tokens"],
                    row["metrics"]["complete"],
                    [x["status"][:3] for x in row["insights"]],
                    row["warnings"],
                    flush=True,
                )
            if (
                args.split == "test"
                and n % 6 == 0
                and not all((q["id"], a) in done for a in ("incremental", "initial", "fresh"))
            ):
                # Alternate the highest and lowest ranked documents, never use answer labels.
                ordered = list(
                    dict.fromkeys(r["paper_id"] for r in ranking.rank(q["topic"], rows, "paperrank"))
                )
                removed = ordered[0 if n % 12 == 0 else -1]
                if (q["id"], "initial") in done:
                    a = next(
                        json.loads(t)
                        for t in log.read_text("utf8").splitlines()
                        if json.loads(t)["id"] == q["id"] and json.loads(t)["arm"] == "initial"
                    )
                else:
                    a = run(
                        q["topic"],
                        "full",
                        [p for p in papers if p["id"] != removed],
                        [e for e in rows if e["paper_id"] != removed],
                    )
                    target.write(
                        json.dumps(a | dict(id=q["id"], arm="initial", removed=removed), ensure_ascii=False)
                        + "\n"
                    )
                    target.flush()
                for arm in ["incremental", "fresh"] if n % 12 else ["fresh", "incremental"]:
                    if (q["id"], arm) in done:
                        continue
                    pair = run(q["topic"], "full", papers, rows, a if arm == "incremental" else None)
                    pair.update(
                        id=q["id"],
                        arm=arm,
                        removed=removed,
                        metrics=score(q, pair["evidence"], pair["insights"]),
                    )
                    target.write(json.dumps(pair, ensure_ascii=False) + "\n")
                    target.flush()


if __name__ == "__main__":
    main()
