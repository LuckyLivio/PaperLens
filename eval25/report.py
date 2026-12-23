"""Replay frozen scores and report all arms, even empty answers and failed stages."""

import argparse
import json
from pathlib import Path
from statistics import fmean, median

import numpy as np

from eval22.trial import grade
from eval24 import report as metrics
from general_eval.report21 import write_csv

from .corpus import BASE, OUT, benchmark, rows
from .seal import PRIMARY, check, digest
from .trial import ARMS


def ledger(data):
    out = []
    for arm in dict.fromkeys(r["arm"] for r in data):
        group = [r for r in data if r["arm"] == arm]
        stages = [s for r in group for s in r["usage"]["stages"]]
        clock = [r["seconds"] for r in group]
        successful = [s for s in stages if s["finish"] == "stop"]
        org = [s for s in stages if "复读" in s["name"]]
        nonempty = [r for r in group if any(i["status"] == "supported" for i in r["insights"])]
        out.append(
            dict(
                arm=arm,
                questions=len(group),
                calls=len(stages),
                seconds=round(sum(clock), 3),
                mean=round(fmean(clock), 3),
                median=round(median(clock), 3),
                p95=round(float(np.percentile(clock, 95)), 3),
                shared_seconds=round(sum(e["ms"] for r in group for e in r["events"]) / 1000, 3),
                model_seconds=round(sum(s["seconds"] for s in stages), 3),
                load=round(sum(s.get("load_seconds", 0) for s in stages), 3),
                gpu_sample_MiB=max(r["device_MiB"] for r in group),
                tokens=sum(r["budget"]["tokens"] for r in group),
                input=sum(s["input"] for s in stages),
                output=sum(s["output"] for s in stages),
                reasoning=sum(s.get("reasoning_tokens", 0) for s in stages),
                final_channel=sum(s["final_tokens"] for s in successful),
                editor_labels=sum(s["final_tokens"] for s in org),
                generated_stages=len(successful),
                truncated=sum(s["finish"] == "length" for s in stages),
                length_questions=sum(r["usage"]["finish"] == "length" for r in group),
                empty_output=sum(not r["raw"].strip() for r in group),
                with_assertions=len(nonempty),
                no_assertions=len(group) - len(nonempty),
                claims=sum(i["status"] == "supported" for r in group for i in r["insights"]),
                verified_model=sum(
                    i["status"] == "supported" and i["origin"] == "model"
                    for r in group
                    for i in r["insights"]
                ),
                answer_tokens=sum(r["usage"].get("answer_tokens", 0) for r in group)
                if all("answer_tokens" in r["usage"] for r in group)
                else None,
                explicit_gap=sum(any(i["origin"] == "gap" for i in r["insights"]) for r in group),
                refused=sum(
                    bool(r["insights"]) and all(i["origin"] == "gap" for i in r["insights"]) for r in group
                ),
                model_drafts=sum(i["origin"] == "model" for r in group for i in r["insights"]),
                localized_rechecks=sum(bool(i.get("recheck")) for r in group for i in r["insights"]),
                duplicate_verification_of_primary=arm == "old-check",
                template_drift=sum(s["input"] != s["template_tokens"] for s in stages),
                source_drafts=sum(len(r["source_drafts"]) for r in group),
                notices=sum(len(r["warnings"]) for r in group),
            )
        )
    return out


def verify(data, qs, score, split):
    seal = check() if split == "heldout" else "dev"
    expected = {q["id"]: q for q in qs}
    archive = rows(OUT / f"{split}-retrieve.jsonl.gz")
    seed = {x["id"]: x for x in archive}
    if split == "heldout":
        raw = rows(OUT / "heldout-writer.jsonl.gz")
        order = [
            (q["id"], a) for j, q in enumerate(qs) for a in ARMS[j % len(ARMS) :] + ARMS[: j % len(ARMS)]
        ]
        assert [(r["id"], r["arm"]) for r in raw] == order
        index = {(r["id"], r["arm"]): r for r in raw}
        assert len(data) == len(expected) * (len(ARMS) + 1) and len(seed) == len(expected)
    for r in data:
        q = expected[r["id"]]
        base = seed[r["id"]]
        assert r["seal"] == base["seal"] == seal and r["topic"] == q["topic"] == base["topic"]
        assert r["events"] == base["events"] and r["slot_plan"] == base["slot_plan"]
        if split == "heldout":
            source = index[(r["id"], PRIMARY if r["arm"] == "old-check" else r["arm"])]
            assert all(
                source[k] == r[k]
                for k in ("usage", "evidence", "raw", "budget", "raw_stages", "source_drafts")
            )
            assert abs(source["seconds"] + r["verification_seconds"] - r["seconds"]) < 1e-6
        u = r["usage"]
        stages = u["stages"]
        assert sum(s["output"] for s in stages) == u["output"] <= 5120
        assert len(stages) == len(r["raw_stages"]) == u["calls"] <= 5
        assert all(s["input"] + s["output"] <= 16384 for s in stages)
        assert sum(s["input"] + s["output"] for s in stages) == r["budget"]["tokens"] <= 32768
        assert all(s["finish"] == "stop" or not text for s, text in zip(stages, r["raw_stages"], strict=True))
        new = grade(q, r, score)
        assert all(new[k] == r[k] for k in ("metrics", "model_score"))
        lookup = {e["id"]: e for e in r["evidence"]}
        for c in r["insights"]:
            if c["origin"] == "gap":
                continue
            e = lookup[c["evidence_ids"][0]]
            assert [e["paper_id"]] == c["dependencies"] and c["passages"][0] in e["text"]


def plot(summary, out):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(13, 5), layout="constrained", facecolor="#f6f8fc")
    fig.suptitle(
        "PaperLens 2.5   /   " + summary["split"] + "   /   Automatic criteria", color="#172e50", fontsize=16
    )
    groups = summary["groups"]
    arms = list(summary["arms"])
    for i, (ax, (field, label)) in enumerate(
        zip(
            fig.subplots(1, 4),
            [
                ("all", "Complete"),
                ("survey", "Surveys"),
                ("comparison", "Comparisons"),
                ("numeric", "Numeric tasks"),
            ],
            strict=True,
        )
    ):
        values = [
            next(
                (g["passed"], g["n"])
                for g in groups
                if g["arm"] == arm
                and g["group"] == field
                and g["split_by"] == ("all" if field == "all" else "kind")
            )
            for arm in arms
        ]
        bars = ax.barh(
            arms,
            [p / n for p, n in values],
            color=["#194fab" if a == PRIMARY else "#d18a40" if a == "v24" else "#899fb7" for a in arms],
            height=0.55,
        )
        ax.bar_label(bars, labels=[f"{p}/{n}" for p, n in values], padding=4)
        ax.set(title=label, xlim=(0, 1.32), xticks=[0, 0.5, 1])
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="x", alpha=0.28)
        ax.tick_params(labelleft=i == 0, length=0)
        ax.spines[:].set_visible(False)
    fig.savefig(out / "overview.png", dpi=150)


def published(data, qs, score):
    from collections import Counter, defaultdict

    records = []
    questions = {q["id"]: q for q in qs}
    totals = defaultdict(Counter)
    for r in data:
        q = questions[r["id"]]
        public = [i for i in r["insights"] if i["status"] == "supported"]
        for origin in ("any", "model", "extract"):
            subset = public if origin == "any" else [i for i in public if i["origin"] == origin]
            outcome = score(q, r["evidence"], subset)
            for key in ("all", q["kind"]):
                totals[(r["arm"], origin, key)].update(outcome["counts"])
                totals[(r["arm"], origin, key)].update(n=1, empty=int(not subset))
    for (arm, origin, kind), counts in totals.items():
        records.append(dict(arm=arm, origin=origin, kind=kind, **counts))
    return records


def report(split, tag, folder):
    path = OUT / f"{tag}.jsonl.gz"
    data = rows(path)
    with benchmark(split) as (qs, score):
        verify(data, qs, score, split)
        blocks = {p["id"]: p["blocks"] for p in rows(BASE / split / "papers.jsonl")}
        for q in qs:
            for ref in q["refs"]:
                ref["part"] = next(
                    (
                        b.get("part", "unknown") if b["page"] else "abstract"
                        for b in blocks[ref["paper_id"]]
                        if b["page"] == ref["page"] and ref["quote"] in b["text"]
                    ),
                    "unknown",
                )
        summary, samples, targets, groups = metrics.calculate(data, qs, score, PRIMARY, split)
        visible = published(data, qs, score)
    costs = ledger(data)
    summary.update(
        ledger=costs,
        sha256=digest(path),
        source=path.name,
        questions_sha256=digest(BASE / split / "questions.jsonl"),
    )
    folder.mkdir(parents=True, exist_ok=True)
    stages = [
        dict(
            arm=r["arm"],
            id=r["id"],
            step=j + 1,
            **{
                k: s.get(k)
                for k in (
                    "name",
                    "finish",
                    "effort",
                    "seconds",
                    "input",
                    "output",
                    "reasoning_tokens",
                    "final_tokens",
                    "template_tokens",
                    "output_limit",
                    "decode_tps",
                    "load_seconds",
                )
            },
        )
        for r in data
        for j, s in enumerate(r["usage"]["stages"])
    ]
    for k, records in dict(
        samples=samples,
        targets=targets,
        by_group=groups,
        ledger=costs,
        stages=stages,
        changes=list(metrics.changes(samples, PRIMARY)),
        failures=[s for s in samples if s["failure"]],
        paired=summary["paired"],
        accepted=[dict(arm=k, **v["accepted"]) for k, v in summary["arms"].items()],
    ).items():
        write_csv(folder / f"{k}.csv", records, ["id", "arm"])
    (folder / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf8"
    )
    text = (
        metrics.render(summary)
        .replace("PaperLens 2.4", "PaperLens 2.5")
        .replace("产品方案与 matrix", "产品方案与 v24")
    )
    text += "\n\n## 2.5 分阶段核账\n\n[调用明细](stages.csv) · [逐组预算](ledger.csv)。每题累计最多 5,120 输出、32,768 总 token。最终通道含候选、合并代码和复读投票。已组装的正文按单独的 answer_tokens 计。old-check 重用主方案的同一次模型推理。冷启动由一个常驻进程的首个请求承担。只同上限，实际消耗不同。"
    (folder / "report.md").write_text(text.rstrip() + "\n", "utf8")
    write_csv(folder / "published.csv", visible, ["arm", "origin", "kind"])
    plot(summary, folder)
    print("Verified and rescored", len(data), path.name)
    for r in costs:
        print(
            r["arm"], sum(x["complete"] for x in samples if x["arm"] == r["arm"]), r["tokens"], r["truncated"]
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["heldout", "dev"])
    p.add_argument("--tag")
    p.add_argument("--development-primary")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.development_primary:
        if a.split != "dev":
            p.error("Primary frozen")
        PRIMARY = a.development_primary
    label = a.tag or a.split
    if not label.isalnum():
        p.error("Invalid tag")
    report(a.split, label, a.out or OUT / ("report" if label == "heldout" else label + "-report"))
