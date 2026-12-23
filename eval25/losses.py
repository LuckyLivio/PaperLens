"""Post-study accounting. Existing hits and published rows only, no new grading."""

import csv
import json
from collections import Counter

from matplotlib.figure import Figure

from .corpus import BASE, OUT, rows
from .seal import PRIMARY, check
from .trial import ARMS


def flow(data, qs):
    tables = {(x["id"], x["ref"]) for x in rows(BASE / "heldout/locators.jsonl") if "table" in x}
    assert len(tables) == 28
    published = {
        (x["arm"], x["id"], int(x["ref"])): int(x["accepted"])
        for x in csv.DictReader((OUT / "report/targets.csv").read_text("utf-8-sig").splitlines())
    }
    unique = [r for r in data if r["arm"] != "old-check"]
    arms = ARMS + ["old-check"]
    ledger = {}
    for a in arms:
        records = [r for r in data if r["arm"] == a]
        counts = Counter()
        for r in records:
            q = qs[r["id"]]
            positive = [x for x in r["insights"] if x["status"] == "supported"]
            counts.update(
                answerable=int(bool(q["refs"])),
                empty_answerable=int(bool(q["refs"]) and not positive),
                raw_gap_format=int(bool(r["raw_stages"]) and not r["raw"] and "[GAP:" in r["raw_stages"][0]),
                votes_false=sum(v is False for v in r["usage"]["decisions"].values()),
                all_votes_false=int(
                    bool(r["usage"]["decisions"]) and not any(r["usage"]["decisions"].values())
                ),
            )
            before = set(r["before"]["hits"]["cited"])
            for i in range(len(q["refs"])):
                for scope in ["all", q["kind"]] + (["table"] if (r["id"], i) in tables else []):
                    counts[scope + ".n"] += 1
                    counts[scope + ".retrieved"] += str(i) in r["metrics"]["hits"]["ranks"]
                    counts[scope + ".draft"] += i in before
                    counts[scope + ".final"] += i in r["metrics"]["hits"]["cited"]
                    counts[scope + ".visible"] += published[a, r["id"], i]
        ledger[a] = dict(counts)
    return dict(
        arms=ledger,
        unique=len(unique),
        calls=sum(r["usage"]["calls"] for r in unique),
        tokens=sum(r["budget"]["tokens"] for r in unique),
        max_mib=max(r["device_MiB"] for r in unique),
    )


def draw(report, path):
    fig = Figure(figsize=(12, 5.4), facecolor="#f7f9fd", layout="constrained")
    left, right = fig.subplots(1, 2, width_ratios=[1.1, 1])
    fig.suptitle(
        "Where the reference facts went    /    182 targets across 56 questions", fontsize=15, color="#15385e"
    )
    for a, c, offset, style in [("v24", "#bb6b26", -7, "--"), (PRIMARY, "#195aa3", 7, "-")]:
        s = report["arms"][a]
        counts = [s["all." + k] for k in ["n", "retrieved", "draft", "visible"]]
        left.plot(range(4), counts, style, marker="o", linewidth=2, color=c, label=a)
        for i, n in enumerate(counts):
            if i < 2 and a != "v24":
                continue
            left.text(
                i,
                n + (6 if i < 2 else offset),
                str(n),
                ha="center",
                va="center",
                color="#213958" if i < 2 else c,
            )
    left.set(
        xticks=range(4), xticklabels=["Required", "In context", "Draft link", "Published"], ylim=(0, 205)
    )
    left.set_title("Same ordered contexts", loc="left")
    left.legend(frameon=False, loc="lower left")
    right.set_title("Published target coverage", loc="left")
    for i, a in enumerate(report["arms"]):
        s = report["arms"][a]
        right.barh(
            i,
            s["all.visible"],
            height=0.5,
            color="#195aa3" if a == PRIMARY else "#bb6b26" if a == "v24" else "#8498ae",
        )
        right.text(s["all.visible"] + 1, i, str(s["all.visible"]), va="center")
    right.set(yticks=range(len(report["arms"])), yticklabels=list(report["arms"]), xlim=(0, 80))
    right.invert_yaxis()
    for ax in [left, right]:
        ax.grid(axis="y" if ax == left else "x", alpha=0.15)
        ax.tick_params(length=0, pad=8)
        ax.spines[:].set_visible(False)
    fig.savefig(path, dpi=140)


if __name__ == "__main__":
    check()
    s = flow(rows(OUT / "heldout.jsonl.gz"), {q["id"]: q for q in rows(BASE / "heldout/questions.jsonl")})
    (OUT / "losses.json").write_text(json.dumps(s, indent=2) + "\n", "utf8", newline="\n")
    draw(s, OUT / "losses.png")
    print({k: v for k, v in s.items() if k != "arms"})
    for a, v in s["arms"].items():
        print(
            a,
            *[
                [v[scope + "." + m] for m in ("n", "retrieved", "draft", "visible")]
                for scope in ["all", "table", "numeric"]
            ],
            v["all_votes_false"],
        )
