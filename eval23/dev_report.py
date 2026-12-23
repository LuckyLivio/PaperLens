"""Reproduce only the v2.3 development diagnostics. No inference or network access."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import fmean, median

from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1] / "artifacts/agent23"
OUT = ROOT / "development"
POLICIES = ("select1", "select2", "scan1", "scan2", "scan3")
LOGS = ("dev22", "oracle", "calibrate", "small2", "large2", *POLICIES, "end1", "lead")


def require(condition, diagnostic):
    if not condition:
        raise ValueError(diagnostic)


def load():
    logs, sha = {}, {}
    for key in LOGS:
        path = ROOT / (key + (".json" if key == "calibrate" else ".jsonl"))
        data = path.read_bytes().replace(b"\r\n", b"\n")
        sha[path.name] = hashlib.sha256(data).hexdigest()
        logs[key] = (
            json.loads(data)
            if key == "calibrate"
            else list(map(json.loads, data.splitlines()))
        )
    ids = [f"dev23-{i:02d}" for i in range(1, 17)]
    for key in ("dev22", "oracle", *POLICIES, "end1", "lead"):
        require(
            [r["id"] for r in logs[key]] == ids,
            f"Incorrect development set or order: {key}",
        )
    return logs, sha


def budget(rows):
    first, *rest = rows
    tokens = sum(r["budget"]["tokens"] for r in rows)
    require(
        all(
            not r["budget"]["tokens"] or "completion_tokens" in r["budget"]
            for r in rows
        ),
        "Missing output token count",
    )
    output = sum(r["budget"].get("completion_tokens", 0) for r in rows)
    return {
        "calls": sum(r["budget"]["calls"] for r in rows),
        "tokens": tokens,
        "input": tokens - output,
        "output": output,
        "seconds": sum(r["seconds"] for r in rows),
        "first_seconds": first["seconds"],
        "later_median_seconds": median(r["seconds"] for r in rest),
        "later_mean_seconds": fmean(r["seconds"] for r in rest),
        "warnings": sum(len(r["warnings"]) for r in rows),
    }


def scores(rows):
    m = [r["metrics"] for r in rows]

    def raw(view, key):
        return sum(r[view]["counts"][key] for r in rows)

    return {
        "questions": len(m),
        "answerable": sum(bool(x["counts"]["refs"]) for x in m),
        "targets": raw("metrics", "refs"),
        "retrieved": raw("metrics", "retrieved"),
        "final": raw("metrics", "grounded"),
        "model": raw("model_score", "grounded"),
        "complete": sum(x["complete"] for x in m),
        "complete_positive": sum(x["complete"] for x in m if x["counts"]["refs"]),
        "passed_ids": [r["id"] for r in rows if r["metrics"]["complete"]],
        "refused": sum(x["correct_refusal"] or 0 for x in m),
        "conflict_questions": sum(x["conflict_detected"] is not None for x in m),
        "conflict_hits": sum(x["conflict_detected"] or 0 for x in m),
        "relevant_links": raw("metrics", "relevant"),
        "links": raw("metrics", "links"),
        "claims": raw("metrics", "asserted"),
        "model_claims": raw("model_score", "asserted"),
        "supported": raw("metrics", "supported"),
        "cited": raw("metrics", "cited"),
        "retries": sum(r["budget"].get("retries", 0) for r in rows),
        **budget(rows),
    }


def selection(logs):
    summary = []
    for name in POLICIES:
        rows = logs[name]
        # scan1 and scan2 re-scored old pointers against *new* cards. No
        # trial-local v22 field is used to estimate the unchanged baseline.
        for arm in ("all", "lexical", "one", "plain", "matrix"):
            m = [row["arms"][arm]["metrics"] for row in rows]
            pos = [x for x in m if x["counts"]["refs"]]
            require(
                len(pos) == 12 and sum(x["counts"]["refs"] for x in pos) == 28, name
            )
            summary.append(
                {
                    "trial": name,
                    "policy": arm,
                    "answerable": len(pos),
                    "trials_with_warnings": sum(bool(r.get("warnings")) for r in rows),
                    "retrieved": sum(x["counts"]["retrieved"] for x in pos),
                    "selected": sum(x["counts"]["grounded"] for x in pos),
                    "complete_positive": sum(x["complete"] for x in pos),
                    "relevant": sum(x["counts"]["relevant"] for x in m),
                    "links": sum(x["counts"]["links"] for x in m),
                }
            )
    return summary


def flow(logs):
    samples = []
    for old, oracle, scan, new in zip(
        *(logs[k] for k in ("dev22", "oracle", "scan3", "end1")), strict=True
    ):
        arm = scan["arms"]["matrix"]
        q = old["id"]
        require(
            arm["ids"] == [a["id"] for a in new["phase"]["ledger"]],
            q + " selection changed",
        )
        require(
            [a["id"] for a in scan["evidence"]] == [a["id"] for a in new["evidence"]],
            q + " cards changed",
        )
        require(
            oracle["total"]
            == old["metrics"]["counts"]["refs"]
            == new["metrics"]["counts"]["refs"],
            q,
        )
        for row, selected, tag in (
            (old, oracle["selected"], "dev22"),
            (new, arm["metrics"]["hits"]["cited"], "end1"),
        ):
            retrieved = set(map(int, row["metrics"]["hits"]["ranks"]))
            chosen = set(selected)
            final = set(row["metrics"]["hits"]["cited"])
            generated = set(row["model_score"]["hits"]["cited"])
            universe = set(range(oracle["total"]))
            require(
                generated <= final <= chosen <= retrieved <= universe,
                q + " non-nested development outcome",
            )
            if tag == "dev22":
                for field, hit in (
                    ("retrieved", retrieved),
                    ("final", final),
                    ("generated", generated),
                ):
                    require(set(oracle[field]) == hit, q + " mismatched baseline")
            parts = {
                "not_retrieved": universe - retrieved,
                "lost_at_selection": retrieved - chosen,
                "lost_after_selection": chosen - final,
                "other_final": final - generated,
                "generated": generated,
            }
            samples.append(
                {
                    "id": q,
                    "run": tag,
                    "targets": len(universe),
                    "retrieved": len(retrieved),
                    "selected": len(chosen),
                    "final": len(final),
                    "complete": row["metrics"]["complete"],
                    **{k: len(v) for k, v in parts.items()},
                    **{
                        k + "_ids": " ".join(map(str, sorted(v)))
                        for k, v in parts.items()
                    },
                }
            )
    summary = {}
    for tag in ("dev22", "end1"):
        same = [r for r in samples if r["run"] == tag]
        summary[tag] = scores(logs[tag]) | {
            k: sum(r[k] for r in same)
            for k in (
                "not_retrieved",
                "selected",
                "lost_at_selection",
                "lost_after_selection",
                "other_final",
            )
        }
        for stage in ("targets", "retrieved", "final", "complete", "generated"):
            field = "model" if stage == "generated" else stage
            require(
                summary[tag][field] == sum(r[stage] for r in same),
                tag + " inconsistent " + stage,
            )
    return samples, summary


def diagnostic(logs):
    positives = [r for r in logs["oracle"] if r["total"]]
    result = {
        "questions": len(positives),
        "refs": sum(r["total"] for r in positives),
        "selected_given_blocks": sum(len(r["oracle_blocks"]) for r in positives),
    }
    for step in ("sentence", "atom"):
        result[step] = {
            k: sum(len(r[step][k]) for r in positives)
            for k in ("before", "after", "generated")
        }
        result[step]["origins"] = dict(
            Counter(i["origin"] for r in positives for i in r[step]["checked"])
        )
    return result


def size_test(logs):
    by_id = {r["id"]: r for r in logs["select2"]}
    nonempty = [r["id"] for r in by_id.values() if r["arms"]["matrix"]["ids"]]
    require(
        len(nonempty) == 12 and len(logs["small2"]) == 24 and len(logs["large2"]) == 12,
        "Size test scope",
    )
    original = {}
    results = []
    for key, style in (
        ("small2", "brief"),
        ("small2", "faithful"),
        ("large2", "faithful"),
    ):
        rows = [r for r in logs[key] if r["style"] == style]
        require(
            [r["id"] for r in rows] == nonempty
            and len({r["model"] for r in rows}) == 1,
            key,
        )
        for r in rows:
            ids = by_id[r["id"]]["arms"]["matrix"]["ids"]
            require(
                [a["id"] for a in r["ledger"]] == ids, r["id"] + " selector mismatch"
            )
            sentences = [
                (a["paper_id"], a["evidence_id"], a["premise"]) for a in r["ledger"]
            ]
            require(
                sentences == original.setdefault(r["id"], sentences),
                r["id"] + " different sources",
            )
        results.append(
            {
                "file": key,
                "style": style,
                "model_name": rows[0]["model"],
                "first_in_process": rows[0] is logs[key][0],
                "peak_allocated_MiB": max(r["allocated_MiB"] for r in rows),
                "sentences": sum(len(r["ledger"]) for r in rows),
                **scores(rows),
            }
        )
    return results


def calibration(rows):
    result = {}
    for case in ("positive", "negated", "swapped"):
        sub = [r for r in rows if r["case"] == case]
        require(len(sub) == 28 and all(r["q"].startswith("dev23-") for r in sub), case)
        result[case] = {
            "n": len(sub),
            "status": dict(Counter(r["verdict"]["status"] for r in sub)),
            "reasons": dict(Counter(r["verdict"]["reason"] for r in sub)),
            "nli_only": {
                str(t): sum(r["scores"][1] >= t for r in sub)
                for t in (0.5, 0.7, 0.8, 0.9, 0.95)
            },
        }
    return result


def lead_test(rows):
    items = [x for r in rows for x in r["brief"]]
    tokens = sum(r["tokens"] for r in rows)
    require(
        tokens == sum(x["usage"]["input"] + x["usage"]["output"] for x in items),
        "lead cost",
    )
    return {
        "tasks": sum(bool(r["brief"]) for r in rows),
        "drafts": len(items),
        "retained_text": sum(bool(x.get("text")) for x in items),
        "supported": sum(x["verdict"]["status"] == "supported" for x in items),
        "reasons": dict(Counter(x["verdict"]["reason"] for x in items)),
        "tokens": tokens,
        "completion_tokens": sum(x["usage"]["output"] for x in items),
    }


def plot(data):
    fig = Figure(figsize=(11, 6.2), facecolor="#f7f9fd")
    fig.text(
        0.05,
        0.917,
        "PaperLens  /  Development diagnostics",
        color="#16365b",
        size=17,
        weight="bold",
    )
    fig.text(
        0.05,
        0.857,
        "28 reference facts in 12 answerable tasks. The four refusal tasks are scored separately.",
        color="#465f7b",
        size=10,
    )
    ax = fig.add_axes([0.145, 0.56, 0.82, 0.25], facecolor="#f7f9fd")
    colors = ("#234994", "#8e9acb", "#e6b055", "#c96c54", "#61778e")
    columns = (
        "model",
        "other_final",
        "lost_after_selection",
        "lost_at_selection",
        "not_retrieved",
    )
    labels = (
        "Cited by model",
        "Other final hit",
        "Lost after selection",
        "Not selected",
        "Not retrieved",
    )
    for y, row in enumerate(data["flow"].values()):
        left = 0
        for k, color, caption in zip(columns, colors, labels, strict=True):
            n = row[k]
            ax.barh(
                y,
                n,
                left=left,
                color=color,
                height=0.59,
                label=caption if y == 0 else None,
            )
            if n:
                ax.text(
                    left + n / 2,
                    y,
                    str(n),
                    va="center",
                    ha="center",
                    color="#122c4b"
                    if k in ("other_final", "lost_after_selection")
                    else "white",
                    weight="bold",
                )
            left += n
        require(left == row["targets"], "Flow counts")
    ax.set_yticks([0, 1], ["2.2 fixed", "2.3 end1"])
    ax.set_ylim(1.5, -0.5)
    ax.set_xlim(0, 28)
    ax.set_xticks([])
    ax.legend(
        ncol=5,
        fontsize=9,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.45, 0),
        columnspacing=1.3,
    )
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9, labelcolor="#183558")
    fig.text(
        0.05,
        0.392,
        "Selector pilots  /  Reference hits before writing",
        size=12,
        weight="bold",
        color="#16365b",
    )
    pilots = [r for r in data["selection"] if r["policy"] == "matrix"]
    chart = fig.add_axes([0.11, 0.093, 0.84, 0.25], facecolor="#f7f9fd")
    for delta, key, color in (
        (-0.17, "retrieved", "#9eb8d6"),
        (0.17, "selected", "#234994"),
    ):
        bars = chart.bar(
            [i + delta for i in range(len(pilots))],
            [r[key] for r in pilots],
            width=0.32,
            color=color,
            label=key.capitalize(),
            zorder=2,
        )
        chart.bar_label(bars, padding=2, fontsize=9, color="#17375d")
    chart.set_ylim(0, 30)
    chart.set_yticks([0, 7, 14, 21, 28])
    chart.set_xticks(range(len(pilots)), [r["trial"] for r in pilots])
    chart.legend(
        ncol=2, loc="lower right", bbox_to_anchor=(1, 1.035), frameon=False, fontsize=9
    )
    chart.spines[:].set_visible(False)
    chart.grid(axis="y", color="#dce5ef", zorder=0)
    chart.tick_params(length=0, pad=6, labelcolor="#40536e")
    fig.savefig(OUT / "losses.png", dpi=155)


def main():
    logs, sha = load()
    samples, summary = flow(logs)
    data = {
        "split": "development",
        "sha256_lf": sha,
        "flow": summary,
        "oracle": diagnostic(logs),
        "selection": selection(logs),
        "writer": size_test(logs),
        "calibration": calibration(logs["calibrate"]),
        "lead": lead_test(logs["lead"]),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("flow", samples), ("selection", data["selection"])):
        with (OUT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    plot(data)
    (OUT / "summary.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    print("Development only", OUT)


if __name__ == "__main__":
    main()
