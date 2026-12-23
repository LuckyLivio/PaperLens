"""One additional clean project, compared to the prior browser increment. Loopback, public inputs only."""

import argparse
import json
from hashlib import sha256
from time import monotonic, sleep

import httpx

from .corpus import OUT, ROOT


def read(path):
    return json.loads(path.read_text("utf8"))


def snapshot(p):
    return {
        k: p[k]
        for k in (
            "topic",
            "run_id",
            "id",
            "budget",
            "settings",
            "insights",
            "synthesis",
            "matrix",
            "sections",
            "trace",
        )
    } | dict(
        evidence={
            e["id"]: dict(
                page=e["page"],
                paper_id=e["paper_id"],
                bbox=e.get("bbox"),
                sha256=sha256(e["text"].encode()).hexdigest(),
            )
            for e in p["evidence"]
            if any(e["id"] in x["evidence_ids"] for x in p["insights"])
        }
    )


def compare(increment, full):
    a, b = ({x["id"]: x for x in p["insights"] if x.get("atom_id")} for p in (increment, full))
    common = sorted(a.keys() & b.keys())
    exact = [
        i
        for i in common
        if all(
            a[i][k] == b[i][k]
            for k in ("text", "origin", "status", "dependencies", "passages", "evidence_ids")
        )
    ]
    return dict(
        only_increment=sorted(a.keys() - b.keys()),
        only_full=sorted(b.keys() - a.keys()),
        same_claims=common,
        same_text_status_sources=exact,
        increment_count=len(a),
        full_count=len(b),
        incremental_tokens=increment["budget"]["tokens"],
        full_tokens=full["budget"]["tokens"],
        incremental_seconds=increment["budget"]["elapsed"],
        full_seconds=full["budget"]["elapsed"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--browser", default="v23-second")
    parser.add_argument("--result", default="project-increment")
    args = parser.parse_args()
    for v in (args.browser, args.result):
        if not v.replace("-", "").isalnum():
            raise ValueError("Use a local run name")
    data = ROOT / ".local/agent-browser" / args.browser
    target = OUT / (args.result + ".json")
    if target.exists():
        raise FileExistsError(target)
    case = read(data / "added-input.json")
    inc = read(data / "added.json")
    settings = read(data / "added-request.json")["body"]
    assert (
        settings["topic"] == case["topic"] == inc["topic"] and not settings["online"] and settings["matrix"]
    )
    manifest = {r["id"]: r for r in read(ROOT / "studio/tests/quality23-sources.json")}
    pdfs = []
    for pid, p in zip(case["ids"], inc["papers"], strict=True):
        entry = manifest[pid]
        content = (ROOT / ".local/quality23" / (pid + ".pdf")).read_bytes()
        if sha256(content).hexdigest() != entry["sha256"] or p["digest"] != entry["sha256"]:
            raise ValueError("Different source")
        pdfs.append((pid + ".pdf", content, "application/pdf"))
    with httpx.Client(base_url="http://127.0.0.1:8770/api/research/", trust_env=False, timeout=60) as client:
        created = (
            client.post("projects", json=dict(topic=case["topic"], title="2.3 全量复核 · 公开论文"))
            .raise_for_status()
            .json()
        )
        path = "projects/" + created["id"]
        for pdf in pdfs:
            client.post(path + "/papers", files={"file": pdf}).raise_for_status()
        clock = monotonic()
        run = client.post(path + "/run", json=settings | dict(full=True)).raise_for_status().json()
        while monotonic() - clock < 500:
            p = client.get(path).raise_for_status().json()
            if p["status"] in ("completed", "failed", "cancelled"):
                break
            sleep(0.4)
        assert p["status"] == "completed" and p["run_id"] == run["run_id"], p["status"]
        assert [x["digest"] for x in inc["papers"]] == [x["digest"] for x in p["papers"]]
        result = dict(
            scope="ICML 2025 public demo, one case, warm worker, elapsed excludes ingestion",
            summary=compare(inc, p),
            increment=snapshot(inc),
            full=snapshot(p),
        )
        with target.open("x", encoding="utf8") as f:
            print(json.dumps(result, indent=2, ensure_ascii=False), file=f)
        print(result["summary"])


if __name__ == "__main__":
    main()
