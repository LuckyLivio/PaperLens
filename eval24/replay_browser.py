"""Apply only workbench paper-order validation to recorded public browser checkpoints."""

import json
import re

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.conninfo import make_conninfo

from research import ROOT
from research.live_sources import guard, workflow
from research.store import dsn


def replay():
    base = ROOT / "studio/acceptance-24/second"
    log = (base / "browser-run.txt").read_text(encoding="utf-8-sig")
    cases = re.findall(r"(?m)^(\w+) project ([0-9a-f]{32}) run ([0-9a-f]{32}) completed", log)
    if len(cases) != 4:
        raise ValueError("Expected four recorded public runs")
    res = []
    with PostgresSaver.from_conn_string(
        make_conninfo(dsn(), options="-cdefault_transaction_read_only=on")
    ) as saver:
        graph = workflow(saver)
        for case, pid, rid in cases:
            snap = graph.get_state({"configurable": {"thread_id": pid + ":" + rid}})
            if not snap.values or snap.next:
                raise ValueError("Archived browser checkpoints are required for local replay")
            s = snap.values
            rows = guard(s["insights"], s["papers"], s["shortlist"])

            def count(rs):
                return sum(i["status"] == "supported" for i in rs)

            changed = [
                dict(id=a["id"], text=a["text"], cite=a["dependencies"], status=b["status"])
                for a, b in zip(s["insights"], rows, strict=True)
                if a["status"] != b["status"]
            ]
            res.append(
                dict(
                    case=case,
                    run=rid,
                    library=[p["id"] for p in s["papers"]],
                    ranked=list(dict.fromkeys(i["paper_id"] for i in s["shortlist"])),
                    before=count(s["insights"]),
                    after=count(rows),
                    changed=changed,
                )
            )
    return res


if __name__ == "__main__":
    print(json.dumps(replay(), ensure_ascii=False, indent=2))
