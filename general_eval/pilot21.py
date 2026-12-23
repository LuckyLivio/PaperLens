"""Run five preselected questions on the separately retrieved public MCP catalog."""

import json
from general_eval.run21 import BASE, ROOT, run
from research.documents import abstract_cards


def main():
    folder = ROOT / ".local/agent21"
    questions = [json.loads(x) for x in (BASE / "scholar_cs.jsonl").read_text("utf8").splitlines()]
    catalogs = {
        c["id"]: c["papers"]
        for c in map(json.loads, (folder / "scholar_corpus.jsonl").read_text("utf8").splitlines())
    }
    with (folder / "pilot.jsonl").open("x", encoding="utf8") as f:
        for question in questions:
            papers = catalogs[question["id"]]
            evidence = [e for p in papers for e in abstract_cards(p)]
            result = run(question["topic"], "full", papers, evidence)
            f.write(json.dumps(result | dict(id=question["id"]), ensure_ascii=False) + "\n")
            f.flush()
            print(question["id"], result["budget"], len(result["insights"]), flush=True)


if __name__ == "__main__":
    main()
