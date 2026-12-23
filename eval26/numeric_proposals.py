"""Produce an operand-level audit of NUM04 and the NALIGN01 replay."""

import json

from research.accuracy import compute

from .dev_evidence import Corpus, choose
from .ledger import OUT, read


def proposals():
    corpus = Corpus("26-PDF02")
    prompts = {q["id"]: q for q in choose("numeric")}
    baseline = read(OUT / "26-NUM04.jsonl.gz")
    aligned = read(OUT / "26-NALIGN01.jsonl.gz")
    for old, new in zip(baseline, aligned, strict=True):
        qid = old["id"]
        if new["id"] != qid:
            raise ValueError("Unpaired numeric replay")
        topic = prompts[qid]["topic"]
        papers, cards, mapping = corpus.flattened(prompts[qid])
        _, book = compute.make_input(topic, papers, cards)
        if (
            mapping != old["mapping"]
            or {k: e.id for k, e in book.items()} != old["addresses"]
        ):
            raise ValueError("Operand provenance drift")
        for index, program in enumerate(old["choice"]["calculations"]):
            if program != new["choice"]["calculations"][index]:
                raise ValueError("Calculation proposal changed")
            codes = [compute.normalize_code(c) for c in program["codes"]]
            record = {"id": qid, "index": index, "program": program, "operands": []}
            for code in codes:
                e = book[code]
                record["operands"].append(
                    {
                        "code": code,
                        "paper": mapping[e.paper],
                        "page": e.view["page"],
                        "table": e.view["table_number"],
                        "panel": e.view.get("panel"),
                        "caption": e.view.get("caption"),
                        "cell": e.cell,
                        "controls": e.context,
                    }
                )
            for name, row in [("before", old), ("after", new)]:
                choice = row["choice"] | {"calculations": [program]}
                result = compute.execute(topic, papers, book, choice, "proposal audit")
                record[name] = {
                    "picks": [p for p in choice["values"] if p["code"] in codes],
                    "issues": result["issues"],
                    "formulas": [
                        i for i in result["insights"] if i["origin"] == "calculation"
                    ],
                }
            yield record


if __name__ == "__main__":
    for row in proposals():
        print(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
