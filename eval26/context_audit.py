"""Development-only replay of source coverage in the actual generation context."""

import argparse

from .dev_evidence import Corpus
from .development_scores import score_engine, scoring_version
from .ledger import LOG, OUT, pack, read, sha
from .read_trial import file


def compare_hits(links, shortlist, context):
    def hits(cards):
        return {ref for card in cards for ref in links[card]}

    before = hits(shortlist)
    if context is None:
        return {
            "shortlist": sorted(before),
            "context": None,
            "lost": None,
            "added": None,
        }
    after = hits(context)
    return {
        "shortlist": sorted(before),
        "context": sorted(after),
        "lost": sorted(before - after),
        "added": sorted(after - before),
    }


def audit(rank_tag, draft_tag):
    starts = [e for e in read(LOG) if e["id"] == draft_tag and e["status"] == "start"]
    if len(starts) != 1:
        raise ValueError("Expected one development draft descriptor")
    cfg = starts[0]["config"]
    rank_digest = sha(file(rank_tag))
    if (
        cfg.get("role") != "development"
        or cfg["settings"].get("rank") != rank_tag
        or cfg["settings"].get("order") != "chosen"
        or cfg["inputs"].get(rank_tag) != rank_digest
    ):
        raise ValueError("Draft did not use the supplied chosen ranking")
    engine = score_engine()
    ranks = {r["id"]: r for r in read(file(rank_tag))}
    corpora = {}
    output = []
    for draft in read(file(draft_tag)):
        qid = draft["id"]
        q = engine.questions[qid]
        rank = ranks[qid]
        view = rank["views"]
        if view not in corpora:
            corpora[view] = Corpus(view)
        _, rows, mapping = corpora[view].flattened(q)
        if (
            mapping != rank["mapping"]
            or mapping != draft["mapping"]
            or len(rows) != rank["n"]
        ):
            raise ValueError(f"Changed development corpus for {qid}")
        links = engine.targets(qid, rows, mapping)
        context = draft.get("context")
        output.append(
            {
                "id": qid,
                "refs": len(q["refs"]),
                "error": draft.get("error"),
                "context_recorded": context is not None,
                **compare_hits(links, [rows[i]["id"] for i in rank["chosen"]], context),
            }
        )
    summary = {
        name: sum(len(r[name]) for r in output if r[name] is not None)
        for name in ("shortlist", "context", "lost", "added")
    }
    result = {
        "rank": rank_digest,
        "draft": sha(file(draft_tag)),
        "scorer": scoring_version(),
        "questions": len(output),
        "context_recorded": sum(r["context_recorded"] for r in output),
        "refs": sum(r["refs"] for r in output),
        "summary": summary,
        "rows": output,
    }
    dest = OUT / f"{draft_tag}-context.json"
    text = pack(result) + "\n"
    if not dest.exists():
        with dest.open("x", encoding="utf8", newline="\n") as handle:
            handle.write(text)
    elif dest.read_text("utf8") != text:
        raise ValueError("Context audit changed; retain the existing record")
    print(draft_tag, len(output), result["refs"], summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranking")
    parser.add_argument("drafts", nargs="+")
    args = parser.parse_args()
    for tag in args.drafts:
        audit(args.ranking, tag)
