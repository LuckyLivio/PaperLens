"""Read-only paired replay of citation guards on three public development runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess

from psycopg import sql

from eval26.database import connect_private
from eval26.development_scores import aggregate, label, score_engine
from eval26.ledger import OUT, ROOT, read, sha
from research.accuracy import citations40, claims

# Neither schema names nor archive paths can be selected from the command line.
RUNS = {
    "26-NUMERIC31D": (
        "lab26_dev_26_numeric31d",
        "fe550822cd0848b6cb9c7cb7fc5a59710d73cbddd4d81ae09c84b8971785c36d",
    ),
    "26-AB30-BASE": (
        "lab26_dev_ab30_base",
        "a0d6d8be253802cb389793e4a6183b0c48b0214daf493b79647766dd001ec511",
    ),
    "26-AB30-LORA": (
        "lab26_dev_ab30_lora",
        "0a03ae79377be5c7e056411d6e5c8dcbd48c7fba87f126d0993f51740aabdc8d",
    ),
}
HISTORY = {
    "31e-role": (
        "0ce1b89fbbd2fb71e4f723af7bda679bb87d6993",
        "4886a73cb0f2db7049b8d692032e8c071fd81a7ab1906f4da6132d8bf9010946",
        "ROLE = r",
    ),
    "role04": (
        "38d9b35df792d0f476a58e5b8ced59697adb5bdb",
        "11b515010c6ca6383b98a9a16426028cc3281649e3a6ee4c511f75c683e45611",
        "ROLE_ALIASES =",
    ),
}


def historical_guard(name):
    """Use the reviewed role routines only, without checking out another branch."""
    commit, digest, marker = HISTORY[name]
    obj = commit + ":research/accuracy/verify.py"
    blob = subprocess.check_output(
        ["git", "--no-replace-objects", "show", obj], cwd=ROOT
    )
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError("Historical module did not match its reviewed digest")
    source = blob.decode("utf8")
    section = source[source.index(marker) : source.index("OBLIGATION_CHECK =")]
    namespace = {"re": re, "claims": claims}
    # Only the two reviewed, digest-pinned source slices above reach this point.
    exec(compile(section, obj, "exec"), namespace)  # noqa: S102
    return namespace["guard_entity_roles"]


def project_cards(connection, schema, row):
    query = sql.SQL(
        "SELECT body->'run_id',body->'evidence' FROM {}.research_project WHERE id=%s"
    ).format(sql.Identifier(schema))
    record = connection.execute(query, (row["project"],)).fetchone()
    if not record or record[0] != row["run_id"]:
        raise ValueError(f"Original development project unavailable for {row['id']}")
    cards = record[1]
    if [card["id"] for card in cards] != row["evidence_ids"]:
        raise ValueError("Saved candidate list or order changed")
    return cards


def replay(connection, engine, tag, guards):
    schema, digest = RUNS[tag]
    path = OUT / (tag + ".jsonl.gz")
    if sha(path) != digest:
        raise ValueError(f"Archive digest changed for {tag}")
    scores = {name: [] for name in guards}
    for row in read(path):
        evidence = project_cards(connection, schema, row)
        detail = {"run": tag, "id": row["id"]}
        for name, guard in guards.items():
            items, decisions = guard(row["insights"], evidence)
            result = label(row | {"insights": items}, engine)
            scores[name].append(result)
            detail[name] = {
                "complete": result["complete"],
                "hits": len(result["hits"]),
                "correct_calculations": len(result["calculation_hits"]),
                "rejected_ids": [d["claim_id"] for d in decisions],
            }
        print(json.dumps(detail))
    print(
        json.dumps(
            {
                "run": tag,
                "totals": {
                    name: aggregate(results)["total"]
                    for name, results in scores.items()
                },
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--without-role04",
        action="store_true",
        help="Omit local-only audit commit 38d9b35 if unavailable.",
    )
    args = parser.parse_args()
    variants = {
        "original": lambda items, _: (items, []),
        "31e-role": historical_guard("31e-role"),
    }
    if not args.without_role04:
        variants["role04"] = historical_guard("role04")
    variants["guard40"] = citations40.guard
    scorer = score_engine()
    with connect_private() as db:
        db.execute("SET default_transaction_read_only=on")
        for run in RUNS:
            replay(db, scorer, run, variants)
