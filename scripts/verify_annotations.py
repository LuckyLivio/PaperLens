"""Check manual annotation provenance against a captured local parse."""
import argparse
import json
from pathlib import Path
import re


def text(value):
    return " ".join(str(value or "").split())


def verify(source, parsed):
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or not payload.get("documents"):
        raise ValueError("Please fill the version 1 template")
    total = 0
    problems = []
    for document in payload["documents"]:
        digest = document.get("sha256", "")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            problems.append("Missing/invalid document SHA-256")
            continue
        if not document.get("source_url", "").startswith(("http://", "https://")):
            problems.append(f"{digest}: provide an HTTP(S) source link")
        if not text(document.get("license")):
            problems.append(f"{digest}: provide the paper license")
        if not document.get("questions"):
            problems.append(f"{digest}: no questions entered")
        candidates = list(parsed.glob(f"{digest}-*/document.json"))
        direct = parsed / "document.json"
        if direct.is_file():
            candidates.append(direct)
        parses = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in candidates
        ]
        parses = [data for data in parses if data.get("id") == digest]
        if not parses:
            problems.append(f"{digest}: local parsed document not found")
            continue
        for i, qa in enumerate(document.get("questions", []), 1):
            total += 1
            label = f"{digest} question {i}"
            if not text(qa.get("question")) or not text(qa.get("reviewer")):
                problems.append(f"{label}: missing question or reviewer")
            evidence = qa.get("evidence", [])
            if not evidence:
                problems.append(f"{label}: evidence required")
            for ev in evidence:
                quote = text(ev.get("exact_quote"))
                if not quote or not any(
                    para["paragraph_id"] == ev.get("paragraph_id") and quote in text(para["text"])
                    and any(src["page_index"] + 1 == ev.get("page_number") for src in para["sources"])
                    for parsed_document in parses for para in parsed_document["paragraphs"]
                ):
                    problems.append(f"{label}: paragraph, page, or exact quote does not match the local parse")
    return total, problems


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("annotations", type=Path)
    cli.add_argument("parsed_directory", type=Path)
    args = cli.parse_args()
    try:
        total, problems = verify(args.annotations, args.parsed_directory)
    except (ValueError, OSError) as error:
        cli.error(str(error))
    for error in problems:
        print(error)
    print(f"Questions checked: {total}; provenance errors: {len(problems)}")
    return bool(problems)


if __name__ == "__main__":
    raise SystemExit(main())
