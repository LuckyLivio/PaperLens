"""Evaluate paper, question and long-passage overlap without model outputs."""

import json
import re
import tarfile
import unicodedata
from collections import Counter, defaultdict

from .sources import GROUPS, ROOT, json_bytes, lines, require, sha


def tokens(text):
    return re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", text).casefold())


def key(text):
    return re.sub(r"\W+", "", unicodedata.normalize("NFKC", text).casefold())


def normid(pid):
    return re.sub(r"^(?:v\d+|joss)-", "", pid.casefold())


def text_of(paper):
    if paper.get("blocks"):
        return " ".join(b["text"] for b in paper["blocks"])
    return paper.get("abstract", "") or ""


def previous():
    papers, queries = [], []
    for name in ("dev", "test", "challenge"):
        papers.extend(lines(ROOT / f"general_eval/{name}_papers.jsonl"))
        queries.extend(lines(ROOT / f"general_eval/{name}.jsonl"))
    queries.extend(lines(ROOT / "general_eval/scholar_cs.jsonl"))
    for name in (
        "eval22/heldout",
        "eval23/dev",
        "eval23/heldout",
        "eval24/dev",
        "eval24/heldout",
        "eval25/dev",
        "eval25/heldout",
    ):
        papers.extend(lines(ROOT / name / "papers.jsonl"))
        queries.extend(lines(ROOT / name / "questions.jsonl"))
    for split in ("dev", "test"):
        for item in lines(ROOT / f"agent_eval/{split}.jsonl"):
            papers.extend(item["papers"])
            queries.append(item)
    for case in json.loads(
        (ROOT / "artifacts/general_eval/scholar_sources.json").read_bytes()
    )["cases"]:
        papers.extend(case["retained"])
    studio = ROOT / "studio/tests"
    for prefix in (
        "",
        "synthesis-",
        "quality22-",
        "quality23-",
        "quality24-",
        "quality25-",
    ):
        papers.extend(json.loads((studio / (prefix + "sources.json")).read_bytes()))
    for n in (24, 25):
        queries.extend(json.loads((studio / f"quality{n}-cases.json").read_bytes()))
    for p in json.loads((ROOT / "benchmarks/pdf_regression_v2.json").read_bytes())[
        "documents"
    ]:
        papers.append(p)
        queries.extend({"topic": q["question"]} for q in p["cases"])
    for q in json.loads(
        (ROOT / "benchmarks/final/audit/question_types.json").read_bytes()
    )["rows"]:
        queries.append({"topic": q["question"]})
    for name in (
        "v3/manifest.json",
        "v4/external_manifest.json",
        "v5/new_manifest.json",
        "final/benchmark/holdout.json",
    ):
        splits = json.loads((ROOT / "artifacts" / name).read_bytes())["splits"]
        for split in splits.values():
            for p in split:
                papers.append(
                    {
                        "id": p["paper_id"],
                        "title": p["title"],
                        "sha256": p["pdf_sha256"],
                    }
                )
                queries.extend({"topic": q["text"]} for q in p["questions"])
    for version in ("initial", "final"):
        path = ROOT / f"artifacts/answer-presentation/browser/{version}/queries.json"
        queries.extend({"topic": q["question"]} for q in json.loads(path.read_bytes()))
    # Only titles, IDs, hashes and prompt text enter this check. No developer
    # annotations, product settings or predictions are read.
    dev = ROOT / "eval26/dev"
    dev_sources = lines(dev / "papers.jsonl")
    dev_prompts = lines(dev / "prompts.jsonl")
    require(dev_sources and dev_prompts, "Development inputs missing")
    papers.extend({k: p[k] for k in ("id", "sha256", "title")} for p in dev_sources)
    queries.extend({"topic": q["topic"]} for q in dev_prompts)
    require(
        set(GROUPS).isdisjoint(q.get("cluster") for q in queries),
        "Repeated historical cluster",
    )
    return papers, queries


def history_hash(papers, prompts):
    """Pin the comparison fields, excluding any labels, private paths and outputs."""
    return sha(
        json_bytes(
            {
                "papers": [
                    {
                        k: p.get(k, "")
                        for k in ("id", "title", "doi", "sha256", "url", "pdf_url")
                    }
                    | {"text_sha256": sha(text_of(p).encode())}
                    for p in papers
                ],
                "prompts": [q["topic"] for q in prompts],
            }
        )
    )


def qasper():
    """Read only JSON members with the project's published SHA-256 pins."""
    pins = json.loads((ROOT / "artifacts/qasper_source.json").read_bytes())["sha256"]
    for name, checksum in sorted(pins.items()):
        if not name.endswith(".tgz"):
            continue
        path = ROOT / "artifacts/eval23/cache" / name
        require(sha(path.read_bytes()) == checksum, "Unexpected QASPER archive")
        with tarfile.open(path, "r:gz") as archive:
            for member in archive:
                if not member.name.endswith(".json"):
                    continue
                data = archive.extractfile(member).read()
                require(sha(data) == pins[member.name], "Unexpected QASPER paper data")
                for pid, paper in json.loads(data).items():
                    sections = [p for s in paper["full_text"] for p in s["paragraphs"]]
                    yield (
                        {
                            "id": pid,
                            "title": paper["title"],
                            "abstract": " ".join([paper["abstract"] or "", *sections]),
                        },
                        [a["question"] for a in paper["qas"]],
                    )


def shingles(t, n, stride=1):
    return {tuple(t[i : i + n]) for i in range(0, len(t) - n + 1, stride)}


def jaccard(aa, bb):
    return len(aa & bb) / max(1, len(aa | bb))


def closest(new, other, label, thresholds):
    """Compare each held-out string against all older and earlier held-out strings."""
    history = [tokens(x) for x in other if x]
    frozen = {(tuple(x), k): shingles(x, k) for x in history for k in (1, 3)}
    best = [0.0, 0.0]
    for text in new:
        words = tokens(text)
        for i, k in enumerate((1, 3)):
            a = shingles(words, k)
            for b in history:
                overlap = jaccard(a, frozen[tuple(b), k])
                require(
                    overlap < thresholds[i],
                    ("Near-duplicate", label, text, b, k, overlap),
                )
                best[i] = max(best[i], overlap)
            frozen[tuple(words), k] = a
        history.append(words)
    return {
        f"max_{label}_word_Jaccard": round(best[0], 5),
        f"max_{label}_trigram_Jaccard": round(best[1], 5),
    }


def check(papers, questions, deep=False):
    prior, earlier = previous()
    fingerprints = (
        (ROOT / "eval23/heldout/qasper_titles.sha256").read_text().splitlines()
    )
    require(len(fingerprints) == 1585, "Historical title hashes missing")
    require(
        set(fingerprints).isdisjoint(sha(key(p["title"]).encode()) for p in papers),
        "Overlapping QASPER paper title",
    )
    qasper_titles, qasper_questions, qasper_ids = [], [], set()
    training_checks = {}
    current_samples = defaultdict(list)
    quotes = defaultdict(list)
    quote_sizes = {}
    quote_matches = {}
    sizes = {}
    if deep:
        # Every eighth 12-word window in each new PDF, compared with every
        # 12-word window of older sources. Shared reference lists count too.
        for p in papers:
            sample = shingles(tokens(text_of(p)), 12, 8)
            sizes[p["id"]] = len(sample)
            for span in sample:
                current_samples[span].append(p["id"])
        # Check all the windows in *every* selected answer span, including
        # the intervening windows omitted by the paper-level stride.
        for q in questions:
            for i, ref in enumerate(q["refs"]):
                item = q["id"], i, ref["paper_id"]
                qgrams = shingles(tokens(ref["quote"]), 12)
                require(qgrams, ("Reference shorter than 12 tokens", q["id"], i))
                quote_sizes[item] = len(qgrams)
                for span in qgrams:
                    quotes[span].append(item)
    max_overlap = 0.0

    def compare(p):
        nonlocal max_overlap
        hits, near = Counter(), Counter()
        for span in shingles(tokens(text_of(p)), 12):
            if span in current_samples:
                hits.update(current_samples[span])
            if span in quotes:
                near.update(quotes[span])
        for item, n in near.items():
            if p.get("id") == item[-1]:
                continue
            fraction = n / quote_sizes[item]
            require(fraction < 0.25, ("Shared reference windows", item[:2]))
            quote_matches[item] = max(quote_matches.get(item, 0.0), fraction)
        for pid, n in hits.items():
            if p.get("id") == pid:
                continue
            fraction = n / sizes[pid]
            require(fraction < 0.25, ("Shared passages", p.get("id"), pid, fraction))
            max_overlap = max(max_overlap, fraction)

    if deep:
        for p in prior + papers:
            compare(p)
        for p, qs in qasper():
            compare(p)
            qasper_titles.append(p["title"])
            qasper_ids.add(p["id"])
            qasper_questions.extend(qs)
        require(len(qasper_titles) == 1585, "QASPER data incomplete")
        for version in ("data_manifest.json", "v2/data_manifest.json"):
            manifest = json.loads((ROOT / "artifacts" / version).read_bytes())
            ids = {
                p["paper_id"] for split in manifest["splits"].values() for p in split
            }
            require(ids <= qasper_ids, "Additional training or validation sources")
            training_checks[version] = len(ids)
        require(
            set(fingerprints) == {sha(key(t).encode()) for t in qasper_titles},
            "QASPER drift",
        )

    for field in ("id", "title", "doi", "sha256", "url", "pdf_url"):
        converter = (
            key if field == "title" else normid if field == "id" else str.casefold
        )
        held = [converter(p[field]) for p in papers if p.get(field)]
        history = {converter(p[field]) for p in prior if p.get(field)}
        require(
            len(held) == len(set(held)) and history.isdisjoint(held),
            ("Paper overlap", field, history.intersection(held)),
        )

    historical = sorted({q["topic"] for q in earlier} | set(qasper_questions))
    prompts = [q["topic"] for q in questions]
    require(
        len(prompts) == len({key(t) for t in prompts})
        and set(map(key, historical)).isdisjoint(map(key, prompts)),
        "Repeated question",
    )
    titles = sorted({p["title"] for p in prior if p.get("title")} | set(qasper_titles))
    stats = {
        "historical_paper_records_before_qasper_union": len(prior),
        "historical_records_with_blocks_or_abstract": sum(
            bool(text_of(p)) for p in prior
        ),
        "historical_fields_sha256": history_hash(prior, earlier),
        "training_validation_test_manifest_ids_within_qasper": training_checks,
        "qasper_title_hashes": len(fingerprints),
        "historical_unique_titles_checked_for_similarity": len(titles),
        "historical_unique_prompts_checked_for_similarity": len(historical),
        "qasper_question_records": len(qasper_questions),
        "historical_development_overlaps_flagged": 0,
        "max_shared_pdf_fraction": round(max_overlap, 6) if deep else None,
        "max_shared_quote_fraction": round(max(quote_matches.values(), default=0), 6)
        if deep
        else None,
        "references_with_any_shared_12gram": len(quote_matches) if deep else None,
        **closest([p["title"] for p in papers], titles, "title", (0.78, 0.70)),
        **closest(prompts, historical, "prompt", (0.72, 0.55)),
    }
    return stats
