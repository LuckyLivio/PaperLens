"""Exercise opt-in V2 from a separate loopback library using original public PDFs."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean
from time import monotonic, sleep
from urllib.parse import urlsplit

import httpx
import pymupdf

from paperlens.app import Library, ROOT
from paperlens.rank_v2.runtime import METHOD, UNIFORM_METHOD
from paperlens.ranking.features import words


FIXTURE = ROOT / "benchmarks" / "pdf_regression_v2.json"
OUTPUT = ROOT / "artifacts" / "v2" / "pdf"
EXPERIMENTAL = {METHOD: "v2", UNIFORM_METHOD: "v2_uniform"}
METHODS = ("qwen", "paperrank", "ablated", *EXPERIMENTAL)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def regression_root(tier):
    return ROOT / ".local" / "phase07-pdf" / tier


def paragraph_sources(parsed, spec, path):
    paragraphs = {p["paragraph_id"]: p for p in parsed["paragraphs"]}
    check = []
    with pymupdf.open(path) as pdf:
        for case in spec["cases"]:
            for ev in case["evidence"]:
                paragraph = paragraphs[ev["paragraph_id"]]
                wanted = set(words(" ".join(ev["anchors"])))
                extracted = set(words(paragraph["text"]))
                assert wanted <= extracted, (case["id"], ev)
                index = ev["page"] - 1
                page = pdf[index]
                original = set()
                for source in paragraph["sources"]:
                    if source["page_index"] != index or source["bbox"] is None:
                        continue
                    assert source["coordinate_space"] == "pdf-rotated-normalized-top-left"
                    l, t, r, b = source["bbox"]
                    rect = pymupdf.Rect(
                        l * page.rect.width, t * page.rect.height,
                        r * page.rect.width, b * page.rect.height,
                    ) * page.derotation_matrix
                    # Add 2 PDF points to tolerate segmentation near glyph boundaries.
                    rect += pymupdf.Rect(-2, -2, 2, 2)
                    original.update(words(page.get_text(clip=rect)))
                coverage = len(wanted & original) / len(wanted)
                assert coverage >= 0.6, (case["id"], ev, original, coverage)
                check.append({
                    "case": case["id"], "paragraph_id": ev["paragraph_id"],
                    "page": ev["page"], "source_box_anchor_coverage": coverage,
                })
    return check


def stage(spec, cache):
    source = ROOT / spec["parse_directory"]
    document = source / "document.json"
    raw = source / "raw.zip"
    pdf = cache / "parser" / "papers" / spec["filename"]
    parsed = load_json(document)
    assert digest(pdf) == parsed["id"] == spec["sha256"]
    assert digest(document) == spec["parser_document_sha256"]
    assert parsed["parser"]["name"] == "MinerU" and parsed["parser"]["tier"] == spec["tier"]
    assert raw.is_file()
    gold_source_check = paragraph_sources(parsed, spec, pdf)
    directory = regression_root(spec["tier"])
    library = Library(
        directory / "library", spec["tier"], ROOT / ".venv-parser" / "Scripts" / "python.exe",
        ROOT / "artifacts" / "model", None, cache, ROOT / "artifacts" / "v2" / "models",
    )
    target = library.output_dir(spec["sha256"])
    target.mkdir(parents=True, exist_ok=True)
    for local in (document, raw):
        copy = target / local.name
        if copy.exists():
            assert digest(copy) == digest(local)
        else:
            shutil.copyfile(local, copy)
    info = {
        "staged_utc": now(), "fixture_sha256": digest(FIXTURE), "parser_cache_reused": True,
        "pdf_sha256": spec["sha256"], "parser_document_sha256": digest(document),
        "cache_profile": library.profile, "tier": spec["tier"], "gold_source_check": gold_source_check,
    }
    record = directory / "stage.json"
    if not record.exists():
        write_json(record, info)
    print(f"{spec['tier']}: staged prior genuine MinerU output, {len(gold_source_check)} source anchors verified")


def call(response):
    response.raise_for_status()
    return response.json()


def import_cached(client, spec, pdf):
    url = f"/api/documents/{spec['sha256']}"
    preexisting = client.get(url).status_code == 200
    with pdf.open("rb") as stream:
        outcome = call(client.post("/api/documents", files={"file": (pdf.name, stream, "application/pdf")}))
    assert outcome["id"] == spec["sha256"]
    if preexisting:
        assert outcome["cache_hit"]
    deadline = monotonic() + 20
    while monotonic() < deadline:
        remote = call(client.get(url))
        if remote["state"] == "ready":
            assert remote["parser"]["tier"] == spec["tier"]
            break
        if remote["state"] == "failed":
            raise RuntimeError(remote["error"])
        sleep(.1)
    else:
        raise TimeoutError("Genuine parser cache was not restored")
    document = load_json(ROOT / spec["parse_directory"] / "document.json")
    for key in ("paragraphs", "blocks", "pages"):
        assert remote[key] == document[key]
    body = client.get(f"{url}/pdf")
    body.raise_for_status()
    assert sha256(body.content).hexdigest() == spec["sha256"]
    return url, remote


def grade(hits, case, timing):
    ids = [r["paragraph_id"] for r in hits]
    positions = {identifier: rank for rank, identifier in enumerate(ids, 1)}
    gold = [x["paragraph_id"] for x in case["evidence"]]
    ranks = [positions.get(identifier) for identifier in gold]
    first = min((rank for rank in ranks if rank is not None), default=math.inf)
    return {
        "gold_ranks": dict(zip(gold, ranks, strict=True)),
        "first_rank": None if math.isinf(first) else first,
        "rr@30": 1 / first,
        **{f"recall@{k}": sum(rank is not None and rank <= k for rank in ranks) / len(gold)
           for k in (1, 3, 5, 10)},
        "timing_ms": timing,
        "top_five": [{
            "paragraph_id": hit["paragraph_id"], "score": hit["score"],
            "sources": hit["sources"], **({"comparison": hit["comparison"]} if "comparison" in hit else {}),
        } for hit in hits[:5]],
    }


def search(client, url, query, method):
    return call(client.post(f"{url}/search", json={"query": query, "method": method, "limit": 30}))


def check_comparison(direct, compared, paragraphs, model_key):
    assert compared["candidate_count"] == len(paragraphs)
    model = compared["model"][model_key]
    assert model["weights_loaded"], model
    assert [r["paragraph_id"] for r in direct["results"]] == [r["paragraph_id"] for r in compared["qwen_results"]]
    for position, (out, qwen) in enumerate(zip(direct["results"], compared["qwen_results"], strict=True), 1):
        assert qwen["comparison"]["qwen_rank"] == position
        assert math.isclose(out["score"], qwen["score"], abs_tol=1e-6)
    for position, hit in enumerate(compared["results"], 1):
        scores = hit["comparison"]
        assert scores["v2_rank"] == position
        assert abs(scores["residual"]) <= model["alpha"] + 1e-6
        assert math.isclose(scores["qwen_cosine"] + scores["residual"], hit["score"], abs_tol=1e-6)
        assert hit["sources"] == paragraphs[hit["paragraph_id"]]["sources"]
    return model


def run(spec, cache, origin, output):
    parsed_origin = urlsplit(origin)
    if (parsed_origin.scheme != "http" or parsed_origin.hostname != "127.0.0.1" or parsed_origin.username
            or parsed_origin.path or parsed_origin.query or parsed_origin.fragment):
        raise ValueError("Use the isolated loopback workbench address")
    with httpx.Client(base_url=origin, timeout=90, trust_env=False) as client:
        health = call(client.get("/api/health"))
        assert health["default_method"] == "ablated"
        available = {x["id"] for x in health["methods"] if x["available"]}
        assert METHOD in available
        experimental = {method: key for method, key in EXPERIMENTAL.items() if method in available}
        pdf = cache / "parser" / "papers" / spec["filename"]
        url, document = import_cached(client, spec, pdf)
        paragraphs = {p["paragraph_id"]: p for p in document["paragraphs"]}
        cases = []
        models = {}
        for case in spec["cases"]:
            query = case["question"]
            direct = search(client, url, query, "qwen")
            responses = {
                "qwen": direct,
                "paperrank": search(client, url, query, "paperrank"),
                "ablated": search(client, url, query, "ablated"),
            }
            for method, model_key in experimental.items():
                responses[method] = search(client, url, query, method)
                models[method] = check_comparison(direct, responses[method], paragraphs, model_key)
            graded = {method: grade(response["results"], case, response["timing_ms"])
                      for method, response in responses.items()}
            cases.append(case | {"methods": graded})
            print(case["id"], {m: r["first_rank"] for m, r in graded.items()}, flush=True)
        formulas = [b for b in document["blocks"] if b.get("type") == "formula"]
        tables = [b for b in document["blocks"] if b.get("type") == "table" and b.get("table_rows")]
        assert formulas and tables
        csv = client.post(f"{url}/tables/{tables[0]['block_id']}/csv", json={})
        csv.raise_for_status()
        assert csv.content and "text/csv" in csv.headers["content-type"]
        compared = responses[METHOD]
        for fmt in ("json", "md"):
            exported = client.post(f"{url}/export/{fmt}", json=compared)
            exported.raise_for_status()
            if fmt == "json":
                result = exported.json()["results"][0]
                assert result["comparison"] == compared["results"][0]["comparison"]
                assert result["sources"] == compared["results"][0]["sources"]
            else:
                assert "PaperRank V2" in exported.text and "余弦" in exported.text
    staged = load_json(regression_root(spec["tier"]) / "stage.json")
    write_json(output, {
        "completed_utc": now(), "fixture_sha256": digest(FIXTURE), "filename": spec["filename"],
        "pdf_sha256": spec["sha256"], "parser": document["parser"], "stage": staged,
        "pages": len(document["pages"]), "candidates": len(paragraphs), "formula_blocks": len(formulas),
        "structured_tables": len(tables), "exports_verified": ["CSV", "JSON", "Markdown"],
        "default_method": health["default_method"], "models": models, "cases": cases,
    })


def summarize(path):
    records = [load_json(OUTPUT / f"{tier}.json") for tier in ("standard", "basic")]
    assert all(r["fixture_sha256"] == digest(FIXTURE) for r in records)
    assert all(r["models"] == records[0]["models"] for r in records)
    cases = [case for r in records for case in r["cases"]]
    keys = ("rr@30", "recall@1", "recall@3", "recall@5", "recall@10")
    methods = [m for m in METHODS if all(m in case["methods"] for case in cases)]
    summary = {
        "scope": "Small manual real-PDF regression; distinct from official QASPER generalization.",
        "case_count": len(cases), "papers": [r["filename"] for r in records],
        "per_method_means": {m: {k.replace("rr@30", "mrr@30"): mean(c["methods"][m][k] for c in cases)
                                 for k in keys} for m in methods},
        "per_question_first_ranks": [
            {"id": c["id"], "methods": {m: c["methods"][m]["first_rank"] for m in methods}}
            for c in cases
        ],
    }
    write_json(path, summary)
    print(json.dumps(summary, indent=2))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("stage", "run", "summarize"))
    cli.add_argument("--tier", choices=("standard", "basic"), default="standard")
    cli.add_argument("--origin", default="http://127.0.0.1:8766")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.action == "summarize":
        return summarize(args.output or OUTPUT / "summary.json")
    cache = Path(os.environ.get("PAPERLENS_CACHE", "E:/PaperLensCache"))
    spec = next(document for document in load_json(FIXTURE)["documents"] if document["tier"] == args.tier)
    if args.action == "stage":
        return stage(spec, cache)
    return run(spec, cache, args.origin, args.output or OUTPUT / f"{args.tier}.json")


if __name__ == "__main__":
    main()
