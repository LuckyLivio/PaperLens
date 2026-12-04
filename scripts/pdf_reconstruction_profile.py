"""Measure Qwen token lengths without truncation or running model inference."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from transformers import AutoTokenizer

from paperlens.pdf_domain.reconstruct import reconstruct_document


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def profile(tokenizer, texts):
    counts = []
    for start in range(0, len(texts), 256):
        encoded = tokenizer(texts[start:start + 256], add_special_tokens=True, truncation=False,
                            return_attention_mask=False)
        counts.extend(len(row) for row in encoded.input_ids)
    counts = np.array(counts, dtype=np.int64)
    ps = np.percentile(counts, [10, 25, 50, 75, 90, 95, 99]).tolist() if len(counts) else [0] * 7
    return {
        "count": len(counts),
        "p10_p25_p50_p75_p90_p95_p99": dict(zip(("p10", "p25", "p50", "p75", "p90", "p95", "p99"), ps)),
        "at_most_32": int((counts <= 32).sum()),
        "over_512": int((counts > 512).sum()),
    }


def smoke(tokenizer, doc, parse_digest):
    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=True, truncation=False))

    start = perf_counter()
    result = reconstruct_document(doc, count_tokens=count)
    elapsed = (perf_counter() - start) * 1000
    locations = {block["block_id"]: block["location"] for block in doc["blocks"]}
    joined = []
    for row in result["paragraphs"]:
        if not (row["token_count"] == count(row["text"]) <= 512
                and row["context_token_count"] == count(row["context_text"]) <= 512
                and all(src == locations[src["block_id"]] for src in row["sources"])):
            raise ValueError(f"Source provenance or token count mismatch for {row['paragraph_id']}")
        pages = [source["page_index"] for source in row["sources"]]
        if len(set(pages)) > 1 or len(row["original_paragraph_ids"]) > 1:
            joined.append({"paragraph_id": row["paragraph_id"], "operations": row["reconstruction_rules"],
                           "source_ids": [source["block_id"] for source in row["sources"]], "page_indices": pages})
    return {
        "document_sha256": doc["id"], "parse_sha256": parse_digest, "parser_tier": doc["parser"]["tier"],
        "metrics": result["metrics"], "cpu_reconstruction_ms": elapsed, "cross_boundary_sources": joined,
        "excluded_ids": [{key: item[key] for key in ("paragraph_id", "reason")} for item in result["excluded"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=Path("artifacts/v2/train/index.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/v3/reconstruction_token_profile.json"))
    parser.add_argument("--known-pdf", type=Path, action="append", default=[])
    parser.add_argument("--smoke-output", type=Path)
    args = parser.parse_args()
    metadata = read_json(Path("artifacts/model/model.json"))["embedding_config"]
    tokenizer = AutoTokenizer.from_pretrained(metadata["model_dir"], local_files_only=True, trust_remote_code=False)
    train = read_json(args.training)
    if train.get("split") != "train":
        raise SystemExit("Select the QASPER training index")
    texts = [paragraph["text"] for doc in train["papers"] for paragraph in doc["paragraphs"]]
    result = {
        "tokenizer_revision": metadata["revision"],
        "training_index_sha256": sha256(args.training.read_bytes()).hexdigest(),
        "training_paper_count": len(train["papers"]),
        "training": profile(tokenizer, texts),
        "historical_pdf": {},
    }
    smoke_results = {}
    for path in args.known_pdf:
        doc = read_json(path)
        result["historical_pdf"][doc["source"]["file_name"]] = {
            "source_sha256": doc["id"],
            **profile(tokenizer, [paragraph["text"] for paragraph in doc["paragraphs"]]),
        }
        if args.smoke_output:
            checksum = sha256(path.read_bytes()).hexdigest()
            smoke_results[doc["source"]["file_name"]] = smoke(tokenizer, doc, checksum)
            if sha256(path.read_bytes()).hexdigest() != checksum:
                raise ValueError("Historical normalized parser fixture unexpectedly changed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.smoke_output:
        args.smoke_output.parent.mkdir(parents=True, exist_ok=True)
        args.smoke_output.write_text(json.dumps(smoke_results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
