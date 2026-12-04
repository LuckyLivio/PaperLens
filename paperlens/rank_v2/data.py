"""Freeze independent paper splits and stage reproducible cached embeddings."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from tempfile import NamedTemporaryFile

import numpy as np

from paperlens.ranking.encoders import QwenEncoder
from paperlens.ranking.features import Paragraph
from paperlens.ranking.qasper import (
    file_digest, freeze_splits, input_paths, load_json, load_selected, paper_rows, rows,
)


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts" / "v2"
CACHE_ROOT = Path("E:/PaperLensCache")
PREPARED = ARTIFACTS
MANIFEST = "data_manifest.json"
QWEN_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"


def atomic_json(path, payload):
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="\n",
                            delete=False, suffix=".tmp") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    Path(handle.name).replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def freeze(data, output, previous=ROOT / "artifacts"):
    target = output / MANIFEST
    if target.exists():
        raise FileExistsError(f"V2 manifest already frozen: {target}")
    historic_path = previous / "data_manifest.json"
    history_rows = previous / "test_predictions.jsonl"
    historic = read_json(historic_path)
    old = {paper["paper_id"] for paper in historic["splits"]["test"]}
    with history_rows.open(encoding="utf-8") as source:
        exposed = {json.loads(line)["paper_id"] for line in source if line.strip()}
    if old != exposed:
        raise ValueError("Historical manifest/test-prediction paper IDs differ; audit the difference first")
    records, stats, selected = freeze_splits(
        data, {"train": 888, "validation": 281, "test": 416},
    )
    test_stats = stats["test"]
    holdout = [p for p in selected["test"] if p.id not in old]
    removed = len(selected["test"]) - len(holdout)
    test_counts = Counter()
    for paper in holdout:
        test_counts.update(paper.counts)
    stats["test"] = {
        "source_papers": test_stats["source_papers"],
        "eligible_before_historical_exclusion": len(selected["test"]),
        "scanned_and_rejected_papers": test_stats["scanned_and_rejected_papers"],
        "overlap_excluded_papers": test_stats["overlap_excluded_papers"],
        "excluded_historical_papers": removed,
        "papers": len(holdout),
        "paragraphs": sum(len(p.paragraphs) for p in holdout),
        "eligible_questions": sum(len(p.questions) for p in holdout),
        **test_counts,
    }
    records["splits"]["test"] = [p for p in records["splits"]["test"] if p["paper_id"] not in old]
    identifiers = [{p["paper_id"] for p in papers} for papers in records["splits"].values()]
    if sum(map(len, identifiers)) != len(set().union(*identifiers)) or identifiers[-1] & old:
        raise ValueError("V2 split leakage")
    records.update({
        "phase": "07",
        "frozen_at_utc": now(),
        "historic_exclusion_paper_ids": sorted(old),
        "historic_manifest_sha256": file_digest(historic_path),
        "historic_prediction_sha256": file_digest(history_rows),
        "selection_rule": (
            "All official papers surviving V1's exact/NFKC, answerable text-evidence and minimum two "
            "candidates criteria, using the V1 duplicate audit across raw splits. Holdout excludes all "
            "historically evaluated test papers. Seed 17 fixes order and nests the legacy 120 training papers."
        ),
    })
    legacy_train = [p["paper_id"] for p in historic["splits"]["train"]]
    if legacy_train != [p["paper_id"] for p in records["splits"]["train"][:len(legacy_train)]]:
        raise ValueError("First 120 training papers must match the historical manifest")
    records["historic_train_paper_ids"] = legacy_train
    records["historic_validation_paper_ids"] = [p["paper_id"] for p in historic["splits"]["validation"]]
    atomic_json(target, records)
    digest = file_digest(target)
    atomic_json(output / "data_stats.json", {
        "manifest_sha256": digest, "validation_untouched_by_v1_paper_count": (
            stats["validation"]["papers"] - len(records["historic_validation_paper_ids"])
        ), "splits": stats,
    })
    print("Frozen", digest, flush=True)
    for split, v in stats.items():
        print(split, v["papers"], v["eligible_questions"], v["paragraphs"], v.get("gold_pairs"), flush=True)


@dataclass(frozen=True)
class PreparedPaper:
    paper_id: str
    paragraphs: tuple
    paragraph_start: int
    queries: tuple


class Corpus:
    """Read-only index and memory-mapped arrays in fixed document order."""
    def __init__(self, prepared, split, manifest_hash=None):
        directory = Path(prepared) / split
        self.index = read_json(directory / "index.json")
        if self.index["split"] != split:
            raise ValueError("Wrong prepared split")
        if manifest_hash is not None and self.index["manifest_sha256"] != manifest_hash:
            raise ValueError("Prepared split belongs to a different manifest")
        self.paragraph_vectors = np.load(directory / "paragraph_vectors.npy", mmap_mode="r", allow_pickle=False)
        self.query_vectors = np.load(directory / "query_vectors.npy", mmap_mode="r", allow_pickle=False)
        self.heading_vectors = np.load(directory / "heading_vectors.npy", mmap_mode="r", allow_pickle=False)
        self.papers = tuple(PreparedPaper(
            paper_id=row["paper_id"],
            paragraphs=tuple(Paragraph(p["id"], p["text"], tuple(p["section_path"]), p["section_id"])
                             for p in row["paragraphs"]),
            paragraph_start=row["paragraph_start"],
            queries=tuple(row["queries"]),
        ) for row in self.index["papers"])
        p_count = sum(len(p.paragraphs) for p in self.papers)
        q_count = sum(len(p.queries) for p in self.papers)
        if self.paragraph_vectors.shape != (p_count, 1024) or self.heading_vectors.shape != (p_count, 1024):
            raise ValueError("Invalid paragraph embedding shape")
        if self.query_vectors.shape != (q_count, 1024):
            raise ValueError("Invalid query embedding shape")

    def vectors(self, paper):
        index = slice(paper.paragraph_start, paper.paragraph_start + len(paper.paragraphs))
        return self.paragraph_vectors[index], self.heading_vectors[index]


def save_vectors(encoder, texts, target, query=False, blank=False, chunk_size=8192):
    temp = target.with_suffix(".pending.npy")
    output = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(len(texts), 1024))
    for start in range(0, len(texts), chunk_size):
        batch = texts[start:start + chunk_size]
        unique = list(dict.fromkeys(t for t in batch if t or not blank))
        vectors = encoder.encode(unique, query=query, progress=True)
        lookup = {text: vec for text, vec in zip(unique, vectors, strict=True)}
        if blank:
            lookup[""] = np.zeros(1024, dtype=np.float32)
        output[start:start + len(batch)] = np.stack([lookup[text] for text in batch])
    output.flush()
    del output
    temp.replace(target)


def extractive_phrases(raw_paper):
    """Conservative negative filtering hints, available only for training records."""
    hints = {}
    for row in rows(raw_paper.get("qas")):
        phrases = set()
        for annotation in rows(row.get("answers")):
            answer = annotation.get("answer") or {}
            if not answer.get("unanswerable"):
                phrases.update(span for span in answer.get("extractive_spans") or ()
                               if isinstance(span, str) and span.strip())
        hints[str(row.get("question_id"))] = sorted(phrases)
    return hints


def prepare(data, output, prepared, splits, model, vectors, device, selection_lock=None):
    manifest_path = output / MANIFEST
    digest = file_digest(manifest_path)
    manifest = read_json(manifest_path)
    if "test" in splits:
        if set(splits) != {"test"} or not selection_lock or not selection_lock.is_file():
            raise ValueError("Holdout encoding needs a separate explicit frozen selection lock")
        lock = read_json(selection_lock)
        if lock.get("manifest_sha256", lock.get("data_manifest_sha256")) != digest:
            raise ValueError("Frozen selection lock references a different data manifest")
    encoder = QwenEncoder(model, QWEN_REVISION, vectors, device=device, max_tokens=512, batch_size=32)
    if device == "cuda" and not encoder.torch.cuda.is_available():
        raise RuntimeError("CUDA is mandatory to reuse identical BF16 vectors for this experiment")
    for split in splits:
        directory = prepared / split
        directory.mkdir(exist_ok=True, parents=True)
        if (directory / "index.json").exists():
            Corpus(prepared, split, digest)
            print("Already prepared:", split, flush=True)
            continue
        started = perf_counter()
        measurement_start = encoder.timing()
        papers = load_selected(data, manifest, [split])[split]
        raw_train = (dict(paper_rows(load_json(input_paths(data)[split])))
                     if split == "train" else None)
        index, paragraphs, headings, queries = [], [], [], []
        for paper in papers:
            entry = {
                "paper_id": paper.id,
                "paragraph_start": len(paragraphs),
                "paragraphs": [asdict(p) for p in paper.paragraphs],
                "queries": [],
            }
            paragraphs.extend(p.text for p in paper.paragraphs)
            headings.extend(p.heading for p in paper.paragraphs)
            alignment = {a["question_id"]: a for a in paper.alignment}
            hints = extractive_phrases(raw_train[paper.id]) if raw_train is not None else {}
            for q in paper.questions:
                ambiguous = {candidate_id for item in alignment[q.id]["evidence"] if item["status"] == "ambiguous"
                             for candidate_id in item["candidate_ids"]}
                ready = {"id": q.id, "text": q.text, "gold": sorted(q.gold),
                         "query_index": len(queries), "ambiguous_ids": sorted(ambiguous)}
                if raw_train is not None:
                    ready["extractive_answer_phrases"] = hints.get(q.id, [])
                entry["queries"].append(ready)
                queries.append(q.text)
            index.append(entry)
        print(f"{split}: {len(papers)} papers, {len(paragraphs)} paragraphs, {len(queries)} queries", flush=True)
        save_vectors(encoder, paragraphs, directory / "paragraph_vectors.npy")
        save_vectors(encoder, headings, directory / "heading_vectors.npy", blank=True)
        save_vectors(encoder, queries, directory / "query_vectors.npy", query=True)
        timing = {k: v - measurement_start[k] for k, v in encoder.timing().items()}
        timing["wall_seconds"] = perf_counter() - started
        timing["papers"] = len(papers)
        timing["device"] = encoder.device
        atomic_json(directory / "index.json", {
            "split": split, "manifest_sha256": digest, "model_revision": QWEN_REVISION,
            "namespace": json.loads(encoder.namespace), "papers": index,
        })
        atomic_json(output / f"encoding_{split}.json", {
            "split": split, "manifest_sha256": digest, "timing": timing,
        })
        print(f"{split} complete: {timing}", flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "prepare"))
    cli.add_argument("--data", type=Path, default=CACHE_ROOT / "qasper")
    cli.add_argument("--output", type=Path, default=ARTIFACTS)
    cli.add_argument("--prepared", type=Path, default=PREPARED)
    cli.add_argument("--split", "--splits", nargs="+", choices=("train", "validation", "test"),
                     default=("validation", "train"))
    cli.add_argument("--selection-lock", type=Path)
    cli.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    cli.add_argument("--model", type=Path, default=CACHE_ROOT / "models" / f"Qwen3-Embedding-0.6B-{QWEN_REVISION}")
    cli.add_argument("--vectors", type=Path, default=CACHE_ROOT / "rank-vectors.sqlite3")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze(args.data, args.output)
    else:
        prepare(args.data, args.output, args.prepared, args.split, args.model, args.vectors,
                args.device, args.selection_lock)


if __name__ == "__main__":
    main()
