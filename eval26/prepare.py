"""CPU-only preparation on the immutable QASPER training and validation splits."""

from __future__ import annotations

import json
from collections import Counter
from time import perf_counter

import numpy as np
import torch

from paperlens.rank_v2.data import ARTIFACTS, MANIFEST, Corpus
from paperlens.rank_v2.mining import MiningDocument
from paperlens.rank_v2.runtime import ExperimentalRanker
from paperlens.rank_v26.features import FEATURES, LEGACY, Paper

from .ledger import LOCAL, OUT, ROOT, experiment, pack, sha

MANIFEST_SHA = "3b88a92aaf944f6072409d497bdedb6e6520f483febf3b5dc5aa3b1e9ffd8148"
SPLITS = ("train", "validation")
CACHE = LOCAL / "features"
INFO = OUT / "training_inputs.json"


def original():
    scorer = ExperimentalRanker(ARTIFACTS / "models", "challenger.json")
    selected = json.loads(scorer.manifest.read_text("utf-8"))
    if selected["sha256"] != LEGACY:
        raise ValueError("Unexpected V2-B")
    return scorer.load_model(selected)


def stage(split, corpus, legacy):
    start = perf_counter()
    extra = Counter()
    ends = [0]
    matrices = []
    golds = []
    protections = []
    groups = []
    for i, paper in enumerate(corpus.papers):
        vectors, _ = corpus.vectors(paper)
        doc = Paper(paper.paragraphs, vectors)
        if split == "train":
            miner = MiningDocument(paper.paragraphs)
        for query in paper.queries:
            matrix = doc.matrix(
                query["text"], corpus.query_vectors[query["query_index"]], legacy
            )
            gold = set(query["gold"])
            positive = np.array([pid in gold for pid in doc.ids])
            if not len(gold) or positive.sum() != len(gold):
                raise ValueError("Missing evidence")
            protected = np.ones(len(doc.ids), np.float32)
            if split == "train":
                eligible = miner.negative_candidates(
                    query, set(np.flatnonzero(positive)), extra
                )
                protected = positive.astype(np.float32)
                for index, (weight, _) in eligible.items():
                    protected[index] = weight
                extra["negative_pairs"] += len(eligible)
                extra["no_negatives"] += int(not eligible)
            matrices.append(matrix)
            ends.append(ends[-1] + len(matrix))
            golds.append(positive)
            protections.append(protected)
            groups.append((paper.paper_id, query["id"], doc.ids))
        if (i + 1) % 100 == 0:
            print(
                split,
                i + 1,
                len(matrices),
                round(perf_counter() - start, 2),
                flush=True,
            )
    data = CACHE / (split + ".npz")
    keys = CACHE / (split + ".json")
    joined = np.concatenate(golds)
    valid_weight = np.concatenate(protections)
    with data.open("xb") as out:
        np.savez(
            out,
            x=np.vstack(matrices),
            ends=np.array(ends, dtype=np.int64),
            positive=joined,
            protection=valid_weight,
        )
    with keys.open("x", encoding="utf-8", newline="\n") as f:
        f.write(pack(groups) + "\n")
    return {
        "id": split,
        "papers": len(corpus.papers),
        "queries": len(groups),
        "paragraphs": len(corpus.paragraph_vectors),
        "pairs": len(joined),
        "gold": int(joined.sum()),
        "protections": extra,
        "seconds": round(perf_counter() - start, 4),
        "features_sha256": sha(data),
        "ids_sha256": sha(keys),
        "source": {
            file: sha(ARTIFACTS / split / file)
            for file in ("index.json", "paragraph_vectors.npy", "query_vectors.npy")
        },
    }


def main():
    torch.set_num_threads(1)
    if sha(ARTIFACTS / MANIFEST) != MANIFEST_SHA:
        raise ValueError("Data changed")
    config = {
        "data": MANIFEST_SHA,
        "legacy": LEGACY,
        "features": list(FEATURES),
        "device": "cpu",
        "code": {
            rel: sha(ROOT / rel)
            for rel in (
                "paperlens/rank_v26/features.py",
                "paperlens/rank_v2/mining.py",
                "eval26/prepare.py",
            )
        },
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    with experiment("26-T00", SPLITS, config) as (_, save):
        corpora = {s: Corpus(ARTIFACTS, s, MANIFEST_SHA) for s in SPLITS}
        seen = set()
        for split, data in corpora.items():
            keys = {p.paper_id for p in data.papers}
            if keys & seen:
                raise ValueError("Split overlap")
            seen.update(keys)
        legacy = original()
        rows = {}
        for split in SPLITS:
            rows[split] = stage(split, corpora[split], legacy)
            save(rows[split])
        with INFO.open("x", encoding="utf8", newline="\n") as file:
            file.write(json.dumps(config | {"inputs": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
