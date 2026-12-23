"""Train the listwise PaperRank heads and select by validation only."""

from __future__ import annotations

import os

if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save_file

from paperlens.rank_v26.features import FEATURES, LEGACY
from paperlens.rank_v26.model import (
    MODELS,
    SEEDS,
    VARIANTS,
    RankHead,
    objective,
    predict,
    read_ensemble,
)
from research import strong_runtime as rt

from .ledger import OUT, ROOT, event, experiment, pack, sha
from .prepare import CACHE, INFO, MANIFEST_SHA

TAGS = {"base": "26-T01", "full": "26-T02"}
BATCH = 48
PARAMS = {
    "lr": 0.003,
    "weight_decay": 0.01,
    "epochs": 36,
    "patience": 6,
    "delta": 0.0001,
    "clip": 2.0,
    "seeds": list(SEEDS),
    "optimizer": "AdamW",
    "loss": "listwise_protected_v1",
}


class Data:
    def __init__(self, split):
        info = json.loads(INFO.read_bytes())
        if (
            info["data"] != MANIFEST_SHA
            or info["legacy"] != LEGACY
            or tuple(info["features"]) != FEATURES
        ):
            raise ValueError("Unexpected corpus")
        target = info["inputs"][split]
        features = CACHE / f"{split}.npz"
        keys = CACHE / f"{split}.json"
        if (
            sha(features) != target["features_sha256"]
            or sha(keys) != target["ids_sha256"]
        ):
            raise ValueError("Unexpected tensors")
        self.keys = json.loads(keys.read_bytes())
        with np.load(features, allow_pickle=False) as z:
            self.x = z["x"]
            self.y = z["positive"]
            self.w = z["protection"]
            ends = z["ends"]
        self.starts = ends[:-1]
        self.lengths = np.diff(ends)
        self.n = len(self.keys)
        self.max_len = int(self.lengths.max())
        self.valid = np.arange(self.max_len)[None, :] < self.lengths[:, None]
        # ID order followed by stable score sort gives deterministic tie breaking.
        self.indices = np.zeros_like(self.valid, dtype=np.int64)
        for i, (_, _, ids) in enumerate(self.keys):
            assert len(ids) == self.lengths[i]
            self.indices[i, : len(ids)] = self.starts[i] + np.argsort(
                ids, kind="stable"
            )
        self.truth = self.y[self.indices] & self.valid
        if (self.truth.sum(1) == 0).any() or not np.all(self.w[self.y] == 1):
            raise ValueError("Invalid gold")

    def report(self, score, per_query=False):
        if not np.isfinite(score).all() or len(score) != len(self.x):
            raise ValueError("Invalid result vector")
        scores = np.where(self.valid, score[self.indices], -np.inf)
        rank = np.argsort(-scores, axis=1, kind="stable")
        gold = np.take_along_axis(self.truth, rank, 1)
        size = gold.sum(1)
        rr = 1 / (1 + gold.argmax(1))
        discount = 1 / np.log2(np.arange(2, 12))
        dcg = (gold[:, :10] * discount).sum(1)
        ideal = np.cumsum(discount)[np.minimum(10, size) - 1]
        stats = {"mrr": rr, "ndcg10": dcg / ideal}
        stats.update({f"recall{k}": gold[:, :k].sum(1) / size for k in (1, 5, 10, 20)})
        stats["selection"] = (stats["recall5"] + stats["ndcg10"]) / 2
        result = {k: float(v.mean()) for k, v in stats.items()}
        if per_query:
            return result, [
                {
                    "paper": pid,
                    "query": q,
                    "gold_ranks": (np.flatnonzero(gold[j]) + 1).tolist(),
                    **{k: float(v[j]) for k, v in stats.items()},
                }
                for j, (pid, q, _) in enumerate(self.keys)
            ]
        return result

    def rrf(self):
        rrf = np.zeros(len(self.x), dtype=np.float64)
        for s in self.x[:, :2].T:
            ranked = np.argsort(
                -np.where(self.valid, s[self.indices], -np.inf), axis=1, kind="stable"
            )
            rev = np.argsort(ranked, axis=1)
            rrf[self.indices[self.valid]] += 1 / (61 + rev[self.valid])
        return rrf

    def baselines(self):
        return {
            "bm25": self.x[:, 1],
            "cosine": self.x[:, 0],
            "v2b": self.x[:, 7],
            "rrf": self.rrf(),
        }


class Batches:
    def __init__(self, train, valid):
        self.x = torch.from_numpy(train.x).cuda()
        self.y = torch.from_numpy(train.truth).cuda().float()
        self.w = torch.from_numpy(train.w[train.indices] * train.valid).cuda()
        self.indices = torch.from_numpy(train.indices).cuda()
        self.sizes = train.lengths
        self.valid = torch.from_numpy(valid.x).cuda()
        self.n = train.n

    def batch(self, pick):
        width = int(self.sizes[pick].max())
        selected = torch.from_numpy(pick).cuda()
        return (
            self.x[self.indices[selected, :width]],
            self.y[selected, :width],
            self.w[selected, :width],
        )


def fit(variant, seed, batches, validation, directory, batch):
    start = perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    head = RankHead(variant).cuda()
    head.standardize(batches.x)
    optim = torch.optim.AdamW(
        head.parameters(), lr=PARAMS["lr"], weight_decay=PARAMS["weight_decay"]
    )
    history = []
    best = -float("inf")
    best_state = None
    epoch_best = 0
    first = None
    for epoch in range(1, PARAMS["epochs"] + 1):
        head.train()
        permutation = rng.permutation(batches.n)
        total = torch.zeros((), device="cuda")
        for cursor in range(0, batches.n, batch):
            idx = permutation[cursor : cursor + batch]
            x, y, w = batches.batch(idx)
            optim.zero_grad(set_to_none=True)
            loss = objective(head(x), y, w)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                head.parameters(), PARAMS["clip"], error_if_nonfinite=True
            )
            optim.step()
            if first is None:
                first = {
                    "loss": loss.item(),
                    "gradient_norm": norm.item(),
                    "output_delta_norm": head.layers[-1].weight.norm().item(),
                }
                if first["gradient_norm"] <= 0 or first["output_delta_norm"] <= 0:
                    raise RuntimeError("No parameter update")
            total += loss.detach() * len(idx)
        with torch.inference_mode():
            val = validation.report(head.eval()(batches.valid).cpu().numpy())
        current = val["selection"]
        history.append({"epoch": epoch, "train_loss": total.item() / batches.n, **val})
        if current > best + PARAMS["delta"]:
            best = current
            best_state = {
                k: v.detach().cpu().clone() for k, v in head.state_dict().items()
            }
            epoch_best = epoch
        print(
            variant,
            seed,
            epoch,
            round(history[-1]["train_loss"], 5),
            round(current, 5),
            flush=True,
        )
        if epoch - epoch_best >= PARAMS["patience"]:
            break
    path = directory / f"{seed}.safetensors"
    if path.exists():
        raise FileExistsError(path)
    save_file(best_state, path)
    return {
        "id": str(seed),
        "seed": seed,
        "parameters": sum(p.numel() for p in head.parameters()),
        "first_update": first,
        "curve": history,
        "selected_epoch": epoch_best,
        "validation": history[epoch_best - 1],
        "sha256": sha(path),
        "seconds": round(perf_counter() - start, 4),
        "peak_torch_bytes": torch.cuda.max_memory_allocated(),
        "device_MiB": rt.vram()[0],
    }


def save_report(path, record):
    with path.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(record, indent=2, allow_nan=False) + "\n")


def train(variant, tag, batch):
    if not torch.cuda.is_available():
        raise RuntimeError("This run requires CUDA")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    directory = MODELS / variant
    directory.mkdir(parents=True, exist_ok=False)
    config = {
        **PARAMS,
        "batch": batch,
        "variant": variant,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "features": list(FEATURES[: VARIANTS[variant]]),
        "legacy": LEGACY,
        "inputs": sha(INFO),
        "protocol": sha(ROOT / "eval26/TRAINING.md"),
        "objective": sha(ROOT / "paperlens/rank_v26/model.py"),
    }
    with experiment(tag, [str(x) for x in SEEDS], config) as (_, save):
        train_set = Data("train")
        validation = Data("validation")
        b = Batches(train_set, validation)
        fixed = {k: validation.report(s) for k, s in validation.baselines().items()}
        # Also guards against data or feature drift relative to the frozen legacy head.
        if abs(fixed["v2b"]["mrr"] - 0.543625378976267) > 1e-5:
            raise ValueError("V2-B baseline did not reproduce")
        members = []
        for seed in SEEDS:
            row = fit(variant, seed, b, validation, directory, batch)
            save(row)
            members.append({k: v for k, v in row.items() if k != "curve"})
        manifest = {**config, "members": members, "baselines": fixed}
        save_report(directory / "manifest.json", manifest)
        models = read_ensemble(directory)
        scores = predict(validation.x, models)
        stats, results = validation.report(scores, True)
        manifest["ensemble"] = stats
        save_report(OUT / f"{tag}-validation.json", manifest)
        import gzip

        with (OUT / f"{tag}-ranks.jsonl.gz").open("xb") as f:
            f.write(
                gzip.compress(
                    ("\n".join(pack(r) for r in results) + "\n").encode(), mtime=0
                )
            )
        print(json.dumps(fixed | {variant: stats}, indent=2))
        event(
            tag,
            "validation",
            n=len(results),
            ensemble=stats,
            controls=fixed,
            manifest=sha(directory / "manifest.json"),
        )


def select():
    results = {
        key: json.loads((OUT / f"{tag}-validation.json").read_bytes())
        for key, tag in TAGS.items()
    }
    best = max(results, key=lambda x: results[x]["ensemble"]["selection"])
    stats = results[best]["ensemble"]
    v2 = results[best]["baselines"]["v2b"]
    candidate = (
        best
        if stats["selection"] > v2["selection"] and stats["mrr"] >= v2["mrr"] - 0.01
        else "v2b"
    )
    summary = {
        "best": best,
        "candidate": candidate,
        "control": v2,
        "validation": {k: r["ensemble"] for k, r in results.items()},
        "manifests": {k: sha(MODELS / k / "manifest.json") for k in TAGS},
    }
    save_report(OUT / "ranking_selection.json", summary)
    event("26-T03", "selection", **summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=[*VARIANTS, "select"])
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--tag")
    args = parser.parse_args()
    if args.variant == "select":
        select()
    else:
        train(args.variant, args.tag or TAGS[args.variant], args.batch)
