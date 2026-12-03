"""Load the frozen model bundle for the PaperLens workbench."""

import json
import os
from pathlib import Path
import threading

from .encoders import QwenEncoder, TfidfEncoder
from .features import BM25, DocumentFeatures, FEATURE_NAMES, minmax, order
from .qasper import file_digest


CHECKPOINTS = {"paperrank": ("paperrank.pt", 6), "ablated": ("ablated.pt", 2)}


def create_encoder(meta, model_dir, embedding_dir=None, device=None, cache_file=None):
    if meta["semantic_method"] == "tfidf":
        path = model_dir / "tfidf.json.gz"
        if file_digest(path) != meta["encoder_sha256"]:
            raise ValueError("TF-IDF model hash does not match the model bundle")
        return TfidfEncoder.load(path)
    config = meta["embedding_config"]
    embedding_dir = embedding_dir or os.environ.get("PAPERLENS_QWEN_DIR") or config["model_dir"]
    cache_root = Path(os.environ.get("PAPERLENS_CACHE", model_dir / "cache"))
    return QwenEncoder(
        embedding_dir, config["revision"], cache_file or cache_root / "rank-vectors.sqlite3",
        device=device or os.environ.get("PAPERLENS_EMBEDDING_DEVICE"),
        max_tokens=config["max_tokens"], batch_size=config["batch_size"],
    )


class Ranker:
    """Expose consistent method names and evidence scores to the app."""

    def __init__(self, model_dir, embedding_dir=None, device=None):
        self.model_dir = Path(model_dir)
        self.embedding_dir = embedding_dir
        self.device = device
        self.guard = threading.RLock()
        self.meta = None
        self.encoder = None
        self.models = {}

    def _metadata(self):
        if self.meta is None:
            path = self.model_dir / "model.json"
            if not path.is_file():
                return None
            meta = json.loads(path.read_text(encoding="utf-8"))
            if tuple(meta["features"]) != FEATURE_NAMES:
                raise ValueError("The model feature schema does not match the workbench")
            self.meta = meta
        return self.meta

    def model_info(self):
        with self.guard:
            meta = self._metadata()
            if not meta:
                return {"available_methods": ["bm25"], "default_method": "bm25",
                        "semantic_method": None, "weights_sha256": None,
                        "embedding_device": None, "model_path": None, "semantic_backend": None}
            return {
                "available_methods": ["bm25", meta["semantic_method"], "fusion", "ablated", "paperrank"],
                "default_method": meta["default_method"],
                "semantic_method": meta["semantic_method"],
                "weights_sha256": meta["weights_sha256"]["paperrank"],
                "embedding_device": self.encoder.device if self.encoder else None,
                "ranking_device": "cpu",
                "model_path": str((self.model_dir / CHECKPOINTS["paperrank"][0]).resolve()),
                "semantic_backend": meta["embedding_config"]["model"] if meta["semantic_method"] == "qwen" else "TF-IDF",
                "embedding_revision": meta["embedding_config"].get("revision"),
                "weights_loaded": sorted(self.models),
            }

    def rank(self, query, paragraphs, method="paperrank", limit=10):
        if not paragraphs:
            return []
        if not query.strip():
            raise ValueError("Please provide a nonempty question")
        ids = [p.id for p in paragraphs]
        if method == "bm25":
            scores = minmax(BM25(paragraphs).score(query))
        else:
            from .model import load_head, method_scores

            with self.guard:
                meta = self._metadata()
                if not meta or method not in self.model_info()["available_methods"]:
                    raise ValueError(f"The {method} ranking method is unavailable")
                if method in CHECKPOINTS and method not in self.models:
                    filename, width = CHECKPOINTS[method]
                    path = self.model_dir / filename
                    if file_digest(path) != meta["weights_sha256"][method]:
                        raise ValueError(f"The {method} checkpoint does not match the training manifest")
                    self.models[method] = load_head(path, width)
                if self.encoder is None:
                    self.encoder = create_encoder(meta, self.model_dir, self.embedding_dir, self.device)
                features = DocumentFeatures(paragraphs, self.encoder, meta["length_stats"]).for_query(query)
                scores = method_scores(method, features, self.models)
        return [(ids[i], float(scores[i])) for i in order(ids, scores)[:limit]]
