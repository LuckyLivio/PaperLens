"""Load the selected local V2 checkpoint and return both rankings from one query."""

from hashlib import sha256
import io
import json
from pathlib import Path
import re

import numpy as np

from paperlens.ranking.features import order
from paperlens.ranking.runtime import create_encoder


METHOD = "paperrank-v2"
UNIFORM_METHOD = "paperrank-v2-uniform"


class ExperimentalRanker:
    def __init__(self, directory, filename="selected.json"):
        self.directory = Path(directory)
        self.manifest = self.directory / filename
        self.loaded_key = None
        self.model = None

    def selection(self, stable_info):
        if stable_info.get("semantic_method") != "qwen":
            return None
        if not self.manifest.is_file():
            return None
        selected = json.loads(self.manifest.read_text(encoding="utf-8"))
        filename = selected["checkpoint"]
        if Path(filename).name != filename or not filename.endswith(".pt"):
            raise ValueError("V2 checkpoint must be a local filename")
        if not (self.directory / filename).is_file():
            raise ValueError("V2 checkpoint is missing")
        if not re.fullmatch(r"[0-9a-f]{64}", selected["sha256"]):
            raise ValueError("V2 checkpoint hash is invalid")
        if selected["embedding_revision"] != stable_info["embedding_revision"]:
            raise ValueError("V2 checkpoint and workbench use different Qwen revisions")
        if selected["candidate_policy"] != "same-paper/full":
            raise ValueError("V2 candidate policy does not match the workbench")
        if selected["config"].get("variant") not in {"a", "b"} or not selected["config"].get("residual", True):
            raise ValueError("V2 requires a residual-ranking checkpoint")
        return selected

    def model_info(self, stable_info):
        selected = self.selection(stable_info)
        if selected is None:
            return None
        config = selected["config"]
        return {
            "experimental": True,
            "variant": config["variant"],
            "alpha": config["alpha"],
            "structure": config.get("structure", False),
            "candidate_policy": selected["candidate_policy"],
            "embedding_revision": selected["embedding_revision"],
            "weights_sha256": selected["sha256"],
            "weights_loaded": self.loaded_key == self.load_key(selected),
        }

    @staticmethod
    def load_key(selected):
        return selected["sha256"], json.dumps(selected["config"], sort_keys=True)

    def load_model(self, selected):
        import torch

        from .model import ResidualRanker

        key = self.load_key(selected)
        if key != self.loaded_key:
            checkpoint = (self.directory / selected["checkpoint"]).read_bytes()
            if sha256(checkpoint).hexdigest() != selected["sha256"]:
                raise ValueError("V2 checkpoint does not match its manifest")
            model = ResidualRanker(**selected["config"])
            model.load_state_dict(torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True))
            self.model = model.eval()
            self.loaded_key = key
        return self.model

    def compare(self, stable, query, paragraphs, limit):
        import torch

        from .features import build_features

        with stable.guard:
            selected = self.selection(stable.model_info())
            if selected is None:
                raise ValueError("The experimental V2 checkpoint is unavailable")
            model = self.load_model(selected)
            if not paragraphs:
                return {"results": [], "qwen_results": [], "candidate_count": 0}
            if stable.encoder is None:
                stable.encoder = create_encoder(stable._metadata(), stable.model_dir, stable.embedding_dir, stable.device)
            encoder = stable.encoder
            passages = encoder.encode([paragraph.text for paragraph in paragraphs])
            question = encoder.encode([query], query=True)[0]
            headings = None
            if selected["config"].get("structure", False):
                headings = np.zeros_like(passages)
                present = [i for i, paragraph in enumerate(paragraphs) if paragraph.heading]
                if present:
                    headings[present] = encoder.encode([paragraphs[i].heading for i in present])
            features = build_features(query, paragraphs, question, passages, heading_vectors=headings)
            with torch.inference_mode():
                base, correction, score = model.components(
                    torch.from_numpy(features), torch.from_numpy(question), torch.from_numpy(passages),
                )
                return comparison_rows([paragraph.id for paragraph in paragraphs], base, correction, score, limit)


def comparison_rows(ids, base, correction, score, limit):
    qwen_order = order(ids, base)
    v2_order = order(ids, score)
    qwen_ranks = {i: rank for rank, i in enumerate(qwen_order, start=1)}
    v2_ranks = {i: rank for rank, i in enumerate(v2_order, start=1)}

    def rows(indices, scores):
        return [
            {
                "paragraph_id": ids[i],
                "score": float(scores[i]),
                "comparison": {
                    "qwen_rank": qwen_ranks[i], "v2_rank": v2_ranks[i],
                    "qwen_cosine": float(base[i]), "residual": float(correction[i]),
                },
            }
            for i in indices[:limit]
        ]

    return {
        "results": rows(v2_order, score),
        "qwen_results": rows(qwen_order, base),
        "candidate_count": len(ids),
    }
