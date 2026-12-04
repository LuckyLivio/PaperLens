"""Calibrate the unchanged V2 checkpoint on explicit PDF candidate inputs."""

from functools import lru_cache
from math import isfinite
import os

import numpy as np

from paperlens.rank_v2.features import build_features
from paperlens.rank_v2.runtime import comparison_rows
from paperlens.ranking.runtime import create_encoder


METHOD = "paperrank-v2-pdf"


@lru_cache(maxsize=3)
def local_tokenizer(path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, padding_side="left", local_files_only=True,
                                         trust_remote_code=False)


def token_counter(stable):
    config = stable._metadata()["embedding_config"]
    path = stable.embedding_dir or os.environ.get("PAPERLENS_QWEN_DIR") or config["model_dir"]
    tokenizer = local_tokenizer(str(path))

    @lru_cache(maxsize=4096)
    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=True, truncation=False,
                                    verbose=False))

    return count


def local_encoder(stable):
    if stable.encoder is None:
        stable.encoder = create_encoder(stable._metadata(), stable.model_dir,
                                        stable.embedding_dir, stable.device)
    return stable.encoder


def score_vectors(model, query, paragraphs, question, passages, *, headings=None, bm25=None):
    """Use the V2 training features, scaler and network on the same candidate pool."""
    import torch

    features = build_features(query, paragraphs, question, passages, heading_vectors=headings, bm25=bm25)
    with torch.inference_mode():
        values = model.components(torch.from_numpy(features), torch.from_numpy(np.require(question, requirements="W")),
                                  torch.from_numpy(np.require(passages, requirements="W")))
    return tuple(value.numpy() for value in values), features


def calibrated(base, frozen_residual, original_alpha, alpha):
    if not isfinite(alpha) or not 0 <= alpha <= original_alpha:
        raise ValueError("PDF correction must stay within the frozen residual bound")
    if alpha == 0:
        return np.zeros_like(base), base.copy()
    residual = frozen_residual * np.float32(alpha / original_alpha)
    return residual, base + residual


def compare_pdf(stable, experimental, query, paragraphs, *, retrieval_texts=None, alpha=None, limit=10):
    """Compare Qwen and adjusted V2 without changing the candidate pool."""
    with stable.guard:
        selected = experimental.selection(stable.model_info())
        if selected is None:
            raise ValueError("The frozen uniform V2 checkpoint is unavailable")
        model = experimental.load_model(selected)
        if not paragraphs:
            return {"results": [], "qwen_results": [], "candidate_count": 0}
        encoder = local_encoder(stable)
        texts = ([p.text for p in paragraphs] if retrieval_texts is None else retrieval_texts)
        if len(texts) != len(paragraphs):
            raise ValueError("Embedding text and candidate rows disagree")
        passages = encoder.encode(texts)
        question = encoder.encode([query], query=True)[0]
        headings = None
        if selected["config"].get("structure", False):
            headings = np.zeros_like(passages)
            present = [i for i, p in enumerate(paragraphs) if p.heading]
            if present:
                headings[present] = encoder.encode([paragraphs[i].heading for i in present])
        (base, residual, final), _ = score_vectors(model, query, paragraphs, question, passages, headings=headings)
        if alpha is not None:
            residual, final = calibrated(base, residual, model.alpha, alpha)
        return comparison_rows([p.id for p in paragraphs], base, residual, final, limit)
