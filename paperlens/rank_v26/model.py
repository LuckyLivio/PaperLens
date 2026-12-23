"""A small trainable ranking head and checked local ensemble loader."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import torch
from safetensors.torch import load
from torch import nn

from .features import BASE, FEATURES, LEGACY

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / ".local/agent26/rank"
SEEDS = (2601, 2602, 2603)
VARIANTS = {"base": len(BASE), "full": len(FEATURES)}


class RankHead(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.width = VARIANTS[variant]
        self.register_buffer("center", torch.zeros(self.width))
        self.register_buffer("scale", torch.ones(self.width))
        self.layers = nn.Sequential(
            nn.Linear(self.width, 32),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(16, 1, bias=False),
        )
        nn.init.zeros_(self.layers[-1].weight)

    def forward(self, features):
        x = (features[..., : self.width] - self.center) / self.scale
        return features[..., 7] * 12 + self.layers(x.clamp(-6.0, 6.0)).squeeze(-1)

    @torch.no_grad()
    def standardize(self, train):
        x = train[:, : self.width]
        self.center.copy_(x.mean(dim=0))
        self.scale.copy_(x.std(dim=0, unbiased=False).clamp_min(0.001))


def objective(logits, positive, weight):
    """Mean over gold, then over questions. Zero weight padding does not compete."""
    competing = logits + weight.log()
    normalized = torch.logsumexp(competing, -1)
    gold = (logits * positive).sum(-1) / positive.sum(-1)
    return (normalized - gold).mean()


def read_ensemble(folder):
    path = Path(folder)
    cfg = json.loads((path / "manifest.json").read_text("utf8"))
    variant = cfg["variant"]
    if (
        cfg["legacy"] != LEGACY
        or tuple(cfg["features"]) != FEATURES[: VARIANTS[variant]]
        or tuple(x["seed"] for x in cfg["members"]) != SEEDS
    ):
        raise ValueError("Incompatible ranking ensemble")
    ensemble = []
    for member in cfg["members"]:
        data = (path / f"{member['seed']}.safetensors").read_bytes()
        if hashlib.sha256(data).hexdigest() != member["sha256"]:
            raise ValueError("Damaged ranking weights")
        head = RankHead(variant)
        head.load_state_dict(load(data), strict=True)
        if (
            not all(torch.isfinite(x).all() for x in head.state_dict().values())
            or (head.scale <= 0).any()
        ):
            raise ValueError("Invalid ranking weights")
        ensemble.append(head.eval())
    return tuple(ensemble)


@lru_cache(maxsize=2)
def load_heads(variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown ranking variant")
    return read_ensemble(MODELS / variant)


@torch.inference_mode()
def predict(features, heads):
    x = torch.as_tensor(features, dtype=torch.float32)
    return torch.stack([head(x) for head in heads]).mean(0).numpy()
