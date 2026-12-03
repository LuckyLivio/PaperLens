"""Small PyTorch ranking heads used during training and retrieval."""

import numpy as np
import torch
from torch import nn

from .features import minmax


def make_head(input_size):
    return nn.Sequential(nn.Linear(input_size, 16), nn.ReLU(),
                         nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1))


def load_head(file, input_size):
    head = make_head(input_size)
    head.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return head.eval()


def head_scores(head, features):
    width = head[0].in_features
    with torch.inference_mode():
        return head(torch.from_numpy(np.ascontiguousarray(features[:, :width]))).reshape(-1).numpy()


def method_scores(method, features, models):
    if method == "bm25":
        return features[:, 1]
    if method in {"qwen", "tfidf"}:
        return features[:, 0]
    if method == "fusion":
        return 0.5 * features[:, 1] + 0.5 * minmax(features[:, 0])
    return head_scores(models[method], features)
