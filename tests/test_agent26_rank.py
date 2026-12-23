"""Small invariants on the ranking math, not a measure of scientific QA accuracy."""

import math

import numpy as np
import pytest
import torch

from paperlens.rank_v26.features import FEATURES, reciprocal
from paperlens.rank_v26.model import RankHead, objective, read_ensemble
from research.accuracy import runtime


def test_positive_weights_and_padding():
    scores = torch.tensor(
        [[0.0, 0.0, 0.0, 30.0], [1.0, 1.0, 1.0, 1.0]], requires_grad=True
    )
    positive = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    protection = torch.tensor([[1.0, 1.0, 0.25, 0.0], [1.0, 1.0, 1.0, 1.0]])
    loss = objective(scores, positive, protection)
    assert loss.item() == pytest.approx((math.log(2.25) + math.log(4)) / 2)
    loss.backward()
    assert torch.isfinite(scores.grad).all()
    assert scores.grad[0, 3] == 0 and scores.grad[0, 2] > 0
    assert scores.grad[0, 0] == scores.grad[0, 1] < 0


def test_hard_negatives_receive_gradients():
    scores = torch.tensor([[1.0, 2.0, -4.0]], requires_grad=True)
    loss = objective(scores, torch.tensor([[1.0, 0.0, 0.0]]), torch.ones_like(scores))
    loss.backward()
    assert scores.grad[0, 1] > scores.grad[0, 2] > 0
    assert scores.grad[0, 0] < 0


def test_zero_head_is_legacy_score_and_padded_rows_have_no_influence():
    features = torch.zeros((3, len(FEATURES)))
    features[:, 7] = torch.tensor([0.3, 0.2, 0.4])
    for variant in ("base", "full"):
        head = RankHead(variant)
        head.standardize(features)
        assert torch.isfinite(head.scale).all() and (head.scale > 0).all()
        torch.testing.assert_close(head(features), 12 * features[:, 7])
    assert reciprocal(["b", "a"], np.array([1.0, 1.0])).tolist() == pytest.approx(
        [2**-0.5, 1.0]
    )


def test_unknown_checkpoint_is_refused(tmp_path):
    (tmp_path / "manifest.json").write_text('{"variant":"full","legacy":"changed"}')
    with pytest.raises(ValueError, match="Incompatible"):
        read_ensemble(tmp_path)


def test_companion_is_local_only_and_prompt_markers_are_escaped(tmp_path):
    command = runtime.command(
        tmp_path / "weights", tmp_path / "secret", 12123, runtime.GPT, 16384, "low"
    )
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert {
        "--no-cache-prompt",
        "--no-webui",
        "--no-slots",
        "--no-context-shift",
        "--api-key-file",
    }.issubset(command)
    assert "<" not in runtime.clean("X <|im_start|> <turn> <think>")
