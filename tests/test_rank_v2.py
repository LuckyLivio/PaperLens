"""Synthetic invariants for feature parity and the learned residual score."""

import numpy as np
import pytest
import torch
from torch.nn.functional import softplus

from paperlens.ranking.features import DocumentFeatures, Paragraph
from paperlens.rank_v2.features import FEATURE_NAMES, build_features, from_v1_features
from paperlens.rank_v2.model import EMBEDDING_DIMENSION, ResidualRanker


def test_scalar_features_are_v1_compatible_and_ties_use_id():
    paragraphs = [
        Paragraph("p2", "evidence corpus", ("Scope",), "s1"),
        Paragraph("p1", "a corpus with text only", ("Scope",), "s1"),
        Paragraph("p3", "an unrelated passage", (), "s2"),
    ]
    texts = {p.text: vec for p, vec in zip(paragraphs, [[0.5, 0.0], [0.5, 0.0], [0.1, -0.3]])}
    texts["Scope"] = [0.9, 0.1]
    texts["evidence corpus unseen"] = [1.0, 0.0]

    class FixtureEncoder:
        def encode(self, items, query=False):
            return np.asarray([texts[item] for item in items], dtype=np.float32)

    query = "evidence corpus unseen"
    encoder = FixtureEncoder()
    v1 = DocumentFeatures(paragraphs, encoder, {"mean": 1.0, "std": 1.0}).for_query(query)
    embedding = encoder.encode([p.text for p in paragraphs])
    heading = np.array([[0.9, 0.1], [0.9, 0.1], [100.0, 0.0]], dtype=np.float32)
    features = build_features(query, paragraphs, encoder.encode([query]), embedding, heading_vectors=heading)
    np.testing.assert_allclose(features, from_v1_features(query, paragraphs, v1), atol=1e-7)
    assert features.dtype == np.float32 and features.shape == (3, len(FEATURE_NAMES))
    np.testing.assert_array_equal(features[:, 4], [0.5, 0.0, 1.0])
    np.testing.assert_allclose(features[:, 5], [0.0, 0.0, 0.4])
    assert features[0, 2] == pytest.approx(2 / 3)
    assert 0 < features[1, 6] < features[0, 6] < 1  # the unseen term remains in the denominator
    assert features[2, 7] == 0


@pytest.mark.parametrize("variant", ["a", "b"])
def test_initialization_preserves_cosine_and_scaler_round_trip(variant):
    features = torch.linspace(-0.5, 0.6, 30).reshape(3, 10)
    generator = torch.Generator().manual_seed(17)
    q = torch.randn(EMBEDDING_DIMENSION, generator=generator)
    p = torch.randn(3, EMBEDDING_DIMENSION, generator=generator)
    model = ResidualRanker(variant, width=32, structure=True, dropout=0.15)
    model.set_standardization(torch.linspace(0.0, 0.5, 10), torch.zeros(10))
    assert model.scalar_scale.min().item() == pytest.approx(0.001)
    model.eval()
    base, correction, final = model.components(features, q, p)
    assert torch.equal(base, features[:, 0])
    assert torch.count_nonzero(correction) == 0
    assert torch.equal(final, base)
    clone = ResidualRanker(variant, width=32, structure=True, dropout=0.15).eval()
    clone.load_state_dict(model.state_dict())
    assert torch.equal(clone.scalar_mean, model.scalar_mean)
    assert torch.equal(clone(features, q, p), final)


def test_semantic_projection_learns_with_bounded_residual_and_no_skip_ablation():
    generator = torch.Generator().manual_seed(17)
    features = torch.rand(4, len(FEATURE_NAMES), generator=generator)
    q = torch.nn.functional.normalize(torch.rand(4, EMBEDDING_DIMENSION, generator=generator), dim=-1)
    p = torch.nn.functional.normalize(torch.rand(4, EMBEDDING_DIMENSION, generator=generator), dim=-1)
    model = ResidualRanker("b", alpha=0.08, dropout=0.1)
    before = model.projection.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(3):
        final = model(features, q, p)
        loss = softplus((final[2:] - final[:2]) / 0.06).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert not torch.equal(before, model.projection.weight)
    assert model.projection.weight.grad.abs().sum() > 0
    model.eval()
    base, correction, final = model.components(features, q, p)
    assert correction.abs().max() <= model.alpha and torch.count_nonzero(correction) > 0
    ablated = ResidualRanker("b", alpha=0.08, dropout=0.1, residual=False).eval()
    ablated.load_state_dict(model.state_dict())
    assert torch.equal(ablated(features, q, p), correction)
    assert torch.equal(final, base + correction)
    assert sum(p.numel() for p in model.parameters()) < 100_000
