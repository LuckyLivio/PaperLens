"""Small trainable residual heads above a frozen Qwen cosine score."""

from math import isfinite, sqrt

import torch
from torch import nn

from .features import FEATURE_NAMES, LEXICAL_FEATURES


EMBEDDING_DIMENSION = 1024


class ResidualRanker(nn.Module):
    """A scalar MLP (A) or a scalar and vector-interaction MLP (B)."""

    def __init__(self, variant="a", alpha=0.10, width=32, projection=32, dropout=0.0,
                 structure=False, residual=True):
        super().__init__()
        if variant not in ("a", "b"):
            raise ValueError("variant must be 'a' or 'b'")
        if width < 2 or projection < 1 or not isfinite(alpha) or alpha <= 0:
            raise ValueError("width, projection and alpha must be positive")
        self.variant = variant
        self.alpha = alpha
        self.residual = residual
        self.scalar_count = len(FEATURE_NAMES if structure else LEXICAL_FEATURES)
        self.register_buffer("scalar_mean", torch.zeros(self.scalar_count))
        self.register_buffer("scalar_scale", torch.ones(self.scalar_count))
        self.projection = None
        input_width = self.scalar_count
        if variant == "b":
            self.projection = nn.Linear(EMBEDDING_DIMENSION, projection, bias=False)
            input_width += 2 * projection
        self.hidden = nn.Sequential(
            nn.Linear(input_width, width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width, width // 2), nn.GELU(), nn.Dropout(dropout),
        )
        self.output = nn.Linear(width // 2, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def set_standardization(self, mean, std):
        """Copy scalar statistics fitted by the training runner from train only."""
        values = []
        for value in (mean, std):
            value = torch.as_tensor(value, dtype=self.scalar_mean.dtype, device=self.scalar_mean.device)
            if value.shape not in ((self.scalar_count,), (len(FEATURE_NAMES),)):
                raise ValueError("Expected a statistic for every scalar input")
            if not torch.isfinite(value).all():
                raise ValueError("Scalar statistics must be finite")
            values.append(value[:self.scalar_count])
        if (values[1] < 0).any():
            raise ValueError("Scalar standard deviations must be nonnegative")
        with torch.no_grad():
            self.scalar_mean.copy_(values[0])
            self.scalar_scale.copy_(values[1].clamp_min(0.001))

    def components(self, scalars, q_vectors=None, p_vectors=None):
        """Return raw Qwen cosine, bounded learned correction, and final score."""
        base = scalars[..., 0]
        model_inputs = ((scalars[..., :self.scalar_count] - self.scalar_mean) /
                        self.scalar_scale).clamp(-8.0, 8.0)
        if self.projection is not None:
            if q_vectors is None or p_vectors is None:
                raise ValueError("V2-B needs frozen question and paragraph vectors")
            # Qwen stores unit-length inputs, so rescale projection outputs to
            # keep interactions comparable to scalar features at initialization.
            scale = sqrt(EMBEDDING_DIMENSION)
            q = self.projection(q_vectors) * scale
            p = self.projection(p_vectors) * scale
            model_inputs = torch.cat((model_inputs, q * p, (q - p).abs()), dim=-1)
        raw = self.output(self.hidden(model_inputs)).squeeze(-1)
        correction = self.alpha * torch.tanh(raw)
        return base, correction, base + correction if self.residual else correction

    def forward(self, scalars, q_vectors=None, p_vectors=None):
        return self.components(scalars, q_vectors, p_vectors)[2]
