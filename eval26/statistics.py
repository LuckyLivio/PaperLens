"""Paired estimands on counts. Resample entire topic groups to preserve within-topic dependence."""

from __future__ import annotations

from math import comb

import numpy as np

BOOTSTRAP_SEED = 260623
SAMPLES = 10000


def exact_sign(wins, losses):
    n = wins + losses
    return min(
        1.0, 2 * sum(comb(n, j) for j in range(1 + min(wins, losses))) / (1 << n)
    )


def ci(draws):
    finite = draws[np.isfinite(draws)]
    return (
        [float(v) for v in np.percentile(finite, [2.5, 97.5])] if len(finite) else None
    )


def fraction(counts):
    den = counts[..., 1]
    return np.divide(
        counts[..., 0],
        den,
        out=np.full_like(den, np.nan, dtype=np.float64),
        where=den > 0,
    )


def harmonic(counts):
    """Counts are [precision hits, all predictions, recall hits, all references]."""
    tp, total, hit, gold = counts.T
    denom = tp * gold + total * hit
    return np.divide(
        2 * tp * hit,
        denom,
        out=np.where((gold > 0) & (total > 0), 0.0, np.nan),
        where=denom > 0,
    )


def paired(groups, a, b, *, fn=fraction, exact=False):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if not len(groups) or a.shape != b.shape or len(a) != len(groups) or a.ndim != 2:
        raise ValueError("Paired rows expected")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid data")
    keys, indices = np.unique(np.asarray(groups), return_inverse=True)
    k = len(keys)
    ca = np.zeros((k, a.shape[1]))
    cb = np.zeros_like(ca)
    np.add.at(ca, indices, a)
    np.add.at(cb, indices, b)
    totals = np.stack([ca.sum(0), cb.sum(0)])
    av, bv = fn(totals)
    if not np.isfinite([av, bv]).all():
        return {"groups": k, "counts": totals.tolist(), "difference": None}
    weights = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
        k, np.full(k, 1.0 / k), size=SAMPLES
    )
    sa, sb = fn(weights @ ca), fn(weights @ cb)
    valid = np.isfinite(sa) & np.isfinite(sb)
    out = {
        "groups": k,
        "n": len(a),
        "counts": totals.tolist(),
        "a": float(av),
        "b": float(bv),
        "difference": float(bv - av),
        "ci_a": ci(sa),
        "ci_b": ci(sb),
        "ci_diff": ci(sb - sa),
        "valid_resamples": int(valid.sum()),
    }
    if fn == fraction and np.all(a[:, 1] == b[:, 1]):
        wins = int(np.sum(b[:, 0] > a[:, 0] + 1e-12))
        losses = int(np.sum(b[:, 0] + 1e-12 < a[:, 0]))
        out.update(
            wins=wins,
            losses=losses,
            ties=len(a) - wins - losses,
            p_sign=exact_sign(wins, losses),
        )
    if exact:
        if k > 20:
            raise ValueError("Exact paired swaps require at most 20 clusters")
        extreme = possible = 0
        for start in range(0, 1 << k, 8192):
            bits = np.arange(start, min(start + 8192, 1 << k))[:, None]
            swap = ((bits >> np.arange(k)) & 1) @ (cb - ca)
            d = fn(totals[1] - swap) - fn(totals[0] + swap)
            possible += int(np.isfinite(d).sum())
            extreme += int((np.abs(d) >= abs(bv - av) - 1e-12).sum())
        out.update(valid_swaps=possible, p_cluster=extreme / possible)
    return out
