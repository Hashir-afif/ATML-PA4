"""Paired bootstrap helpers shared by all tasks (percentile intervals, fixed seed)."""
from __future__ import annotations

import numpy as np


def paired_bootstrap(a, b, stat=np.mean, n: int = 10000, seed: int = 6304, ci: float = 0.95) -> dict:
    """CI for stat(b) - stat(a) over paired units (rows of a and b correspond)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    diffs = np.array([stat(b[i]) - stat(a[i]) for i in idx])
    lo, hi = np.quantile(diffs, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"estimate": float(stat(b) - stat(a)), "ci_low": float(lo), "ci_high": float(hi), "n_units": len(a),
            "resamples": n, "seed": seed}


def bootstrap_mean(x, n: int = 10000, seed: int = 6304, ci: float = 0.95) -> dict:
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"estimate": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi), "n_units": len(x)}


def paired_bootstrap_ppl(nll_a, cnt_a, nll_b, cnt_b, n: int = 10000, seed: int = 6304, ci: float = 0.95) -> dict:
    """Perplexity difference PPL_b - PPL_a, resampling whole windows and recomputing pooled NLL before exp()."""
    nll_a, cnt_a, nll_b, cnt_b = (np.asarray(v, dtype=float) for v in (nll_a, cnt_a, nll_b, cnt_b))
    assert np.array_equal(cnt_a, cnt_b), "paired windows must score identical token counts"
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(nll_a), size=(n, len(nll_a)))
    ppl = lambda s, c: np.exp(s.sum(-1) / c.sum(-1))
    diffs = ppl(nll_b[idx], cnt_b[idx]) - ppl(nll_a[idx], cnt_a[idx])
    lo, hi = np.quantile(diffs, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    est = float(np.exp(nll_b.sum() / cnt_b.sum()) - np.exp(nll_a.sum() / cnt_a.sum()))
    return {"estimate": est, "ci_low": float(lo), "ci_high": float(hi), "n_windows": len(nll_a), "resamples": n}
