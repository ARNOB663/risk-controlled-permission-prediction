"""S7 statistics: cluster bootstrap over users, one-sided bootstrap p-values, Holm, paired tests.

Unit of resampling = user. Each user's rate is first averaged over seeds (each seed evaluates every
user exactly once), so the bootstrap reflects which users we happened to have, not split reuse.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def user_rates(pu: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Per-user rates averaged over seeds. pu: per_user_counts rows with columns keys + [seed, user,
    k_deny, fa, k_allow, fd, n_bin, ask_bin]. Returns keys + user + fpr, fdr, ask (NaN if undefined)."""
    g = pu.groupby(keys + ["seed", "user"], sort=False, observed=True)[["k_deny", "fa", "k_allow", "fd", "n_bin", "ask_bin"]].sum()
    r = pd.DataFrame({"fpr": g.fa / g.k_deny.where(g.k_deny > 0),
                      "fdr": g.fd / g.k_allow.where(g.k_allow > 0),
                      "ask": g.ask_bin / g.n_bin.where(g.n_bin > 0)})
    return r.groupby(level=keys + ["user"], sort=False, observed=True).mean().reset_index()


def bootstrap_means(x: np.ndarray, B: int = 2000, seed: int = 0) -> np.ndarray:
    """Means of B resamples (with replacement) of the finite values in x."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.full(B, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    return x[idx].mean(axis=1)


def boot_ci(x, B: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    b = bootstrap_means(x, B, seed)
    return float(np.quantile(b, (1 - level) / 2)), float(np.quantile(b, 1 - (1 - level) / 2))


def boot_p_greater(x, target: float, B: int = 2000, seed: int = 0) -> float:
    """One-sided p for H0: mean <= target vs H1: mean > target: (1 + #{mean*_b <= target}) / (B + 1)."""
    b = bootstrap_means(x, B, seed)
    return float((1 + np.sum(b <= target)) / (B + 1))


def holm(p) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, (m - i) * p[j])
        adj[j] = min(1.0, running)
    return adj


def paired_wilcoxon(a, b, alternative: str = "greater") -> tuple[float, float, int]:
    """Paired Wilcoxon signed-rank on per-user values a - b (users with both values finite).
    Returns (mean difference, p, n)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    d = a[m] - b[m]
    if len(d) == 0 or np.all(d == 0):
        return float(np.mean(d)) if len(d) else np.nan, 1.0, int(len(d))
    return float(d.mean()), float(stats.wilcoxon(d, alternative=alternative, zero_method="wilcox").pvalue), int(len(d))
