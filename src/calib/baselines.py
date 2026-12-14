"""S4: standard abstention baselines a reviewer will expect. All are DECISION-level (they treat
calibration decisions as i.i.d.), take the same scores s = P(allow) and return allow / ask / deny.

sgr               Selective classification with guaranteed risk (Geifman & El-Yaniv, NeurIPS 2017,
                  Alg. 1). Confidence |s - 0.5|, prediction s > 0.5; binary search for the lowest
                  confidence cut whose Clopper-Pearson bound on the selective error is < r* w.p. 1-delta
                  (Bonferroni over the log2(m) steps). Controls ERROR among auto-decisions, not false allow.
chow_isotonic     "Just calibrate": isotonic P(allow | s) fitted on calibration rows, then the Chow /
                  Bayes rule with ask cost = alpha * false-allow cost = beta * false-deny cost:
                  allow iff P(deny) <= alpha, deny iff P(allow) <= beta. No guarantee.
conformal_sets    Split conformal prediction sets with the LAC score 1 - p(y) (KnowNo, Ren et al. 2023):
                  marginal coverage 1 - eps; act only if the set is a single label, else ask.
mondrian_sets     Label-conditional (Mondrian) conformal: coverage 1 - alpha on denials and 1 - beta on
                  allows; same set -> action map.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from src.calib.crc import INF


def _sets_to_actions(allow_in: np.ndarray, deny_in: np.ndarray) -> np.ndarray:
    out = np.full(allow_in.shape, "ask", dtype=object)
    out[allow_in & ~deny_in] = "allow"
    out[deny_in & ~allow_in] = "deny"
    return out


def _conformal_quantile(scores: np.ndarray, eps: float) -> float:
    """ceil((n+1)(1-eps))-th smallest score; +inf if that exceeds n (set always contains the label)."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - eps)))
    if n == 0 or k > n:
        return INF
    return float(np.sort(scores)[k - 1])


def conformal_sets(s_cal, y_cal, s_test, eps: float) -> np.ndarray:
    s_cal, y_cal, s_test = np.asarray(s_cal, float), np.asarray(y_cal), np.asarray(s_test, float)
    score = np.where(y_cal == 1, 1 - s_cal, s_cal)  # 1 - p(true label)
    q = _conformal_quantile(score, eps)
    return _sets_to_actions(1 - s_test <= q, s_test <= q)


def mondrian_sets(s_cal, y_cal, s_test, alpha: float, beta: float) -> np.ndarray:
    s_cal, y_cal, s_test = np.asarray(s_cal, float), np.asarray(y_cal), np.asarray(s_test, float)
    q_deny = _conformal_quantile(s_cal[y_cal == 0], alpha)       # score of a denial = 1 - (1 - s) = s
    q_allow = _conformal_quantile(1 - s_cal[y_cal == 1], beta)   # score of an allow = 1 - s
    return _sets_to_actions(1 - s_test <= q_allow, s_test <= q_deny)


def chow_isotonic(s_cal, y_cal, s_test, alpha: float, beta: float) -> np.ndarray:
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(np.asarray(s_cal, float), np.asarray(y_cal, float))
    p = iso.predict(np.asarray(s_test, float))
    out = np.full(p.shape, "ask", dtype=object)
    out[1 - p <= alpha] = "allow"
    out[(p <= beta) & (out != "allow")] = "deny"
    return out


def _cp_upper(errors: int, n: int, delta: float) -> float:
    """One-sided Clopper-Pearson upper bound on a binomial rate (B* in Geifman & El-Yaniv)."""
    if n == 0:
        return 1.0
    if errors >= n:
        return 1.0
    return float(stats.beta.ppf(1 - delta, errors + 1, n - errors))


def sgr_threshold(s_cal, y_cal, r_star: float, delta: float = 0.1) -> float:
    """Confidence cut theta (auto-decide iff |s - 0.5| >= theta); +inf if no cut is certified."""
    s_cal, y_cal = np.asarray(s_cal, float), np.asarray(y_cal)
    kappa = np.abs(s_cal - 0.5)
    err = ((s_cal > 0.5).astype(int) != y_cal).astype(int)
    order = np.argsort(kappa, kind="stable")
    kappa, err = kappa[order], err[order]
    m = len(kappa)
    if m == 0:
        return INF
    steps = int(np.ceil(np.log2(m))) or 1
    d = delta / steps
    lo, hi = 0, m - 1  # indices into sorted kappa; theta = kappa[z]
    best = INF
    for _ in range(steps):
        z = (lo + hi) // 2
        theta = kappa[z]
        sel = kappa >= theta
        b = _cp_upper(int(err[sel].sum()), int(sel.sum()), d)
        if b < r_star:
            best = min(best, theta)
            hi = z
        else:
            lo = z + 1
        if lo > hi:
            break
    return best


def sgr(s_cal, y_cal, s_test, r_star: float, delta: float = 0.1) -> np.ndarray:
    theta = sgr_threshold(s_cal, y_cal, r_star, delta)
    s_test = np.asarray(s_test, float)
    out = np.where(s_test > 0.5, "allow", "deny").astype(object)
    out[~(np.abs(s_test - 0.5) >= theta)] = "ask"
    return out
