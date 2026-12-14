"""Risk-controlled thresholds for allow / ask / deny (T4).

Decision rule for a request with score s in [0, 1] (higher = more likely allow):
    auto-allow  if s >  tau_hi
    auto-deny   if s <  tau_lo
    ask         otherwise
(if tau_lo > tau_hi the bands overlap; see `decide`).

Main risk (false allow, label-conditional = NCF-CG's FPR, Ask is a non-decision):
    for a user u with k_u >= 1 denials,  L_u(tau) = #{deny_j of u : s_j > tau} / k_u
    target:  E[ L_{new user}(tau_hi) ] <= alpha
L_u is in [0, 1], non-increasing and right-continuous in tau, so conformal risk control
(Angelopoulos et al., ICLR 2024) applies with users as the exchangeable units:
    tau_hi = inf{ tau : n/(n+1) * Rhat_n(tau) + 1/(n+1) <= alpha },  Rhat_n = mean_u L_u.

Implementation note: Rhat_n(tau) = sum_j w_j 1{s_j > tau} over deny decisions with
w_j = 1 / (n * k_u(j)). The naive decision-level version is the same with w_j = 1/N_deny and
n = N_deny. One weighted routine serves both.

False deny is the mirror image on allow decisions with auto-deny iff s < tau_lo.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

INF = np.inf


# ----------------------------------------------------------------------------- core
def _weighted_crc(scores: np.ndarray, weights: np.ndarray, n: int, alpha: float, B: float = 1.0) -> float:
    """Smallest tau with n/(n+1) * sum_j w_j 1{s_j > tau} + B/(n+1) <= alpha.

    `scores` are the scores of the loss-carrying decisions (e.g. denials), `weights` sum to 1.
    Returns +inf if even tau = max score (risk 0) fails, i.e. alpha < B/(n+1): never auto-act.
    """
    if n <= 0 or len(scores) == 0:
        return INF
    if B / (n + 1) > alpha:
        return INF
    order = np.argsort(scores, kind="stable")
    s, w = scores[order], weights[order]
    # Rhat is a step function that only changes at the scores; on [uniq[k], uniq[k+1]) it equals
    # the weight of scores strictly above uniq[k]. So the infimum is attained at a distinct score.
    uniq = np.unique(s)
    tail = np.concatenate([np.cumsum(w[::-1])[::-1], [0.0]])  # tail[i] = sum_{j>=i} w_j
    # for tau = uniq[k], risk = sum of w_j with s_j > uniq[k] = tail[ first index with s > uniq[k] ]
    right = np.searchsorted(s, uniq, side="right")
    risk = tail[right]
    bound = n / (n + 1) * risk + B / (n + 1)
    # tau = -inf has risk = 1 (sum of weights); only feasible if alpha >= 1
    if n / (n + 1) * tail[0] + B / (n + 1) <= alpha:
        return -INF
    ok = np.nonzero(bound <= alpha + 1e-12)[0]
    return float(uniq[ok[0]]) if len(ok) else INF


def _unit_weights(units: np.ndarray, level: str) -> tuple[np.ndarray, int]:
    """Weights for loss-carrying decisions: user level -> 1/(n_users * k_u); decision level -> 1/N."""
    if level == "decision":
        N = len(units)
        return np.full(N, 1.0 / max(N, 1)), N
    if level != "user":
        raise ValueError(level)
    uniq, inv, counts = np.unique(units, return_inverse=True, return_counts=True)
    n = len(uniq)
    return 1.0 / (n * counts[inv]), n


def fpr_threshold(users, s, y, alpha: float, level: str = "user") -> float:
    """tau_hi controlling false-allow risk (share of denials auto-allowed) at level alpha.
    users, s, y: arrays over binary-labelled calibration decisions (y in {0, 1})."""
    users, s, y = np.asarray(users), np.asarray(s, float), np.asarray(y)
    d = y == 0
    w, n = _unit_weights(users[d], level)
    return _weighted_crc(s[d], w, n, alpha)


def fdr_threshold(users, s, y, beta: float, level: str = "user") -> float:
    """tau_lo controlling false-deny risk (share of allows auto-denied) at level beta.
    Mirror of fpr_threshold: auto-deny iff s < tau_lo  <=>  (-s) > -tau_lo."""
    users, s, y = np.asarray(users), np.asarray(s, float), np.asarray(y)
    a = y == 1
    w, n = _unit_weights(users[a], level)
    t = _weighted_crc(-s[a], w, n, beta)
    return -t  # +inf -> -inf (never auto-deny), -inf -> +inf


def oracle_thresholds(users, s, y, alpha: float, beta: float) -> "Thresholds":
    """E1 hindsight oracle (NOT deployable): user-level thresholds whose EMPIRICAL risk on these very
    rows is <= alpha / beta, with no finite-sample terms (B = 0, n -> inf). Fitted on test users, it
    gives the fewest Asks any pair of thresholds on this score could reach at these targets."""
    users, s, y = np.asarray(users), np.asarray(s, float), np.asarray(y)
    big = 10 ** 12
    d, a = y == 0, y == 1
    wd, nd = _unit_weights(users[d], "user")
    wa, na = _unit_weights(users[a], "user")
    hi = _weighted_crc(s[d], wd, big if nd else 0, alpha, B=0.0)
    lo = -_weighted_crc(-s[a], wa, big if na else 0, beta, B=0.0)
    return Thresholds(lo, hi)


# ----------------------------------------------------------------------------- S2: per-user tail
def user_critical_thresholds(users, s, y, gamma: float) -> np.ndarray:
    """t_u = inf{tau : L_u(tau) <= gamma} for each user with >= 1 denial.

    With the user's k denial scores sorted d_1 <= ... <= d_k and m = floor(gamma * k), at most m
    denials may lie strictly above tau, so t_u = d_{k-m} (and -inf if m >= k). Then
    1{L_u(tau) > gamma} = 1{t_u > tau}: a binary, non-increasing, right-continuous loss in tau.
    """
    users, s, y = np.asarray(users), np.asarray(s, float), np.asarray(y)
    d = y == 0
    u, sd = users[d], s[d]
    if len(sd) == 0:
        return np.empty(0)
    order = np.lexsort((sd, u))            # by user, then score
    u, sd = u[order], sd[order]
    _, start, k = np.unique(u, return_index=True, return_counts=True)  # users in sorted order
    m = np.floor(gamma * k + 1e-9).astype(int)
    idx = start + np.clip(k - m - 1, 0, None)
    return np.where(m >= k, -INF, sd[idx])


def tail_fpr_threshold(users, s, y, gamma: float, eps: float) -> float:
    """S2 ("no user left behind"): tau_hi with P( L_new(tau_hi) > gamma ) <= eps.

    CRC with users as units on the binary loss 1{L_u(tau) > gamma} = 1{t_u > tau}. This is a
    conformal quantile of the users' critical thresholds; it needs eps >= 1/(n+1)."""
    t = user_critical_thresholds(users, s, y, gamma)
    n = len(t)
    return _weighted_crc(t, np.full(n, 1.0 / max(n, 1)), n, eps)


# ----------------------------------------------------------------------------- S10: noisy Ask answers
def noisy_fpr_threshold(users, s, y, alpha: float, eps: float, tau_lo: float) -> float:
    """S10: tau_hi controlling the END-TO-END false-allow rate when a user answers an Ask prompt
    wrongly with probability eps (an asked denial then leaks w.p. eps).

    Per-user loss  L'_u(tau) = #{denials: s > tau}/k + eps * #{denials: tau_lo <= s <= tau}/k,
    i.e. (1 - eps) L_u(tau) + eps * D_u for tau >= tau_lo (D_u = share not auto-denied), and L_u(tau)
    for tau < tau_lo (overlap: every denial above tau is auto-decided, an upper bound on what
    decide() leaks). L' is in [0, 1], non-increasing and right-continuous in tau, so user-level CRC
    applies unchanged and E[end-to-end leak of a new user] <= alpha. eps = 0 gives fpr_threshold."""
    users, s, y = np.asarray(users), np.asarray(s, float), np.asarray(y)
    d = y == 0
    w, n = _unit_weights(users[d], "user")
    if n == 0 or 1.0 / (n + 1) > alpha:
        return INF
    order = np.argsort(s[d], kind="stable")
    sd, w = s[d][order], w[order]
    cum = np.concatenate([[0.0], np.cumsum(w)])          # cum[i] = weight of the i smallest
    total = cum[-1]
    cand = np.unique(np.concatenate([sd, [tau_lo]] if np.isfinite(tau_lo) else [sd]))
    above = total - cum[np.searchsorted(sd, cand, side="right")]      # s > c
    below_lo = cum[np.searchsorted(sd, tau_lo, side="left")] if np.isfinite(tau_lo) else (0.0 if tau_lo < 0 else total)
    asked = np.where(cand >= tau_lo, (total - above) - below_lo, 0.0)  # tau_lo <= s <= c
    risk = above + eps * np.clip(asked, 0.0, None)
    ok = np.nonzero(n / (n + 1) * risk + 1.0 / (n + 1) <= alpha + 1e-12)[0]
    return float(cand[ok[0]]) if len(ok) else INF


def noise_feasible_tau_lo(users, s, y, alpha: float, eps: float) -> float:
    """Smallest auto-deny threshold t that makes the end-to-end target reachable at all.

    With tau_hi = +inf (never auto-allow) the end-to-end leak is eps * D_u, D_u = share of the user's
    denials with s >= t (asked, not auto-denied). CRC needs n/(n+1) * eps * mean D_u + 1/(n+1) <= alpha
    at that most conservative tau_hi; otherwise no tau_hi works. Returns t (auto-deny iff s < t);
    -inf if already feasible with no auto-deny; +inf if infeasible even when denying everything."""
    users, s, y = np.asarray(users), np.asarray(s, float), np.asarray(y)
    d = y == 0
    w, n = _unit_weights(users[d], "user")
    if n == 0 or eps == 0:  # no noise: never auto-allowing already leaks nothing
        return -INF
    if 1.0 / (n + 1) > alpha:  # cannot certify eps * D_u > 0: only denying everything leaks nothing
        return INF
    if n / (n + 1) * eps + 1.0 / (n + 1) <= alpha:
        return -INF
    tau = _weighted_crc(s[d], eps * w, n, alpha)  # smallest tau with n/(n+1)*eps*W(s > tau) + 1/(n+1) <= alpha
    return float(np.nextafter(tau, INF)) if np.isfinite(tau) else tau  # auto-deny iff s <= tau


# ----------------------------------------------------------------------------- T13: ask budget
def ask_budget_tau_lo(users, s, tau_hi: float, budget: float) -> float:
    """T13 (RL1 recast): raise the auto-deny threshold so the expected per-user Ask share <= budget.

    With tau_hi fixed (false allow still <= alpha), a user's Ask share when auto-denying s <= c is
    A_u(c) = #{items: c < s <= tau_hi} / n_u, non-increasing and right-continuous in c, so user-level
    CRC gives E[A_new] <= budget. Returns tau_lo = nextafter(c) (auto-deny iff s < tau_lo, i.e. s <= c);
    -inf if no extra denying is needed; +inf if the budget cannot be certified (deny everything
    that is not auto-allowed). users / s: ALL binary calibration rows (the items users are asked about)."""
    users, s = np.asarray(users), np.asarray(s, float)
    uniq, inv, n_u = np.unique(users, return_inverse=True, return_counts=True)
    n = len(uniq)
    if n == 0:
        return -INF
    w = 1.0 / (n * n_u[inv])
    band = s <= tau_hi
    c = _weighted_crc(s[band], w[band], n, budget)
    if c == -INF:
        return -INF  # budget already met without extra denying
    if c == INF:  # not certifiable: deny everything that is not auto-allowed (no overlap region)
        return float(np.nextafter(tau_hi, INF))
    return float(np.nextafter(c, INF))


# ----------------------------------------------------------------------------- LTT
def _hb_pvalue(rhat: np.ndarray, n: int, alpha: float) -> np.ndarray:
    """Hoeffding-Bentkus p-value for H0: R > alpha, losses in [0, 1] (Bates et al. 2021)."""
    r = np.minimum(rhat, alpha)
    with np.errstate(divide="ignore", invalid="ignore"):
        h1 = np.where(r > 0, r * np.log(r / alpha), 0.0) + np.where(
            r < 1, (1 - r) * np.log((1 - r) / (1 - alpha)), 0.0)
    p_h = np.exp(-n * h1)
    p_b = np.e * stats.binom.cdf(np.ceil(n * rhat), n, alpha)
    return np.minimum(np.minimum(p_h, p_b), 1.0)


def ltt_fpr_threshold(users, s, y, alpha: float, delta: float = 0.1) -> float:
    """Learn-then-Test, user level: P( R(tau_hi) <= alpha ) >= 1 - delta.
    Fixed-sequence testing from the strictest tau downwards; returns the smallest certified tau."""
    users, s, y = np.asarray(users), np.asarray(s, float), np.asarray(y)
    d = y == 0
    w, n = _unit_weights(users[d], "user")
    sd = s[d]
    if n == 0:
        return INF
    order = np.argsort(sd, kind="stable")
    sd, w = sd[order], w[order]
    uniq = np.unique(sd)
    tail = np.concatenate([np.cumsum(w[::-1])[::-1], [0.0]])
    risk = tail[np.searchsorted(sd, uniq, side="right")]
    p = _hb_pvalue(risk, n, alpha)
    best = INF
    for k in range(len(uniq) - 1, -1, -1):  # strict -> lax
        if p[k] <= delta:
            best = float(uniq[k])
        else:
            break
    return best


# ----------------------------------------------------------------------------- rules
@dataclass
class Thresholds:
    tau_lo: float
    tau_hi: float


def decide(s, th: Thresholds) -> np.ndarray:
    """allow / ask / deny. Overlap rule (tau_lo > tau_hi): any s in the overlap may be auto-allowed
    (it is above tau_hi) or auto-denied (below tau_lo) without breaking either guarantee; we split
    the overlap at its midpoint."""
    s = np.asarray(s, float)
    out = np.full(s.shape, "ask", dtype=object)
    lo, hi = th.tau_lo, th.tau_hi
    if lo > hi:
        m = (lo + hi) / 2 if np.isfinite(lo + hi) else 0.5
        out[s > hi] = "allow"
        out[(s < lo) & ~(s > hi)] = "deny"
        both = (s > hi) & (s < lo)
        out[both & (s < m)] = "deny"
        return out
    out[s > hi] = "allow"
    out[s < lo] = "deny"
    return out


def fixed_band(s, lo: float = 0.25, hi: float = 0.75) -> np.ndarray:
    """NCF-CG nearest-anchor rule: r >= 0.75 allow, r < 0.25 deny, else ask."""
    s = np.asarray(s, float)
    out = np.full(s.shape, "ask", dtype=object)
    out[s >= hi] = "allow"
    out[s < lo] = "deny"
    return out


def calibrate(users, s, y, alpha: float, beta: float, level: str = "user",
              groups=None) -> dict:
    """Thresholds for each group (key None = pooled). Group-conditional (Mondrian) calibration
    runs the same procedure inside each group, with that group's users as units."""
    users, s, y = np.asarray(users), np.asarray(s, float), np.asarray(y)
    out = {None: Thresholds(fdr_threshold(users, s, y, beta, level), fpr_threshold(users, s, y, alpha, level))}
    if groups is not None:
        groups = np.asarray(groups)
        for g in np.unique(groups):
            m = groups == g
            out[g] = Thresholds(fdr_threshold(users[m], s[m], y[m], beta, level),
                                fpr_threshold(users[m], s[m], y[m], alpha, level))
    return out


def robust_thresholds(users, s_hi, s_lo, y, alpha: float, beta: float, level: str = "user") -> Thresholds:
    """C7, Proposition 10 (docs/10, docs/29): thresholds valid against any test-time perturbation of the
    input picked per request (even adaptively) from a KNOWN set A that contains "no attack".
    s_hi = max over A of the score of each calibration row, s_lo = min over A.
    tau_hi is calibrated on s_hi and tau_lo on s_lo. Under any attack in A, allow => s_obs > tau_hi =>
    s_hi > tau_hi, and deny => s_obs < tau_lo => s_lo < tau_lo; both losses are monotone in the score,
    so each risk is at most that of the dominating score, which CRC controls. decide()'s overlap rule
    keeps both implications."""
    return Thresholds(fdr_threshold(users, s_lo, y, beta, level), fpr_threshold(users, s_hi, y, alpha, level))


# ----------------------------------------------------------------------------- metrics
def user_fpr(users, s, y, tau_hi: float) -> np.ndarray:
    """Per-user false-allow rate at tau_hi (users with >= 1 denial)."""
    users, s, y = np.asarray(users), np.asarray(s, float), np.asarray(y)
    d = y == 0
    uniq, inv = np.unique(users[d], return_inverse=True)
    hit = np.bincount(inv, weights=(s[d] > tau_hi).astype(float), minlength=len(uniq))
    k = np.bincount(inv, minlength=len(uniq))
    return hit / k
