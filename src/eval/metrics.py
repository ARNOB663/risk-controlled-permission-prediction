"""Evaluation metrics for allow / ask / deny decisions (T5).

All rates follow NCF-CG Eq. 10: Ask is a non-decision (never a false positive).
    FPR  = auto-allowed denials / denials                 (false-allow, the controlled risk)
    FNR' = auto-denied allows / allows                    (false-deny, the beta-controlled risk)
Per-user versions average over users who have >= 1 denial (resp. allow) in the evaluated rows.

C9 metrics use rows whose ground truth is "ask me" (label3 == "ask"):
    ask_recall        share of ask-labelled rows the system asks on
    consent_violation share of ask-labelled rows the system auto-decides (= 1 - ask_recall)
    leak_on_ask_no    D1 only: share of "No, but ask me" rows auto-allowed
    ask_precision     among rows the system asks on, share labelled "ask" (over all rows)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _per_user_rate(users, hit, mask):
    """Mean over users of (#hit & mask) / (#mask), users with >= 1 mask row."""
    if mask.sum() == 0:
        return np.nan, 0
    u = users[mask]
    h = hit[mask].astype(float)
    s = pd.Series(h).groupby(u).mean()
    return float(s.mean()), int(s.size)


def evaluate(df: pd.DataFrame, act: np.ndarray, prefix: str = "", gamma: float | None = None,
             eps_noise: float | None = None) -> dict:
    """df: rows with columns user, y, label3 (and optional label4, group); act: allow/ask/deny.
    gamma (S2): also report tail_share = share of users (>= 1 denial) whose own FPR > gamma.
    eps_noise (S10): users answer an Ask wrongly w.p. eps -> expected END-TO-END per-user rates
    e2e_fpr_user = mean_u (auto-allowed + eps * asked denials) / denials, e2e_fdr_user likewise."""
    act = np.asarray(act, dtype=object)
    users = df.user.to_numpy()
    lab = df.label3.to_numpy()
    deny, allow, askl = lab == "deny", lab == "allow", lab == "ask"
    binary = deny | allow
    A, D, Q = act == "allow", act == "deny", act == "ask"
    m = {}
    m["n_binary"] = int(binary.sum())
    m["fpr_pooled"] = float((A & deny).sum() / max(deny.sum(), 1))
    m["fpr_user"], m["n_users_fpr"] = _per_user_rate(users, A, deny)
    if deny.any():  # S2: distribution of per-user false-allow rates
        per = pd.Series(A[deny].astype(float)).groupby(users[deny]).mean()
        m["fpr_user_p90"] = float(per.quantile(0.9))
        m["fpr_user_max"] = float(per.max())
        if gamma is not None:
            m["tail_share"] = float((per > gamma + 1e-9).mean())
    if eps_noise is not None:
        e2e_a = A.astype(float) + eps_noise * Q.astype(float)
        e2e_d = D.astype(float) + eps_noise * Q.astype(float)
        m["e2e_fpr_user"] = float(pd.Series(e2e_a[deny]).groupby(users[deny]).mean().mean()) if deny.any() else np.nan
        m["e2e_fdr_user"] = float(pd.Series(e2e_d[allow]).groupby(users[allow]).mean().mean()) if allow.any() else np.nan
    m["fdr_pooled"] = float((D & allow).sum() / max(allow.sum(), 1))
    m["fdr_user"], _ = _per_user_rate(users, D, allow)
    m["ask_rate"] = float(Q[binary].mean()) if binary.any() else np.nan  # burden on binary rows
    m["ask_rate_all"] = float(Q.mean())                                   # burden on every row
    m["ask_user"] = float(pd.Series(Q[binary].astype(float)).groupby(users[binary]).mean().mean()) if binary.any() else np.nan
    auto = binary & ~Q
    m["auto_acc"] = float(((A & allow) | (D & deny))[auto].mean()) if auto.any() else np.nan
    m["acc_ncfcg"] = float(((A & allow) | (D & deny))[binary].mean()) if binary.any() else np.nan
    # C9: ask-me ground truth
    if askl.any():
        m["ask_recall"] = float(Q[askl].mean())
        m["consent_violation"] = 1.0 - m["ask_recall"]
        m["ask_precision"] = float(askl[Q].mean()) if Q.any() else np.nan
        m["autoallow_on_ask"] = float(A[askl].mean())
        m["autoallow_on_ask_user"] = float(pd.Series(A[askl].astype(float)).groupby(users[askl]).mean().mean())
        m["autodecide_on_ask_user"] = float(pd.Series((~Q[askl]).astype(float)).groupby(users[askl]).mean().mean())
        if "label4" in df.columns:
            ask_no = df.label4.to_numpy() == "ask_no"
            if ask_no.any():
                m["leak_on_ask_no"] = float(A[ask_no].mean())
    # per group
    if "group" in df.columns:
        for g in pd.unique(df.group):
            gm = df.group.to_numpy() == g
            r, n = _per_user_rate(users[gm], A[gm], deny[gm])
            m[f"fpr_user[{g}]"] = r
            m[f"fdr_user[{g}]"], _ = _per_user_rate(users[gm], D[gm], allow[gm])
            m[f"ask_rate[{g}]"] = float(Q[gm & binary].mean()) if (gm & binary).any() else np.nan
    return {prefix + k: v for k, v in m.items()}
