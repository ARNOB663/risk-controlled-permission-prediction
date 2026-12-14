"""S6: does a guarantee calibrated on one population transfer to another, and how cheaply can it be repaired?

    python -m src.experiments.s6_shift [--smoke]  -> results/s6/{reps.parquet, summary.csv, log.txt}

Shifts (source -> target), defined a priori:
    cider   Human -> AI        CIDER's randomised mediation condition (the "agent" question)
    cider   AI -> Human
    wu_iqbal  lower -> high concern   personas of S3 (privacy importance 5 vs <= 4)
    wu_iqbal  high -> lower
    llm_chatbot lower -> high concern   (ChatGPT privacy concern above the median)
    llm_chatbot high -> lower
Per repetition, SOURCE users are split 40/30/30 into train / cal / source-test, and TARGET users into a
re-calibration pool (40%) and target-test (60%). The scorer sees only source training users plus the
first-25% history of every evaluated user (as in the main protocol): a company with source data only.
Rules (all user-level CRC unless noted; beta = 2 alpha):
    src           calibrated on source cal users                -> evaluated on source-test AND target-test
    src_naive     naive decision-level, source cal              -> target-test
    tgt_m         re-calibrated on m random target-pool users only (valid for any m by exchangeability)
    mix_m         source cal users + m target-pool users pooled (no guarantee: a mixture)
    tgt_all       the whole target pool (in-distribution reference)
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.calib import crc
from src.data.personas import HIGH, LOW, personas
from src.eval import protocol
from src.experiments.s5_sample_size import _Eval
from src.models.features import LogRegScorer

warnings.filterwarnings("ignore")
OUT = Path("results/s6")
ALPHAS = (0.05, 0.10, 0.15)
M_GRID = (5, 10, 20)


def _cider_cond(users):
    return users.set_index("user").condition


def shifts():
    p = lambda name: (lambda users: personas(name, users))
    return [("cider", "Human", "AI", _cider_cond), ("cider", "AI", "Human", _cider_cond),
            ("wu_iqbal", LOW, HIGH, p("wu_iqbal")), ("wu_iqbal", HIGH, LOW, p("wu_iqbal")),
            ("llm_chatbot", LOW, HIGH, p("llm_chatbot")), ("llm_chatbot", HIGH, LOW, p("llm_chatbot"))]


def shift_scores(dec, users, lab, src, tgt, rep):
    """Scores on binary target rows for one repetition. Returns (u, s, y, role, rng, sizes);
    role in {cal, stest, pool, ttest}. Shared with S11 (src/experiments/s11_online.py)."""
    rng = np.random.default_rng(10_000 + rep)
    users_in = dec.user.unique()
    s_users = rng.permutation([u for u in users_in if lab.get(u) == src])
    t_users = rng.permutation([u for u in users_in if lab.get(u) == tgt])
    a, b = int(0.4 * len(s_users)), int(0.7 * len(s_users))
    role = {**{u: "train" for u in s_users[:a]}, **{u: "cal" for u in s_users[a:b]},
            **{u: "stest" for u in s_users[b:]}}
    c = int(0.4 * len(t_users))
    role.update({u: "pool" for u in t_users[:c]})
    role.update({u: "ttest" for u in t_users[c:]})
    r = dec.user.map(role).to_numpy(dtype=object)
    used = pd.notna(r)
    hist = dec.is_hist.to_numpy()
    fit_rows = used & ((r == "train") | ((r != "train") & hist))
    tgt_rows = used & (r != "train") & ~hist
    assert not (fit_rows & tgt_rows).any()
    sc = LogRegScorer()
    sc.fit(dec[fit_rows], users)
    t = dec[tgt_rows].reset_index(drop=True)
    s = np.clip(np.asarray(sc.predict(t), float), 0, 1)
    bm = t.label3.isin(["allow", "deny"]).to_numpy()
    u, s, y, rr = t.user.to_numpy()[bm], s[bm], t.y.to_numpy()[bm].astype(int), r[tgt_rows][bm]
    sizes = dict(n_train=a, n_cal=b - a, n_stest=len(s_users) - b, n_pool=c, n_ttest=len(t_users) - c)
    return u, s, y, rr, rng, sizes


def one_rep(dec, users, lab, src, tgt, rep, alphas, m_grid):
    u, s, y, rr, rng, sizes = shift_scores(dec, users, lab, src, tgt, rep)
    ev = {k: _Eval(u[rr == k], s[rr == k], y[rr == k]) for k in ("stest", "ttest")}
    pool_users = np.unique(u[rr == "pool"])
    out = []

    def cal_on(mask, alpha, level="user"):
        return crc.Thresholds(crc.fdr_threshold(u[mask], s[mask], y[mask], 2 * alpha, level),
                              crc.fpr_threshold(u[mask], s[mask], y[mask], alpha, level))

    for alpha in alphas:
        th_src = cal_on(rr == "cal", alpha)
        out.append(dict(rule="src", on="source", m=0, **ev["stest"](th_src, alpha)))
        out.append(dict(rule="src", on="target", m=0, **ev["ttest"](th_src, alpha)))
        out.append(dict(rule="src_naive", on="target", m=0, **ev["ttest"](cal_on(rr == "cal", alpha, "decision"), alpha)))
        out.append(dict(rule="tgt_all", on="target", m=len(pool_users), **ev["ttest"](cal_on(rr == "pool", alpha), alpha)))
        for m in m_grid:
            pick = rng.choice(pool_users, size=min(m, len(pool_users)), replace=False)
            pm = np.isin(u, pick) & (rr == "pool")
            out.append(dict(rule="tgt_m", on="target", m=m, **ev["ttest"](cal_on(pm, alpha), alpha)))
            out.append(dict(rule="mix_m", on="target", m=m, **ev["ttest"](cal_on(pm | (rr == "cal"), alpha), alpha)))
        for o in out:
            o.setdefault("alpha", alpha)
    return [dict(o, rep=rep, **sizes) for o in out]


def run(reps, alphas=ALPHAS, m_grid=M_GRID, only=None):
    rows = []
    for name, src, tgt, labeler in shifts():
        if only and name not in only:
            continue
        dec, users, _ = protocol.load(name)
        dec = dec.assign(is_hist=protocol.history_mask(dec))
        lab = labeler(users).to_dict()
        t0 = time.time()
        for rep in reps:
            for row in one_rep(dec, users, lab, src, tgt, rep, alphas, m_grid):
                rows.append(dict(dataset=name, shift=f"{src}->{tgt}", **row))
        print(f"  {name} {src}->{tgt} ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows)


def summary(d: pd.DataFrame) -> pd.DataFrame:
    k = ["dataset", "shift", "alpha", "rule", "on", "m"]
    g = d.groupby(k)
    out = g[["fpr_user", "fdr_user", "ask_rate", "tail_share"]].mean()
    out["fpr_se"] = g.fpr_user.std(ddof=1) / np.sqrt(g.fpr_user.count())
    out["fdr_se"] = g.fdr_user.std(ddof=1) / np.sqrt(g.fdr_user.count())
    a = out.index.get_level_values("alpha")
    out["fpr_holds"] = out.fpr_user <= a + 2 * out.fpr_se
    out["fdr_holds"] = out.fdr_user <= 2 * a + 2 * out.fdr_se
    return out.reset_index().round(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        d = run(reps=range(2), alphas=(0.10,))
        print(summary(d).to_string())
        return
    d = run(reps=range(50))
    d.to_parquet(OUT / "reps.parquet", index=False)
    summary(d).to_csv(OUT / "summary.csv", index=False)


if __name__ == "__main__":
    main()
