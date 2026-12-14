"""S5: how many calibration users does a deployment need?

    python -m src.experiments.s5_sample_size [--smoke]  -> results/s5/{draws.parquet, summary.csv, fig_sample_size.*}

Design (D3, 846 users; the largest dataset). For each of 5 seeds, users are split at random into
246 train / a POOL of 400 calibration candidates / 200 test users. The scorer is fitted once per seed
(train rows + the first-25% history of pool and test users, as in the main protocol). Then, for each
calibration size n in N_GRID, R random size-n subsets of the pool are drawn; each gives thresholds,
evaluated on the same 200 test users. Pool and test users are both random draws from the same users,
so every subset is exchangeable with the test users and the guarantee applies at every n.

Recorded per draw and rule: per-user false allow / false deny on test users, Ask rate, share of test
users with own false allow > 2 alpha, and whether the upper threshold was infeasible (never auto-allow).
Rules: crc_user (ours), crc_user_tail (S2), ltt_user (delta 0.1), crc_decision (naive).
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.calib import crc
from src.eval import protocol
from src.models.features import LGBMScorer, LogRegScorer

warnings.filterwarnings("ignore")
OUT = Path("results/s5")
NAME = "llm_health"
N_TRAIN, N_POOL, N_TEST = 246, 400, 200
N_GRID = (10, 20, 30, 50, 75, 100, 150, 200, 300, 400)
ALPHAS = (0.05, 0.10)
SCORERS = {"LogRegScorer": LogRegScorer, "LGBMScorer": LGBMScorer}


class _Eval:
    """Fast per-user metrics on a fixed test set (binary rows)."""

    def __init__(self, u, s, y):
        self.s, self.y = s, y
        self.deny, self.allow = y == 0, y == 1
        self.du = np.unique(u[self.deny], return_inverse=True)[1]
        self.au = np.unique(u[self.allow], return_inverse=True)[1]
        self.kd, self.ka = np.bincount(self.du), np.bincount(self.au)

    def __call__(self, th: crc.Thresholds, alpha: float) -> dict:
        act = crc.decide(self.s, th)
        A, D = act == "allow", act == "deny"
        fpr_u = np.bincount(self.du, weights=A[self.deny]) / self.kd
        fdr_u = np.bincount(self.au, weights=D[self.allow]) / self.ka
        return dict(fpr_user=fpr_u.mean(), fdr_user=fdr_u.mean(), ask_rate=float((act == "ask").mean()),
                    tail_share=float((fpr_u > 2 * alpha + 1e-9).mean()))


def scores_for_seed(dec, users, seed, scorer_cls):
    rng = np.random.default_rng(1000 + seed)
    uu = rng.permutation(dec.user.unique())
    assert len(uu) >= N_TRAIN + N_POOL + N_TEST
    role = pd.Series("train", index=uu)
    role.iloc[N_TRAIN:N_TRAIN + N_POOL] = "pool"
    role.iloc[N_TRAIN + N_POOL:N_TRAIN + N_POOL + N_TEST] = "test"
    role.iloc[N_TRAIN + N_POOL + N_TEST:] = "unused"
    r = dec.user.map(role).to_numpy()
    hist = dec.is_hist.to_numpy()
    fit_rows = (r == "train") | (np.isin(r, ["pool", "test"]) & hist)
    tgt = np.isin(r, ["pool", "test"]) & ~hist
    assert not (fit_rows & tgt).any()
    sc = scorer_cls()
    sc.fit(dec[fit_rows], users)
    t = dec[tgt].reset_index(drop=True)
    s = np.clip(np.asarray(sc.predict(t), float), 0, 1)
    b = t.label3.isin(["allow", "deny"]).to_numpy()
    rt = r[tgt]
    return (t.user.to_numpy()[b], s[b], t.y.to_numpy()[b].astype(int), rt[b])


def run(seeds, draws, scorers, n_grid):
    dec, users, _ = protocol.load(NAME)
    dec = dec.assign(is_hist=protocol.history_mask(dec))
    rows = []
    for sname in scorers:
        for seed in seeds:
            t0 = time.time()
            u, s, y, r = scores_for_seed(dec, users, seed, SCORERS[sname])
            te = r == "test"
            ev = _Eval(u[te], s[te], y[te])
            pu, ps, py = u[r == "pool"], s[r == "pool"], y[r == "pool"]
            pool_users = np.unique(pu)
            idx_by_user = pd.Series(np.arange(len(pu))).groupby(pu).apply(lambda x: x.to_numpy()).to_dict()
            rng = np.random.default_rng(seed)
            for n in n_grid:
                for dr in range(draws):
                    pick = rng.choice(pool_users, size=min(n, len(pool_users)), replace=False)
                    ix = np.concatenate([idx_by_user[k] for k in pick])
                    cu, cs, cy = pu[ix], ps[ix], py[ix]
                    for alpha in ALPHAS:
                        beta = 2 * alpha
                        lo = crc.fdr_threshold(cu, cs, cy, beta, "user")
                        hi = crc.fpr_threshold(cu, cs, cy, alpha, "user")
                        ths = {"crc_user": crc.Thresholds(lo, hi),
                               "crc_user_tail": crc.Thresholds(lo, max(hi, crc.tail_fpr_threshold(cu, cs, cy, 2 * alpha, 0.10))),
                               "ltt_user": crc.Thresholds(lo, crc.ltt_fpr_threshold(cu, cs, cy, alpha, 0.1)),
                               "crc_decision": crc.Thresholds(crc.fdr_threshold(cu, cs, cy, beta, "decision"),
                                                              crc.fpr_threshold(cu, cs, cy, alpha, "decision"))}
                        for rule, th in ths.items():
                            rows.append(dict(scorer=sname, seed=seed, n_cal=n, draw=dr, alpha=alpha, rule=rule,
                                             infeasible=bool(np.isinf(th.tau_hi) and th.tau_hi > 0), **ev(th, alpha)))
            print(f"  {sname} seed={seed} ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows)


def summary(d: pd.DataFrame) -> pd.DataFrame:
    k = ["scorer", "alpha", "rule", "n_cal"]
    g = d.groupby(k)
    out = g.agg(fpr_mean=("fpr_user", "mean"), fpr_sd=("fpr_user", "std"),
                fpr_p90=("fpr_user", lambda x: x.quantile(0.9)), fdr_mean=("fdr_user", "mean"),
                ask_mean=("ask_rate", "mean"), tail_mean=("tail_share", "mean"),
                infeasible=("infeasible", "mean"))
    out["p_fpr_gt_alpha"] = (d.fpr_user > d.alpha).groupby([d[c] for c in k]).mean()
    seed_means = d.groupby(k + ["seed"]).fpr_user.mean().groupby(k)
    out["fpr_se"] = seed_means.std(ddof=1) / np.sqrt(seed_means.count())
    out["holds"] = out.fpr_mean <= out.index.get_level_values("alpha") + 2 * out.fpr_se
    return out.reset_index().round(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--plot", action="store_true", help="only redraw the figure from draws.parquet")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.plot:
        plot()
        return
    if a.smoke:
        d = run(seeds=[0], draws=5, scorers=["LogRegScorer"], n_grid=(10, 100))
        print(summary(d).to_string())
        return
    d = run(seeds=range(5), draws=200, scorers=list(SCORERS), n_grid=N_GRID)
    d.to_parquet(OUT / "draws.parquet", index=False)
    summary(d).to_csv(OUT / "summary.csv", index=False)
    plot(d)



def plot(d: pd.DataFrame | None = None):
    """2 x 2: rows alpha in {5, 10}%; left = realised per-user false allow (mean, 10-90% band over
    draws), right = Ask rate. Logistic regression."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.experiments.plots import INK, INK2, SERIES, _style
    if d is None:
        d = pd.read_parquet(OUT / "draws.parquet")
    d = d[d.scorer == "LogRegScorer"]
    rules = [("crc_user", "Ours (CRC, in expectation)", SERIES[0]),
             ("ltt_user", "Ours (LTT, w.p. 0.9)", SERIES[2]),
             ("crc_user_tail", "Ours + per-user tail (S2)", SERIES[3]),
             ("crc_decision", "Naive per-decision", SERIES[1])]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), constrained_layout=True)
    for row, alpha in enumerate(ALPHAS):
        x = d[d.alpha == alpha]
        for rule, lab, col in rules:
            g = x[x.rule == rule].groupby("n_cal")
            q = g.fpr_user.quantile([0.1, 0.9]).unstack()
            m = g.fpr_user.mean()
            ax = axes[row, 0]
            ax.fill_between(q.index, 100 * q[0.1], 100 * q[0.9], color=col, alpha=0.15, lw=0)
            ax.plot(m.index, 100 * m, "-o", color=col, lw=2, ms=4, label=lab)
            axes[row, 1].plot(m.index, 100 * g.ask_rate.mean(), "-o", color=col, lw=2, ms=4, label=lab)
        axes[row, 0].axhline(100 * alpha, color=INK2, lw=1, ls="--")
        axes[row, 0].text(10, 100 * alpha, f" α = {alpha:.0%}", va="bottom", fontsize=8, color=INK2)
        for j, yl in enumerate(["Per-user false allow on test users (%)", "Ask rate (%)"]):
            ax = axes[row, j]
            _style(ax)
            ax.set_xscale("log")
            ax.set_xticks(N_GRID)
            ax.set_xticklabels([str(n) for n in N_GRID])
            ax.set_ylabel(yl, fontsize=8, color=INK2)
            ax.set_title(f"α = {alpha:.0%}: " + ("realised risk (mean, 10–90% of deployments)" if j == 0 else "burden"),
                         fontsize=9, color=INK, loc="left")
            if row == 1:
                ax.set_xlabel("Calibration users (D3)", fontsize=8, color=INK2)
        axes[row, 1].set_ylim(0, 100)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_sample_size.{ext}", dpi=200)
    print("wrote", OUT / "fig_sample_size.png")


if __name__ == "__main__":
    main()
