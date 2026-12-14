"""S2: "no user left behind" -- individual guarantees, not just the average.

    python -m src.experiments.s2_individual   -> results/s2/{results.parquet, summary.csv, log.txt}

Question 1: under the AVERAGE guarantee (crc_user), what share of users has an own false-allow rate
            above gamma = 2 alpha?  (`tail_share` of crc_user in the pilot rules)
Question 2: the tail rule max(crc_user, tail_fpr_threshold(gamma, eps)) guarantees
            P(new user's FPR > gamma) <= eps. Does it hold, and what does it cost in Asks?

Pre-registered headline point (fixed before any S2 result): gamma = 2 alpha, eps = 10%
(protocol.crc_user_tail). The sweep below is reported as a curve around it.
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.calib import crc
from src.eval import protocol
from src.experiments.pilot import ALPHAS, SCORERS

warnings.filterwarnings("ignore")
OUT = Path("results/s2")
GAMMA_MULTS = (1.0, 2.0, 3.0)
EPSS = (0.05, 0.10, 0.20)


def sweep(cal, s_cal, test, s_test, alpha):
    cb = cal.label3.isin(["allow", "deny"]).to_numpy()
    cu, cs, cy = cal.user.to_numpy()[cb], s_cal[cb], cal.y.to_numpy()[cb]
    lo = crc.fdr_threshold(cu, cs, cy, 2 * alpha, "user")
    hi = crc.fpr_threshold(cu, cs, cy, alpha, "user")
    out = []
    for gm in GAMMA_MULTS:
        g = gm * alpha
        out.append(dict(rule="crc_user@gamma", gamma_mult=gm, eps=np.nan, act=crc.decide(s_test, crc.Thresholds(lo, hi)),
                        gamma=g))
        for e in EPSS:
            t = crc.tail_fpr_threshold(cu, cs, cy, g, e)
            out.append(dict(rule="tail_sweep", gamma_mult=gm, eps=e, gamma=g, tau_tail=t, tail_binds=bool(t > hi),
                            act=crc.decide(s_test, crc.Thresholds(lo, max(hi, t)))))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / "log.txt", "w", encoding="utf-8")
    allres = []
    for name, alphas in ALPHAS.items():
        for sc in SCORERS:
            t = time.time()
            allres.append(protocol.run(name, sc, sc.__name__, alphas=alphas, verbose=False, extra_rules=sweep))
            msg = f"{name:12s} {sc.__name__:14s} done in {time.time() - t:.0f}s"
            print(msg, flush=True)
            log.write(msg + "\n")
    res = pd.concat(allres, ignore_index=True)
    res.to_parquet(OUT / "results.parquet", index=False)
    summary(res).to_csv(OUT / "summary.csv", index=False)
    log.close()


def summary(res: pd.DataFrame) -> pd.DataFrame:
    """One row per dataset x scorer x alpha x rule x (gamma, eps). Means over 25 splits and
    seed-level SEs (each seed covers every user once, so the 25 splits are not independent)."""
    r = res[res.rule != "_quality"].copy()
    r["gamma_mult"] = r["gamma_mult"].fillna(protocol.GAMMA_MULT)
    r["eps"] = r["eps"].fillna(-1)  # -1 = no tail target
    r.loc[r.rule == "crc_user_tail", "eps"] = protocol.TAIL_EPS
    keys = ["dataset", "scorer", "alpha", "rule", "gamma_mult", "eps"]
    cols = ["tail_share", "fpr_user", "fdr_user", "ask_rate", "fpr_user_p90", "fpr_user_max"]
    per_seed = r.groupby(keys + ["seed"])[cols].mean().reset_index()
    g = per_seed.groupby(keys)
    out = g[cols].mean()
    out["tail_se"] = g["tail_share"].std(ddof=1) / np.sqrt(g["tail_share"].count())
    out["fpr_se"] = g["fpr_user"].std(ddof=1) / np.sqrt(g["fpr_user"].count())
    if "tail_binds" in r:
        out["tail_binds"] = r.assign(tail_binds=pd.to_numeric(r.tail_binds, errors="coerce")).groupby(keys)["tail_binds"].mean()
    return out.reset_index().round(5)


if __name__ == "__main__":
    main()
