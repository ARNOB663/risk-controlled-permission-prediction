"""T13 / RL1 recast: a hard prompt budget per user, with the false-allow guarantee kept.

    python -m src.experiments.t13_budget [--smoke]  -> results/budget/{results.parquet, summary.csv}

Under any Ask budget the false-allow guarantee needs only "never auto-allow above tau_hi". The best
use of a limited budget is then to auto-deny the band items least likely to be allowed, i.e. raise
tau_lo. A user's Ask share is monotone in tau_lo, so user-level CRC controls E[per-user Ask share]
<= B directly (crc.ask_budget_tau_lo). No RL is needed for single requests; the price is paid in
false denies, which we report.
Rules (each B in BUDGETS; alpha grid as the pilot, beta = 2 alpha):
    crc_user_budget@B   tau_hi = crc_user; tau_lo = max(crc_user tau_lo, ask_budget_tau_lo(B))
    firstcome_budget@B  crc_user thresholds; each user's band items are asked in questionnaire order
                        until floor(B * n_u) Asks are used, the rest are auto-denied (heuristic)
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.calib import crc
from src.eval import protocol
from src.experiments.pilot import ALPHAS
from src.models.features import LGBMScorer, LogRegScorer

warnings.filterwarnings("ignore")
OUT = Path("results/budget")
BUDGETS = (0.1, 0.2, 0.3, 0.5)
SCORERS = {"LogRegScorer": LogRegScorer, "LGBMScorer": LGBMScorer}


def rules(cal, s_cal, test, s_test, alpha):
    cb = cal.label3.isin(["allow", "deny"]).to_numpy()
    cu, cs, cy = cal.user.to_numpy()[cb], s_cal[cb], cal.y.to_numpy()[cb]
    lo = crc.fdr_threshold(cu, cs, cy, 2 * alpha, "user")
    hi = crc.fpr_threshold(cu, cs, cy, alpha, "user")
    base = crc.decide(s_test, crc.Thresholds(lo, hi))
    tb = test.label3.isin(["allow", "deny"]).to_numpy()
    tu = test.user.to_numpy()
    n_u = pd.Series(tb).groupby(tu).transform("sum").to_numpy()
    band = (base == "ask") & tb
    rank = pd.Series(band.astype(int)).groupby(tu).cumsum().to_numpy()  # test rows are in questionnaire order
    out = []
    for B in BUDGETS:
        lo_b = max(lo, crc.ask_budget_tau_lo(cu, cs, hi, B))
        out.append(dict(rule=f"crc_user_budget@{B:g}", act=crc.decide(s_test, crc.Thresholds(lo_b, hi)),
                        gamma=2 * alpha, budget=B))
        fc = base.copy()
        fc[band & (rank > np.floor(B * n_u))] = "deny"
        out.append(dict(rule=f"firstcome_budget@{B:g}", act=fc, gamma=2 * alpha, budget=B))
    return out


def summary(r):
    x = r[r.rule != "_quality"]
    k = ["dataset", "scorer", "alpha", "rule"]
    seed = x.groupby(k + ["seed"])[["fpr_user", "fdr_user", "ask_user", "ask_rate"]].mean()
    g = seed.groupby(level=k)
    out = g.mean()
    se = g.std(ddof=1) / np.sqrt(g.count())
    a = out.index.get_level_values("alpha")
    out["budget"] = x.groupby(k).budget.first() if "budget" in x else np.nan
    out["fpr_holds"] = out.fpr_user <= a + 2 * se.fpr_user
    out["budget_holds"] = out.ask_user <= out.budget + 2 * se.ask_user
    return out.reset_index().round(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = []
    for name, alphas in ALPHAS.items():
        for sn, sc in SCORERS.items():
            t = time.time()
            r = protocol.run(name, sc, sn, alphas=alphas, verbose=False, extra_rules=rules,
                             seeds=[0] if a.smoke else range(5), folds=[0] if a.smoke else range(5))
            res.append(r[r.rule.isin(["crc_user", "_quality"]) | r.rule.str.contains("budget")])
            print(f"  {name:12s} {sn:14s} {time.time() - t:.0f}s", flush=True)
            if a.smoke:
                break
    r = pd.concat(res, ignore_index=True)
    s = summary(r)
    if a.smoke:
        print(s[s.alpha == 0.10].to_string())
        return
    r.to_parquet(OUT / "results.parquet", index=False)
    s.to_csv(OUT / "summary.csv", index=False)


if __name__ == "__main__":
    main()
