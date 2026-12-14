"""T11 / C9: the "ask me" answers as ground truth, and consent-aware calibration.

    python -m src.experiments.t11_askme [--smoke]  -> results/askme/{results.parquet, summary.csv}

Datasets with an ask label: D1 ("yes/no, but ask me next time"), D3 (Neutral), D4 (41-59).
Consent loss of a user with m >= 1 ask-labelled items: share of them AUTO-ALLOWED. It is monotone in
tau_hi, so user-level CRC controls it exactly like false allow (ask rows play the role of denials):
    crc_user_consent@k   tau_hi = max(tau_fpr(alpha), tau_consent(kappa)),  kappa = k * alpha
guarantees E[false allow] <= alpha AND E[consent violation] <= kappa per new user.
All standard rules are also reported on the C9 metrics (per-user auto-allow on ask-me items, auto-
decide on ask-me items, D1 leak on "No, but ask me").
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
OUT = Path("results/askme")
DATASETS = ("wu_iqbal", "llm_health", "llm_chatbot")
KAPPA_MULT = (1.0, 2.0)
SCORERS = {"LogRegScorer": LogRegScorer, "LGBMScorer": LGBMScorer}


def consent_threshold(cal, s_cal, kappa):
    a = (cal.label3 == "ask").to_numpy()
    # ask rows act as "denials": the loss is the share of them auto-allowed
    return crc.fpr_threshold(cal.user.to_numpy()[a], s_cal[a], np.zeros(a.sum()), kappa, "user")


def rules(cal, s_cal, test, s_test, alpha):
    beta = 2 * alpha
    cb = cal.label3.isin(["allow", "deny"]).to_numpy()
    cu, cs, cy = cal.user.to_numpy()[cb], s_cal[cb], cal.y.to_numpy()[cb]
    lo = crc.fdr_threshold(cu, cs, cy, beta, "user")
    hi = crc.fpr_threshold(cu, cs, cy, alpha, "user")
    out = []
    for km in KAPPA_MULT:
        tc = consent_threshold(cal, s_cal, km * alpha)
        out.append(dict(rule=f"crc_user_consent@{km:g}", act=crc.decide(s_test, crc.Thresholds(lo, max(hi, tc))),
                        gamma=2 * alpha, kappa=km * alpha, consent_binds=bool(tc > hi)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = []
    for name in DATASETS:
        for sn, sc in SCORERS.items():
            t = time.time()
            res.append(protocol.run(name, sc, sn, alphas=ALPHAS[name], verbose=False, extra_rules=rules,
                                    seeds=[0] if a.smoke else range(5), folds=[0] if a.smoke else range(5)))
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


def summary(r):
    x = r[r.rule != "_quality"]
    cols = ["fpr_user", "fdr_user", "ask_rate", "ask_rate_all", "autoallow_on_ask_user", "autodecide_on_ask_user",
            "autoallow_on_ask", "leak_on_ask_no"]
    cols = [c for c in cols if c in x]
    k = ["dataset", "scorer", "alpha", "rule"]
    seed = x.groupby(k + ["seed"])[cols].mean()
    g = seed.groupby(level=k)
    out = g.mean()
    se = g.std(ddof=1) / np.sqrt(g.count())
    kap = x.groupby(k).kappa.first() if "kappa" in x else None
    if kap is not None:
        out["kappa"] = kap
        out["consent_holds"] = out.autoallow_on_ask_user <= out.kappa + 2 * se.autoallow_on_ask_user
    a = out.index.get_level_values("alpha")
    out["fpr_holds"] = out.fpr_user <= a + 2 * se.fpr_user
    return out.reset_index().round(5)


if __name__ == "__main__":
    main()
