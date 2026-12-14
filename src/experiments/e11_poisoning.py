"""E11: robustness of calibration to poisoned (fake) calibration users.

    python -m src.experiments.e11_poisoning  -> results/e11/{results.parquet, summary.csv}

Attack: an adversary who wants the agent to auto-allow more registers m fake users who submit R
denials each, all with score 0 (denials the scorer already blocks, so they add zero empirical
false-allow risk but dilute the risk estimate). Evaluated on the REAL test users only.
Theory (Proposition 8, docs/10): with fakes, user-level CRC picks a threshold at least as tight as
the clean rule at level alpha' = alpha (n + m + 1) / (n + 1), so the real per-user risk is at most
alpha + alpha * m / (n + 1) -- independent of R. Decision-level CRC: alpha' = alpha (N + mR + 1)/(N + 1),
which grows without bound in R: ONE fake user with many rows can switch the guarantee off.
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.calib import crc
from src.eval import protocol
from src.experiments.pilot import ALPHAS
from src.models.features import LogRegScorer
from src.models.simple import ItemMean

warnings.filterwarnings("ignore")
OUT = Path("results/e11")
MS = (1, 2, 5)
RS = (10, 100, 1000)


def rules(cal, s_cal, test, s_test, alpha):
    beta = 2 * alpha
    cb = cal.label3.isin(["allow", "deny"]).to_numpy()
    cu, cs, cy = cal.user.to_numpy()[cb].astype(str), s_cal[cb], cal.y.to_numpy()[cb]
    g = protocol.GAMMA_MULT * alpha
    n = len(np.unique(cu[cy == 0]))
    out = []
    for m in (0,) + MS:
        for R in ((0,) if m == 0 else RS):
            fu = np.repeat([f"__fake{i}" for i in range(m)], R)
            u, s, y = np.concatenate([cu, fu]), np.concatenate([cs, np.zeros(m * R)]), np.concatenate([cy, np.zeros(m * R)])
            for level in ("user", "decision"):
                th = crc.Thresholds(crc.fdr_threshold(cu, cs, cy, beta, level),  # tau_lo untouched by the attack
                                    crc.fpr_threshold(u, s, y, alpha, level))
                out.append(dict(rule=f"crc_{level}|m{m}R{R}", level=level, m=m, R=R, n_cal_deny_users=n,
                                bound_user=alpha * (1 + m / (n + 1)), act=crc.decide(s_test, th), gamma=g))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = []
    for name, alphas in ALPHAS.items():
        for sc in (ItemMean, LogRegScorer):
            t = time.time()
            r = protocol.run(name, sc, sc.__name__, alphas=alphas, verbose=False, extra_rules=rules)
            res.append(r[r.rule.str.contains(r"\|")])
            print(f"{name:12s} {sc.__name__:14s} {time.time() - t:.0f}s", flush=True)
    r = pd.concat(res, ignore_index=True)
    r.to_parquet(OUT / "results.parquet", index=False)
    s = r.groupby(["dataset", "scorer", "alpha", "level", "m", "R"])[["fpr_user", "fpr_pooled", "ask_rate", "bound_user"]].mean()
    s.round(4).to_csv(OUT / "summary.csv")


if __name__ == "__main__":
    main()
