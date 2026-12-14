"""S10: what if users answer Ask prompts wrongly?

    python -m src.experiments.s10_noisy_ask [--smoke]  -> results/s10/{results.parquet, summary.csv}

A user answers an Ask wrongly with probability eps (an asked denial then leaks, an asked allow is
then refused). The expected end-to-end per-user false-allow rate of any rule is
    e2e_u = (auto-allowed denials + eps * asked denials) / denials,
so a rule that controls only auto-allow leaks up to alpha + eps * (share of denials asked).
Rules, each evaluated at true eps in EPS:
    fixed_band, crc_decision, crc_user           noise-unaware
    crc_user_noisy                               noise-aware CRC with the true eps (crc.noisy_fpr_threshold)
    crc_user_noisy_hat10                         noise-aware with a fixed guess eps_hat = 10% (misspecified)
    crc_user_noisy_joint                         noise-aware + tau_lo raised to the feasibility floor when
                                                 eps * (asked denials) alone would exceed alpha (costs false denies)
    crc_user_noisy_split, crc_user_noisy_joint_split
                                                 the same with tau_lo chosen on a random half of the calibration
                                                 users and tau_hi on the other half (docs/38 §4: the end-to-end
                                                 loss depends on tau_lo, so tau_lo must not depend on the users
                                                 tau_hi is calibrated on)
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
OUT = Path("results/s10")
EPS = (0.0, 0.05, 0.10, 0.20)
SCORERS = {"LogRegScorer": LogRegScorer, "LGBMScorer": LGBMScorer}
HALF_RNG = np.random.default_rng(20261209)  # label-independent split of calibration users into halves


def rules(cal, s_cal, test, s_test, alpha):
    beta = 2 * alpha
    cb = cal.label3.isin(["allow", "deny"]).to_numpy()
    cu, cs, cy = cal.user.to_numpy()[cb], s_cal[cb], cal.y.to_numpy()[cb]
    lo = crc.fdr_threshold(cu, cs, cy, beta, "user")
    base = {"fixed_band": crc.fixed_band(s_test),
            "crc_decision": crc.decide(s_test, crc.Thresholds(crc.fdr_threshold(cu, cs, cy, beta, "decision"),
                                                              crc.fpr_threshold(cu, cs, cy, alpha, "decision"))),
            "crc_user": crc.decide(s_test, crc.Thresholds(lo, crc.fpr_threshold(cu, cs, cy, alpha, "user")))}
    hat = crc.decide(s_test, crc.Thresholds(lo, crc.noisy_fpr_threshold(cu, cs, cy, alpha, 0.10, lo)))
    uu = np.unique(cu)
    ha = np.isin(cu, uu[HALF_RNG.permutation(len(uu))[: len(uu) // 2]])  # half A -> tau_lo, half B -> tau_hi
    lo_a = crc.fdr_threshold(cu[ha], cs[ha], cy[ha], beta, "user")
    out = []
    for e in EPS:
        for r, act in base.items():
            out.append(dict(rule=r, act=act, gamma=2 * alpha, eps_noise=e))
        aware = crc.decide(s_test, crc.Thresholds(lo, crc.noisy_fpr_threshold(cu, cs, cy, alpha, e, lo)))
        out.append(dict(rule="crc_user_noisy", act=aware, gamma=2 * alpha, eps_noise=e))
        lo2 = max(lo, crc.noise_feasible_tau_lo(cu, cs, cy, alpha, e))
        joint = crc.decide(s_test, crc.Thresholds(lo2, crc.noisy_fpr_threshold(cu, cs, cy, alpha, e, lo2)))
        out.append(dict(rule="crc_user_noisy_joint", act=joint, gamma=2 * alpha, eps_noise=e, lo_raised=bool(lo2 > lo)))
        out.append(dict(rule="crc_user_noisy_hat10", act=hat, gamma=2 * alpha, eps_noise=e))
        b = ~ha
        split = crc.decide(s_test, crc.Thresholds(lo_a, crc.noisy_fpr_threshold(cu[b], cs[b], cy[b], alpha, e, lo_a)))
        out.append(dict(rule="crc_user_noisy_split", act=split, gamma=2 * alpha, eps_noise=e))
        lo2a = max(lo_a, crc.noise_feasible_tau_lo(cu[ha], cs[ha], cy[ha], alpha, e))
        js = crc.decide(s_test, crc.Thresholds(lo2a, crc.noisy_fpr_threshold(cu[b], cs[b], cy[b], alpha, e, lo2a)))
        out.append(dict(rule="crc_user_noisy_joint_split", act=js, gamma=2 * alpha, eps_noise=e, lo_raised=bool(lo2a > lo_a)))
    return out


def summary(r: pd.DataFrame) -> pd.DataFrame:
    x = r[r.rule != "_quality"].dropna(subset=["eps_noise"])
    k = ["dataset", "scorer", "alpha", "eps_noise", "rule"]
    seed = x.groupby(k + ["seed"])[["e2e_fpr_user", "fpr_user", "e2e_fdr_user", "fdr_user", "ask_rate"]].mean()
    g = seed.groupby(level=k)
    out = g.mean()
    se = g.std(ddof=1) / np.sqrt(g.count())
    a = out.index.get_level_values("alpha")
    out["e2e_holds"] = out.e2e_fpr_user <= a + 2 * se.e2e_fpr_user
    return out.reset_index().round(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(OUT), help="results/s10_split for the docs/38 re-run (keeps the original)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = []
    for name, alphas in ALPHAS.items():
        for sn, sc in SCORERS.items():
            t = time.time()
            r = protocol.run(name, sc, sn, alphas=alphas, verbose=False, extra_rules=rules,
                             seeds=[0] if a.smoke else range(5), folds=[0] if a.smoke else range(5))
            res.append(r[r.eps_noise.notna()] if "eps_noise" in r else r)
            print(f"  {name:12s} {sn:14s} {time.time() - t:.0f}s", flush=True)
            if a.smoke:
                break
    r = pd.concat(res, ignore_index=True)
    s = summary(r)
    if a.smoke:
        print(s[s.alpha == 0.10].to_string())
        return
    r.to_parquet(out / "results.parquet", index=False)
    s.to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    main()
