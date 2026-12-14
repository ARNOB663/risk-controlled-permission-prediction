"""S3: fairness across privacy personas.

    python -m src.experiments.s3_personas   -> results/s3/{results.parquet, summary.csv, log.txt}

Personas come from users' own attitude answers (src/data/personas.py, fixed a priori).
Rules, all evaluated PER PERSONA (fpr_user[persona], fdr_user[persona], ask_rate[persona]):
    fixed_band@p      NCF-CG band
    crc_decision@p    naive per-decision CRC, pooled
    crc_user@p        ours, one pooled threshold pair
    crc_user_persona  ours, thresholds calibrated inside each persona (users as units)
Pre-registered hypothesis (docs/08): one pooled threshold under-protects the most privacy-concerned
users; persona-conditional calibration meets alpha (and beta) in every persona.
Because personas are disjoint user groups, the persona rule also bounds the pooled per-user rate:
E[L] = sum_g P(g) E[L | g] <= alpha.
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.calib import crc
from src.data.personas import HIGH, LOW, personas
from src.eval import protocol
from src.experiments.pilot import ALPHAS, SCORERS

warnings.filterwarnings("ignore")
OUT = Path("results/s3")


def make_rules(pmap: pd.Series):
    def rules(cal, s_cal, test, s_test, alpha):
        beta = 2 * alpha
        cb = cal.label3.isin(["allow", "deny"]).to_numpy()
        cu, cs, cy = cal.user.to_numpy()[cb], s_cal[cb], cal.y.to_numpy()[cb]
        cp = pd.Series(cu).map(pmap).to_numpy()
        tp = test.user.map(pmap).to_numpy()
        assert not pd.isna(cp).any() and not pd.isna(tp).any(), "user without persona"
        g = protocol.GAMMA_MULT * alpha
        pooled = {lv: crc.Thresholds(crc.fdr_threshold(cu, cs, cy, beta, lv), crc.fpr_threshold(cu, cs, cy, alpha, lv))
                  for lv in ("user", "decision")}
        out = [dict(rule="fixed_band@p", act=crc.fixed_band(s_test), gamma=g, eval_group=tp),
               dict(rule="crc_decision@p", act=crc.decide(s_test, pooled["decision"]), gamma=g, eval_group=tp),
               dict(rule="crc_user@p", act=crc.decide(s_test, pooled["user"]), gamma=g, eval_group=tp)]
        act = np.full(len(test), "ask", dtype=object)
        rec = {}
        for p in (HIGH, LOW):
            m, mt = cp == p, tp == p
            rec[f"n_cal_users[{p}]"] = int(len(np.unique(cu[m])))
            th = crc.Thresholds(crc.fdr_threshold(cu[m], cs[m], cy[m], beta, "user"),
                                crc.fpr_threshold(cu[m], cs[m], cy[m], alpha, "user"))
            rec[f"tau_hi[{p}]"] = th.tau_hi
            act[mt] = crc.decide(s_test[mt], th)
        out.append(dict(rule="crc_user_persona", act=act, gamma=g, eval_group=tp, **rec))
        return out
    return rules


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / "log.txt", "w", encoding="utf-8")
    allres = []
    for name, alphas in ALPHAS.items():
        _, users, _ = protocol.load(name)
        pmap = personas(name, users)
        for sc in SCORERS:
            t = time.time()
            r = protocol.run(name, sc, sc.__name__, alphas=alphas, verbose=False, extra_rules=make_rules(pmap))
            allres.append(r[r.rule.str.endswith("@p") | (r.rule == "crc_user_persona") | (r.rule == "_quality")])
            msg = f"{name:12s} {sc.__name__:14s} done in {time.time() - t:.0f}s"
            print(msg, flush=True)
            log.write(msg + "\n")
    res = pd.concat(allres, ignore_index=True)
    res.to_parquet(OUT / "results.parquet", index=False)
    summary(res).to_csv(OUT / "summary.csv", index=False)
    log.close()


def summary(res: pd.DataFrame) -> pd.DataFrame:
    """Long table: dataset x scorer x alpha x rule x persona, mean over 25 splits + seed-level SE."""
    r = res[res.rule != "_quality"]
    rows = []
    for p in (HIGH, LOW, "all"):
        cols = {"fpr": "fpr_user", "fdr": "fdr_user", "ask": "ask_rate"} if p == "all" else \
            {"fpr": f"fpr_user[{p}]", "fdr": f"fdr_user[{p}]", "ask": f"ask_rate[{p}]"}
        d = r[["dataset", "scorer", "alpha", "rule", "seed"] + list(cols.values())].rename(
            columns={v: k for k, v in cols.items()})
        ps = d.groupby(["dataset", "scorer", "alpha", "rule", "seed"]).mean().reset_index()
        g = ps.groupby(["dataset", "scorer", "alpha", "rule"])
        o = g[["fpr", "fdr", "ask"]].mean()
        for k in ("fpr", "fdr"):
            o[f"{k}_se"] = g[k].std(ddof=1) / np.sqrt(g[k].count())
        o["persona"] = p
        rows.append(o.reset_index())
    return pd.concat(rows, ignore_index=True).round(5)


if __name__ == "__main__":
    main()
