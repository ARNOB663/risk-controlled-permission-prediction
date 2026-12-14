"""E6: personalised thresholds by history bucket.

    python -m src.experiments.e6_history_buckets  -> results/e6/{results.parquet, summary.csv}

A user's revealed history (first 25% of the questionnaire, protocol.HIST_FRAC) gives their own allow
rate h_u before any target decision. Bucket users by quantiles of h_u (K buckets; users with no
binary history form their own bucket) and calibrate user-level CRC INSIDE each bucket.
Validity: buckets are a function of history covariates only (never of target labels), and the
quantile edges are a symmetric function of all users' histories, so calibration and test users stay
exchangeable within a bucket -> E[L | bucket] <= alpha for every bucket (Mondrian over users), and
hence the pooled per-user rate too.
Question: the score's calibration differs between permissive and strict users; does a per-bucket
threshold need fewer Asks than one pooled threshold? Expect gains for scorers that do not
personalise (ItemMean, zero-shot LLM) and less for ones that already use the user's history.
"""
import time
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from src.calib import crc
from src.eval import protocol
from src.experiments.pilot import ALPHAS, SCORERS
from src.models.llm_scorer import LLMScorer

warnings.filterwarnings("ignore")
OUT = Path("results/e6")
KS = (2, 3, 5)


def history_buckets(name: str, K: int) -> pd.Series:
    dec, _, _ = protocol.load(name)
    h = dec[protocol.history_mask(dec) & dec.label3.isin(["allow", "deny"])]
    rate = h.groupby("user").y.mean()
    edges = np.unique(np.quantile(rate, np.linspace(0, 1, K + 1)[1:-1]))
    b = pd.Series(np.searchsorted(edges, rate.to_numpy(), side="right"), index=rate.index).astype(str)
    return b.reindex(dec.user.unique()).fillna("none")


def make_rules(bmaps: dict):
    def rules(cal, s_cal, test, s_test, alpha):
        beta = 2 * alpha
        cb = cal.label3.isin(["allow", "deny"]).to_numpy()
        cu, cs, cy = cal.user.to_numpy()[cb], s_cal[cb], cal.y.to_numpy()[cb]
        g = protocol.GAMMA_MULT * alpha
        out = []
        for K, bmap in bmaps.items():
            cbk, tbk = pd.Series(cu).map(bmap).to_numpy(), test.user.map(bmap).to_numpy()
            pooled = crc.Thresholds(crc.fdr_threshold(cu, cs, cy, beta), crc.fpr_threshold(cu, cs, cy, alpha))
            out.append(dict(rule=f"crc_user@K{K}", K=K, act=crc.decide(s_test, pooled), gamma=g, eval_group=tbk))
            act = np.full(len(test), "ask", dtype=object)
            for b in pd.unique(tbk):
                m, mt = cbk == b, tbk == b
                th = crc.Thresholds(crc.fdr_threshold(cu[m], cs[m], cy[m], beta),
                                    crc.fpr_threshold(cu[m], cs[m], cy[m], alpha))
                act[mt] = crc.decide(s_test[mt], th)
            out.append(dict(rule=f"crc_user_hist@K{K}", K=K, act=act, gamma=g, eval_group=tbk))
        return out
    return rules


def scorers(name):
    out = {sc.__name__: sc for sc in SCORERS}
    for v in ("ic", "zs"):
        if (Path("data/processed/llm_cache") / f"{name}_{v}.parquet").exists():
            out[f"LLM-{v}:logprob"] = partial(LLMScorer, v, "logprob")
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = []
    for name, alphas in ALPHAS.items():
        bmaps = {K: history_buckets(name, K) for K in KS}
        for sn, sc in scorers(name).items():
            t = time.time()
            r = protocol.run(name, sc, sn, alphas=alphas, verbose=False, extra_rules=make_rules(bmaps))
            res.append(r[r.rule.str.contains("@K") | (r.rule == "_quality")])
            print(f"{name:12s} {sn:16s} {time.time() - t:.0f}s", flush=True)
    r = pd.concat(res, ignore_index=True)
    r.to_parquet(OUT / "results.parquet", index=False)
    x = r[r.rule != "_quality"]
    s = x.groupby(["dataset", "scorer", "alpha", "rule"])[["fpr_user", "fdr_user", "ask_rate"]].mean()
    s.round(4).to_csv(OUT / "summary.csv")


if __name__ == "__main__":
    main()
