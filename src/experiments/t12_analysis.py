"""T12 analysis, exactly as pre-registered (docs/analysis_plan.md); reuses the S7 dry-run code.

    python -m src.experiments.t12_analysis [--groups cheap neural llm hybrid]  -> results/t12/analysis/*

H1-H3   per-setting one-sided user-bootstrap p-values, Holm within each rule  (s7_rigour.validity)
H4      S1 sign prediction, binomial test                                     (s7_rigour.h4)
H5      Kendall tau between the Ask ranking (crc_user, alpha = 5%) and the NCF-CG-accuracy ranking
        (fixed band, Ask = error, binary rows), per dataset, paired user bootstrap CI
Family A / B / C(tail)                                                       (s7_rigour)
Family C(personas): per-persona false allow / false deny of crc_user_persona <= alpha / beta
E1      Ask(ours) = Ask(hindsight oracle) + price of the guarantee
B = max(2000, 20 x settings per rule) (deviation log, 2026-11-26).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst

from src.data.personas import personas
from src.eval import protocol
from src.eval import stats as S
from src.experiments import s7_rigour as s7

IN = Path("results/t12")
OUT = IN / "analysis"
KEYS = s7.KEYS


def load(groups, smoke=False):
    res, pu = [], []
    for g in groups:
        for f in sorted((IN / g).glob("*_results.parquet")):
            if ("_smoke" in f.name) != smoke:
                continue
            res.append(pd.read_parquet(f))
            p = f.with_name(f.name.replace("_results", "_per_user"))
            if p.exists():
                x = pd.read_parquet(p)
                for c in ("dataset", "scorer", "rule", "user"):
                    x[c] = x[c].astype(str)
                pu.append(x)
    res = pd.concat(res, ignore_index=True)
    pu = pd.concat(pu, ignore_index=True)
    for c in ("dataset", "scorer", "rule", "user"):
        pu[c] = pu[c].astype("category")
    return res, pu


def h5(ur: pd.DataFrame, pu: pd.DataFrame, B: int) -> pd.DataFrame:
    """Kendall tau(Ask ranking, accuracy ranking) per dataset, users resampled jointly across scorers."""
    acc = pu[pu.rule == "fixed_band"].groupby(["dataset", "scorer", "alpha", "seed", "user"], observed=True)[
        ["n_bin", "ask_bin", "fa", "fd"]].sum()
    acc = ((acc.n_bin - acc.ask_bin - acc.fa - acc.fd) / acc.n_bin.where(acc.n_bin > 0)).rename("acc")
    acc = acc.groupby(level=["dataset", "scorer", "user"], observed=True).mean()  # band does not use alpha
    ask = ur[(ur.rule == "crc_user") & (ur.alpha == 0.05)].set_index(["dataset", "scorer", "user"]).ask
    rows = []
    for ds in ask.index.get_level_values(0).unique():
        A = ask.xs(ds).unstack("scorer")
        C = acc.xs(ds).unstack("scorer").reindex(index=A.index, columns=A.columns)
        if A.shape[1] < 3:
            continue
        def tau(ix):
            return sst.kendalltau(-A.iloc[ix].mean().to_numpy(), C.iloc[ix].mean().to_numpy()).statistic
        n = len(A)
        rng = np.random.default_rng(0)
        bs = np.array([tau(rng.integers(0, n, n)) for _ in range(B)])
        rows.append(dict(dataset=ds, n_scorers=A.shape[1], kendall_tau=tau(np.arange(n)),
                         lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5),
                         best_by_acc=C.mean().idxmax(), best_by_ask=A.mean().idxmin()))
    return pd.DataFrame(rows)


def family_c_personas(pu: pd.DataFrame, B: int) -> pd.DataFrame:
    d = pu[pu.rule == "crc_user_persona"]
    rows = []
    for ds in d.dataset.unique():
        _, users, _ = protocol.load(ds)
        pm = personas(ds, users)
        pm.index = pm.index.astype(str)
        x = d[d.dataset == ds]
        ur = S.user_rates(x, KEYS)
        ur["persona"] = ur.user.astype(str).map(pm)
        for (sc, a, p), g in ur.groupby(["scorer", "alpha", "persona"], observed=True):
            r = dict(dataset=ds, scorer=sc, alpha=a, persona=p)
            for m, tgt in (("fpr", a), ("fdr", 2 * a)):
                r[f"{m}_mean"] = g[m].mean()
                r[f"{m}_p"] = S.boot_p_greater(g[m].to_numpy(), tgt, B)
            rows.append(r)
    f = pd.DataFrame(rows)
    for m in ("fpr", "fdr"):
        f[f"{m}_reject"] = S.holm(f[f"{m}_p"].to_numpy()) < 0.05
    return f


def e1(res: pd.DataFrame) -> pd.DataFrame:
    x = res[res.rule.isin(["crc_user", "_oracle_test", "ltt_user", "fixed_band"])]
    m = x.groupby(["dataset", "scorer", "alpha", "rule"]).ask_rate.mean().unstack("rule")
    q = res[res.rule == "_quality"].groupby(["dataset", "scorer"]).auroc.mean()
    m = m.join(q, on=["dataset", "scorer"])
    m["price_of_guarantee"] = m.crc_user - m._oracle_test
    return m.reset_index()


def matchband_own_target(res: pd.DataFrame) -> str:
    """crc_user_matchband sets beta = the fixed band's own per-user false-deny rate on calibration users
    (beta_band, per split), not 2 alpha, so its fdr test against 2 alpha above is n/a. Check it against
    its own target instead (descriptive: mean over splits vs 2 split-SE)."""
    m = res[res.rule == "crc_user_matchband"].assign(ex=lambda d: d.fdr_user - d.beta_band)
    g = m.groupby(["dataset", "scorer", "alpha"]).ex.agg(["mean", "std", "count"])
    over = int((g["mean"] > 2 * g["std"] / g["count"] ** 0.5).sum())
    return (f"crc_user_matchband false deny vs its OWN target beta_band (its fdr row above tests 2 alpha, n/a): "
            f"{over}/{len(g)} settings > 2 SE over; mean excess {100 * g['mean'].mean():.1f} pts, "
            f"max {100 * g['mean'].max():.1f} pts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="*", default=["cheap", "neural", "llm", "hybrid"])
    ap.add_argument("--smoke", action="store_true", help="analyse the *_smoke files (pipeline test)")
    a = ap.parse_args()
    global OUT
    if a.smoke:
        OUT = IN / "analysis_smoke"
    OUT.mkdir(parents=True, exist_ok=True)
    res, pu = load([g for g in a.groups if (IN / g).exists()], a.smoke)
    failed = res[res.rule == "_failed"]
    res = res[res.rule != "_failed"]
    ur = S.user_rates(pu[pu.rule.isin(protocol.RULES)], KEYS)
    settings = res[res.rule == "crc_user"].groupby(["dataset", "scorer", "alpha"]).ngroups
    s7.B = B = max(2000, 20 * settings)
    v = s7.validity(ur)
    v.to_csv(OUT / "validity_bootstrap.csv", index=False)
    fa, fb, fc = s7.family_a(ur), s7.family_b(ur, v), s7.family_c_tail(pu)
    fa.to_csv(OUT / "family_a_risk.csv", index=False)
    fb.to_csv(OUT / "family_b_burden.csv", index=False)
    fc.to_csv(OUT / "family_c_tail.csv", index=False)
    fp = family_c_personas(pu, B)
    fp.to_csv(OUT / "family_c_personas.csv", index=False)
    hh = s7.h4(res)
    t5 = h5(ur, pu, 1000)
    t5.to_csv(OUT / "h5_kendall.csv", index=False)
    d1 = e1(res)
    d1.round(4).to_csv(OUT / "e1_decomposition.csv", index=False)
    vt = v.groupby("rule").agg(settings=("fpr_reject", "size"), fpr_rejected=("fpr_reject", "sum"),
                               fdr_rejected=("fdr_reject", "sum"), ask=("ask_mean", "mean"))
    h3 = v[(v.rule == "crc_decision")].groupby("dataset")[["fpr_reject", "fdr_reject"]].sum()
    lines = [f"T12 analysis: {settings} settings per rule, {res.scorer.nunique()} scorers, B = {B}", "",
             f"Failed scorers: {len(failed)} " + (failed[['dataset', 'scorer']].to_string() if len(failed) else ""), "",
             "H1/H2/H3 (Holm-rejected settings per rule):", vt.round(3).to_string(), "",
             matchband_own_target(res), "",
             "H3 per dataset (crc_decision rejections):", h3.to_string(), "",
             f"H4: sign agreement {hh['agree']}/{hh['n']}, one-sided binomial p = {hh['p_binom']:.2e}", "",
             "H5 (Kendall tau, Ask ranking vs accuracy ranking):", t5.round(3).to_string(), "",
             "Family A (baseline leaks more than ours; Holm):",
             fa.groupby("baseline").agg(tests=("p", "size"), significant=("baseline_leaks_more", "sum"),
                                        mean_diff_pts=("fpr_diff", lambda x: round(100 * x.mean(), 2))).to_string(), "",
             "Family B (valid alternative asks more than ours; Holm):",
             (fb.groupby("alternative").agg(tests=("p", "size"), significant=("alt_asks_more", "sum"),
                                            mean_diff_pts=("ask_diff", lambda x: round(100 * x.mean(), 2))).to_string()
              if len(fb) else "none"), "",
             f"Family C tail: {int(fc.reject.sum())}/{len(fc)} rejected; max tail {fc['tail'].max():.3f}",
             f"Family C personas: false allow {int(fp.fpr_reject.sum())}/{len(fp)}, "
             f"false deny {int(fp.fdr_reject.sum())}/{len(fp)} rejected", "",
             "E1 price of the guarantee (crc_user Ask - oracle Ask, pts), by dataset and alpha:",
             (100 * d1.groupby(["dataset", "alpha"]).price_of_guarantee.mean()).round(1).unstack().to_string()]
    txt = "\n".join(lines)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
