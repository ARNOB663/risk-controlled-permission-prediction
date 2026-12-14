"""S7: statistical rigour pack -- a dry run of docs/analysis_plan.md on the pilot scorers.

    python -m src.experiments.s7_rigour [--reuse]  -> results/s7/*

1. Re-runs the pilot (4 cheap scorers x 4 datasets x 25 splits) keeping per-user counts.
2. Uncertainty: cluster-bootstrap CI over users vs seed-level SE vs per-split SE (how optimistic?).
3. H1-H3: one-sided bootstrap p-values per setting, Holm within each rule, for every rule.
4. H4: binomial test on the S1 sign-prediction agreement.
5. Family A (risk, paired Wilcoxon, Holm), Family B (burden), Family C (tail, bootstrap).
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst

from src.eval import protocol
from src.eval import stats as S
from src.experiments.pilot import ALPHAS, SCORERS

warnings.filterwarnings("ignore")
OUT = Path("results/s7")
KEYS = ["dataset", "scorer", "alpha", "rule"]
B = 2000


def collect():
    res, pus = [], []
    for name, alphas in ALPHAS.items():
        for sc in SCORERS:
            t = time.time()
            r, pu = protocol.run(name, sc, sc.__name__, alphas=alphas, verbose=False, per_user=True)
            res.append(r)
            pus.append(pu)
            print(f"  {name:12s} {sc.__name__:14s} {time.time() - t:.0f}s", flush=True)
    res = pd.concat(res, ignore_index=True)
    pu = pd.concat(pus, ignore_index=True)
    for c in ("dataset", "scorer", "rule", "user"):
        pu[c] = pu[c].astype("category")
    res.to_parquet(OUT / "results.parquet", index=False)
    pu.to_parquet(OUT / "per_user.parquet", index=False)
    return res, pu


def validity(ur: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, d in ur.groupby(KEYS, observed=True, sort=False):
        a = k[2]
        r = dict(zip(KEYS, k))
        for m, tgt in (("fpr", a), ("fdr", 2 * a)):
            x = d[m].to_numpy()
            lo, hi = S.boot_ci(x, B)
            r.update({f"{m}_mean": np.nanmean(x), f"{m}_lo": lo, f"{m}_hi": hi,
                      f"{m}_p": S.boot_p_greater(x, tgt, B)})
        r["ask_mean"] = d.ask.mean()
        r["n_users"] = int(d.fpr.notna().sum())
        rows.append(r)
    v = pd.DataFrame(rows)
    for m in ("fpr", "fdr"):
        v[f"{m}_p_holm"] = v.groupby("rule")[f"{m}_p"].transform(lambda p: S.holm(p.to_numpy()))
        v[f"{m}_reject"] = v[f"{m}_p_holm"] < 0.05
    return v


def ci_widths(res: pd.DataFrame, v: pd.DataFrame) -> pd.DataFrame:
    r = res[res.rule == "crc_user"]
    g = r.groupby(["dataset", "scorer", "alpha"])
    split_se = g.fpr_user.std(ddof=1) / np.sqrt(g.fpr_user.count())
    seed = r.groupby(["dataset", "scorer", "alpha", "seed"]).fpr_user.mean().groupby(["dataset", "scorer", "alpha"])
    seed_se = seed.std(ddof=1) / np.sqrt(seed.count())
    b = v[v.rule == "crc_user"].set_index(["dataset", "scorer", "alpha"])
    w = pd.DataFrame({"boot_width": b.fpr_hi - b.fpr_lo, "seed_width": 4 * seed_se, "split_width": 4 * split_se})
    w["boot_over_split"] = w.boot_width / w.split_width
    w["boot_over_seed"] = w.boot_width / w.seed_width
    return w.reset_index()


def family_a(ur: pd.DataFrame) -> pd.DataFrame:
    base = ["fixed_band", "crc_decision", "conformal_sets", "mondrian_sets", "sgr", "chow_isotonic", "conf_cutoff"]
    w = ur.pivot_table(index=["dataset", "scorer", "alpha", "user"], columns="rule", values="fpr", observed=True)
    rows = []
    for k, d in w.groupby(level=["dataset", "scorer", "alpha"]):
        for bl in base:
            diff, p, n = S.paired_wilcoxon(d[bl].to_numpy(), d["crc_user"].to_numpy(), "greater")
            rows.append(dict(dataset=k[0], scorer=k[1], alpha=k[2], baseline=bl, fpr_diff=diff, p=p, n=n))
    f = pd.DataFrame(rows)
    f["p_holm"] = S.holm(f.p.to_numpy())
    f["baseline_leaks_more"] = f.p_holm < 0.05
    return f


def family_b(ur: pd.DataFrame, v: pd.DataFrame) -> pd.DataFrame:
    ok = v[~v.fpr_reject & ~v.fdr_reject].set_index(KEYS).index
    w = ur.pivot_table(index=["dataset", "scorer", "alpha", "user"], columns="rule", values="ask", observed=True)
    rows = []
    for k, d in w.groupby(level=["dataset", "scorer", "alpha"]):
        if (k[0], k[1], k[2], "crc_user") not in ok:
            continue
        for alt in ("ltt_user", "chow_isotonic", "sgr"):
            if (k[0], k[1], k[2], alt) not in ok:
                continue
            diff, p, n = S.paired_wilcoxon(d[alt].to_numpy(), d["crc_user"].to_numpy(), "greater")
            rows.append(dict(dataset=k[0], scorer=k[1], alpha=k[2], alternative=alt, ask_diff=diff, p=p, n=n))
    f = pd.DataFrame(rows)
    f["p_holm"] = S.holm(f.p.to_numpy())
    f["alt_asks_more"] = f.p_holm < 0.05
    return f


def family_c_tail(pu: pd.DataFrame) -> pd.DataFrame:
    d = pu[pu.rule == "crc_user_tail"]
    g = d.groupby(["dataset", "scorer", "alpha", "seed", "user"], observed=True)[["k_deny", "fa"]].sum()
    g = g[g.k_deny > 0]
    a = g.index.get_level_values("alpha").to_numpy()
    g["over"] = (g.fa / g.k_deny > 2 * a + 1e-9).astype(float)
    per_user = g.over.groupby(level=["dataset", "scorer", "alpha", "user"], observed=True).mean()
    rows = []
    for k, x in per_user.groupby(level=["dataset", "scorer", "alpha"], observed=True):
        lo, hi = S.boot_ci(x.to_numpy(), B)
        rows.append(dict(dataset=k[0], scorer=k[1], alpha=k[2], tail=x.mean(), lo=lo, hi=hi,
                         p=S.boot_p_greater(x.to_numpy(), 0.10, B)))
    f = pd.DataFrame(rows)
    f["p_holm"] = S.holm(f.p.to_numpy())
    f["reject"] = f.p_holm < 0.05
    return f


def h4(res: pd.DataFrame) -> dict:
    n = res[res.rule == "crc_decision"].dropna(subset=["cov_kL_cal"])
    g = n.groupby(["dataset", "scorer", "alpha"]).agg(cov=("cov_kL_cal", "mean"), fpr=("fpr_user", "mean"))
    excess = g.fpr - g.index.get_level_values("alpha")
    hit = int((np.sign(-g["cov"]) == np.sign(excess)).sum())
    return dict(agree=hit, n=len(g), p_binom=float(sst.binomtest(hit, len(g), 0.5, alternative="greater").pvalue))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true", help="reuse results/s7/*.parquet")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.reuse:
        res, pu = pd.read_parquet(OUT / "results.parquet"), pd.read_parquet(OUT / "per_user.parquet")
    else:
        res, pu = collect()
    t = time.time()
    ur = S.user_rates(pu, KEYS)
    v = validity(ur)
    v.to_csv(OUT / "validity_bootstrap.csv", index=False)
    w = ci_widths(res, v)
    w.to_csv(OUT / "ci_widths.csv", index=False)
    fa = family_a(ur)
    fa.to_csv(OUT / "family_a_risk.csv", index=False)
    fb = family_b(ur, v)
    fb.to_csv(OUT / "family_b_burden.csv", index=False)
    fc = family_c_tail(pu)
    fc.to_csv(OUT / "family_c_tail.csv", index=False)
    hh = h4(res)
    lines = ["S7 dry run of docs/analysis_plan.md on the pilot scorers", ""]
    vt = v.groupby("rule").agg(settings=("fpr_reject", "size"), fpr_rejected=("fpr_reject", "sum"),
                               fdr_rejected=("fdr_reject", "sum"))
    lines += ["H1/H2/H3 (Holm-rejected settings per rule):", vt.to_string(), ""]
    lines += [f"H4: sign agreement {hh['agree']}/{hh['n']}, one-sided binomial p = {hh['p_binom']:.2e}", ""]
    lines += ["CI width ratios for crc_user false allow (median [min, max]):",
              f"  bootstrap / per-split SE : {w.boot_over_split.median():.2f} [{w.boot_over_split.min():.2f}, {w.boot_over_split.max():.2f}]",
              f"  bootstrap / seed-level SE: {w.boot_over_seed.median():.2f} [{w.boot_over_seed.min():.2f}, {w.boot_over_seed.max():.2f}]", ""]
    lines += ["Family A (baseline leaks more than ours; Holm over all):",
              fa.groupby("baseline").agg(tests=("p", "size"), significant=("baseline_leaks_more", "sum"),
                                         mean_diff_pts=("fpr_diff", lambda x: round(100 * x.mean(), 2))).to_string(), ""]
    lines += ["Family B (valid alternative asks more than ours; Holm):",
              fb.groupby("alternative").agg(tests=("p", "size"), significant=("alt_asks_more", "sum"),
                                            mean_diff_pts=("ask_diff", lambda x: round(100 * x.mean(), 2))).to_string(), ""]
    lines += [f"Family C (tail share of crc_user_tail > 10%): {int(fc.reject.sum())}/{len(fc)} rejected; "
              f"max tail {fc['tail'].max():.3f}", ""]
    txt = "\n".join(lines)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print(f"(analysis {time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
