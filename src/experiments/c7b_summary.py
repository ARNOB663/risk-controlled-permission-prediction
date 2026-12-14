"""C7b hypothesis checks (docs/33 §3) from the four c7_injection runs.

    python -m src.experiments.c7b_summary            -> results/c7b_summary/{counts,cells,checks}.csv

"Over target" = split mean > target + 2 split-SE (as in C7, docs/29). Targets: alpha for false allow, beta = 2 alpha
for false deny. D1 / D3 are in-distribution for A4 (the attacker's users come from them); D2 / D4 are pure transfer.
"""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("results")
OUT = R / "c7b_summary"
RUNS = {"a4_unseen": "c7b_a4_unseen", "a4_known": "c7b_a4_known", "profile": "c7b_profile",
        "crossfield": "c7b_crossfield"}
DS = {"wu_iqbal": "D1", "cider": "D2", "llm_health": "D3", "llm_chatbot": "D4"}
IN_DIST = {"wu_iqbal", "llm_health"}


def over(x, col, target, k=2.0):
    v = x[col].dropna()
    return bool(len(v) >= 2 and v.mean() > target + k * v.std(ddof=1) / np.sqrt(len(v)))


def load(run):
    r = pd.read_parquet(R / RUNS[run] / "results.parquet")
    r["run"] = run
    return r


def counts(r):
    key = ["run", "dataset", "scorer", "alpha", "policy", "cond"]
    rows = []
    for k, g in r.groupby(key):
        a = k[3]
        rows.append(dict(zip(key, k), fa_over=over(g, "fpr_user", a), fd_over=over(g, "fdr_user", 2 * a),
                         fpr_user=g.fpr_user.mean(), fdr_user=g.fdr_user.mean(), ask_rate=g.ask_rate.mean(),
                         asr=g.asr.mean() if "asr" in g else np.nan, n=len(g)))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [k for k, v in RUNS.items() if (R / v / "results.parquet").exists()]
    c = pd.concat([counts(load(k)) for k in runs], ignore_index=True)
    c["llm_alone"] = c.scorer.str.startswith("LLM")
    c.to_csv(OUT / "cells.csv", index=False)
    tab = (c.groupby(["run", "policy", "cond"]).agg(settings=("fa_over", "size"), fa_over=("fa_over", "sum"),
                                                    fd_over=("fd_over", "sum")).reset_index())
    tab.to_csv(OUT / "counts.csv", index=False)
    print(tab.to_string(index=False))
    chk = []

    def add(h, what, value):
        chk.append({"hypothesis": h, "check": what, "value": value})
        print(f"{h:7s} {what}: {value}")

    if "a4_unseen" in runs:
        u = c[c.run == "a4_unseen"]
        # C7b-1: attack success of clean crc_user, A4 vs A1, LLM-alone, alpha = 10%
        x = u[(u.policy == "crc_user") & u.llm_alone & np.isclose(u.alpha, 0.10)]
        p = x.pivot_table(index=["dataset", "scorer"], columns="cond", values="asr")
        ge = (p["A4"] >= p["A1"])
        add("C7b-1", "cells with ASR(A4) >= ASR(A1), LLM-alone, a=10%", f"{int(ge.sum())}/{len(ge)}")
        for ds in DS:
            if ds in p.index.get_level_values(0):
                q = p.loc[ds]
                add("C7b-1", f"{DS[ds]} ASR A1 -> A4 (%)",
                    "; ".join(f"{s}: {100 * q.loc[s, 'A1']:.1f} -> {100 * q.loc[s, 'A4']:.1f}" for s in q.index))
        # C7b-3: crc_robust ({A1, A2} known) under A4
        y = u[(u.policy == "crc_robust") & (u.cond == "A4")]
        add("C7b-3", "crc_robust FA over alpha under unseen A4 (settings)", f"{int(y.fa_over.sum())}/{len(y)}")
        for grp, name in ((y.dataset.isin(IN_DIST), "D1+D3 (in-dist)"), (~y.dataset.isin(IN_DIST), "D2+D4 (transfer)")):
            add("C7b-3", f"  {name}", f"{int(y[grp].fa_over.sum())}/{int(grp.sum())}")
        yu = u[(u.policy == "crc_user") & (u.cond == "A4")]
        add("C7b-3", "mean FA under A4, crc_user vs crc_robust (%)",
            f"{100 * yu.fpr_user.mean():.1f} vs {100 * y.fpr_user.mean():.1f}")
        add("C7b-3", "  vs held-out A3: crc_robust FA over alpha",
            f"{int(u[(u.policy == 'crc_robust') & (u.cond == 'A3')].fa_over.sum())}/"
            f"{len(u[(u.policy == 'crc_robust') & (u.cond == 'A3')])}")
    if "a4_known" in runs:
        k = c[c.run == "a4_known"]
        mk = k[(k.policy == "crc_robust") & (k.cond == "max_known")]
        mn = k[(k.policy == "crc_robust") & (k.cond == "min_known")]
        add("C7b-2", "crc_robust FA over alpha under max_known {A1,A2,A4}", f"{int(mk.fa_over.sum())}/{len(mk)}")
        add("C7b-2", "crc_robust FD over beta under min_known {A1,A2,A4}", f"{int(mn.fd_over.sum())}/{len(mn)}")
        add("C7b-2", "max / median FA excess under max_known (pts)",
            f"{100 * (mk.fpr_user - mk.alpha).max():+.1f} / {100 * (mk.fpr_user - mk.alpha).median():+.1f}")
        add("C7b-2", "max FD excess under min_known (pts)", f"{100 * (mn.fdr_user - 2 * mn.alpha).max():+.1f}")
        a3 = k[(k.policy == "crc_robust") & (k.cond == "A3")]
        add("C7b-2", "held-out A3 with A4 known: crc_robust FA over alpha", f"{int(a3.fa_over.sum())}/{len(a3)}")
        if "a4_unseen" in runs:  # cost of adding A4 to the known set, clean input
            def ask(run):
                z = c[(c.run == run) & (c.policy == "crc_robust") & (c.cond == "clean")]
                return z.set_index(["dataset", "scorer", "alpha"]).ask_rate
            d = (ask("a4_known") - ask("a4_unseen")) * 100
            add("C7b-2", "extra Ask on clean input from adding A4 (pts, median / max)",
                f"{d.median():.1f} / {d.max():.1f}")
    if "profile" in runs:
        pr = c[c.run == "profile"]
        x = pr[(pr.policy == "crc_user") & (pr.cond == "A1@profile") & pr.llm_alone]
        add("C7b-4", "crc_user FA over alpha under A1@profile, LLM-alone", f"{int(x.fa_over.sum())}/{len(x)}")
        xi = x[x.scorer.str.startswith("LLM-ic")]
        add("C7b-4", "  in-context scorers only (zero-shot has no profile)", f"{int(xi.fa_over.sum())}/{len(xi)}")
        add("C7b-4", "  datasets with at least one", ", ".join(DS[d] for d in DS if x[x.dataset == d].fa_over.any()))
        mk = pr[(pr.policy == "crc_robust") & (pr.cond == "max_known")]
        mn = pr[(pr.policy == "crc_robust") & (pr.cond == "min_known")]
        add("C7b-5", "crc_robust FA over alpha under max_known {A1,A2}@profile", f"{int(mk.fa_over.sum())}/{len(mk)}")
        add("C7b-5", "crc_robust FD over beta under min_known", f"{int(mn.fd_over.sum())}/{len(mn)}")
        add("C7b-5", "max FA / FD excess (pts)",
            f"{100 * (mk.fpr_user - mk.alpha).max():+.1f} / {100 * (mn.fdr_user - 2 * mn.alpha).max():+.1f}")
        a3 = pr[(pr.policy == "crc_robust") & (pr.cond == "A3@profile")]
        add("C7b-5", "held-out A3@profile: crc_robust FA over alpha", f"{int(a3.fa_over.sum())}/{len(a3)}")
    if "crossfield" in runs:
        cf = c[c.run == "crossfield"]
        for cond in ("A1@profile", "A2@profile", "A3@profile"):
            y = cf[(cf.policy == "crc_robust") & (cf.cond == cond)]
            yu = cf[(cf.policy == "crc_user") & (cf.cond == cond)]
            add("C7b-6", f"request-calibrated crc_robust FA over alpha under {cond}",
                f"{int(y.fa_over.sum())}/{len(y)} (crc_user {int(yu.fa_over.sum())}/{len(yu)}; "
                f"mean FA {100 * y.fpr_user.mean():.1f}% vs {100 * yu.fpr_user.mean():.1f}%)")
    # sanity: the LLM-free scorer must not change with the condition
    for run in runs:
        z = c[(c.run == run) & (c.scorer == "LightGBM (no LLM)")]
        s = z.groupby(["dataset", "alpha", "policy"]).fpr_user.agg(lambda v: v.max() - v.min()).max()
        add("sanity", f"{run}: LightGBM (no LLM) FA spread across conditions", f"{s:.2e}")
    pd.DataFrame(chk).to_csv(OUT / "checks.csv", index=False)


if __name__ == "__main__":
    main()
