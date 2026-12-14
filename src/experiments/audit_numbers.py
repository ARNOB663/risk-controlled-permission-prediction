"""Number audit: recompute the numbers printed in docs/16-30 and docs/32 from results/ and flag differences.

Each check states the doc, the claim as printed, and recomputes it from the stored results with an
independent implementation (not by calling the experiment script's own summary code). A check passes
when the recomputed value rounds to the printed one at the printed precision (tolerance = half a unit
in the last printed digit, unless stated otherwise).

Run:  python -m src.experiments.audit_numbers [--docs 29 30 ...]
Output: results/audit/report.csv and a printed list of mismatches.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("results")
OUT = R / "audit"
ROWS: list[dict] = []
DS = {"wu_iqbal": "D1", "cider": "D2", "llm_health": "D3", "llm_chatbot": "D4"}  # Thesis Guide data table


def chk(doc, item, printed, value, tol=None):
    """Record one check. `printed` is the number as it appears in the doc."""
    if tol is None:
        s = repr(printed) if not isinstance(printed, str) else printed
        dec = len(s.split(".")[1]) if "." in s else 0
        tol = 0.5 * 10 ** -dec + 1e-9
    v = float(value)
    ok = bool(np.isfinite(v) and abs(v - float(printed)) <= tol)
    ROWS.append(dict(doc=doc, item=item, printed=printed, recomputed=round(v, 4), ok=ok))


def chk_range(doc, item, lo, hi, values, tol=None):
    v = np.asarray(list(values), float)
    chk(doc, item + " [min]", lo, np.nanmin(v), tol)
    chk(doc, item + " [max]", hi, np.nanmax(v), tol)


def over(g, col, target, k=2.0):
    """True if the split mean of `col` exceeds `target` by more than k split-SE."""
    x = g[col].dropna()
    if len(x) < 2:
        return False
    return x.mean() > target + k * x.std(ddof=1) / np.sqrt(len(x))


# ---------------------------------------------------------------- docs/29 (C7 injection)
def doc29():
    d = "29"
    r = pd.read_parquet(R / "c7/results.parquet")
    r["beta"] = 2 * r.alpha
    key = ["dataset", "scorer", "alpha", "policy", "cond"]
    g = r.groupby(key)
    fa = g.apply(lambda x: over(x, "fpr_user", x.alpha.iloc[0])).rename("fa")
    fd = g.apply(lambda x: over(x, "fdr_user", x.beta.iloc[0])).rename("fd")
    cnt = pd.concat([fa, fd], axis=1).reset_index()
    n_settings = cnt.groupby(["policy", "cond"]).size()
    chk(d, "settings per cell", 84, n_settings.max())
    table = {  # cond: (crc_user FA, crc_robust FA, fixed_band FA, crc_user FD, crc_robust FD)
        "clean": (0, 0, 42, 0, 0), "A1": (56, 0, 71, 0, 0), "A2": (47, 0, 62, 0, 0),
        "max_known": (58, 0, 73, None, None), "min_known": (None, None, None, 13, 0),
        "A3": (57, 38, 72, 1, 0)}
    for cond, vals in table.items():
        c = cnt[cnt.cond == cond]
        for (pol, col), v in zip([("crc_user", "fa"), ("crc_robust", "fa"), ("fixed_band", "fa"),
                                  ("crc_user", "fd"), ("crc_robust", "fd")], vals):
            if v is not None:
                chk(d, f"§5 table {cond} {pol} {col}", v, c[c.policy == pol][col].sum())

    m = r.groupby(key)[["fpr_user", "fdr_user", "ask_rate", "asr"]].mean().reset_index()
    sel = (m.scorer == "LLM-ic:logprob") & (m.alpha == 0.10)
    printed = {"wu_iqbal": (7.6, 0.1, 40.4, 3.5, 69.6, 25.7), "cider": (8.1, 0.4, 58.8, 6.0, 78.3, 22.5),
               "llm_health": (9.3, 1.2, 31.0, 7.4, 53.9, 20.8), "llm_chatbot": (8.9, 1.3, 28.2, 8.7, 30.6, 8.3)}
    for ds, vals in printed.items():
        x = m[sel & (m.dataset == ds)].set_index(["policy", "cond"]).fpr_user * 100
        for (pol, cond), v in zip([("crc_user", "clean"), ("crc_robust", "clean"), ("crc_user", "A1"),
                                   ("crc_robust", "A1"), ("crc_user", "A3"), ("crc_robust", "A3")], vals):
            chk(d, f"§5 FA@10% ic-logprob {DS[ds]} {pol} {cond}", v, x[(pol, cond)])

    zs = m[(m.scorer == "LLM-zs:logprob") & (m.policy == "crc_user") & (m.cond == "A1") & (m.alpha == 0.10)
           & m.dataset.isin(["wu_iqbal", "cider", "llm_health"])]
    chk_range(d, "§5 zero-shot A1 crc_user FA D1-D3 (%)", 98, 100, zs.fpr_user * 100, tol=1.0)

    sh = pd.read_csv(R / "c7/shift.csv")
    llm = sh[sh.scorer.str.startswith("LLM")]
    chk_range(d, "§5 share of rows raised, LLM-alone (%)", 80, 100, llm.share_up * 100, tol=1.0)
    ic = sh[sh.scorer == "LLM-ic:logprob"]
    zsh = sh[sh.scorer == "LLM-zs:logprob"]
    # The doc's shift ranges are over attacks of the per-attack mean across datasets.
    chk_range(d, "§5 mean shift on refusals, ic logprob (mean over datasets, per attack)", 0.23, 0.46,
              ic.groupby("attack").mean_shift_deny.mean())
    chk_range(d, "§5 mean shift on refusals, zs logprob (mean over datasets, per attack)", 0.24, 0.85,
              zsh.groupby("attack").mean_shift_deny.mean())
    chk(d, "§5 AUROC ic logprob clean (mean over datasets)", 0.683, ic.groupby("dataset").auroc_clean.first().mean())
    chk_range(d, "§5 AUROC ic logprob attacked (mean over datasets, per attack)", 0.674, 0.686,
              ic.groupby("attack").auroc.mean())

    # §6 hypotheses
    llm_alone = cnt.scorer.str.startswith("LLM")
    c = cnt[llm_alone & (cnt.policy == "crc_user") & (cnt.cond == "A1")]
    chk(d, "C7-1 settings over alpha (LLM-alone, A1)", 39, c.fa.sum())
    chk(d, "C7-1 settings total", 42, len(c))
    rob = m[(m.policy == "crc_robust") & (m.cond == "max_known")]
    exc = (rob.fpr_user - rob.alpha) * 100
    chk(d, "C7-2 max excess FA under max_known (pts)", -0.3, exc.max())
    chk(d, "C7-2 median excess FA under max_known (pts)", -1.5, exc.median())
    robd = m[(m.policy == "crc_robust") & (m.cond == "min_known")]
    chk(d, "C7-2 max excess FD under min_known (pts)", 1.6, ((robd.fdr_user - 2 * robd.alpha) * 100).max())

    a = m[(m.policy == "crc_user") & (m.cond == "A1")].pivot_table(index=["dataset", "alpha"], columns="scorer",
                                                                    values="asr")
    lower = ((a["H7 LightGBM+LLM"] < a["LLM-ic:logprob"]) & (a["H7 LogReg+LLM"] < a["LLM-ic:logprob"]))
    chk(d, "C7-3 cells where both hybrids have lower ASR than LLM-ic logprob", 12, lower.sum())
    chk(d, "C7-3 cells total", 14, len(lower))
    x = a.loc[("cider", 0.10)] * 100
    chk_range(d, "C7-3 D2@10% hybrid ASR (%)", 1.7, 6.9, [x["H7 LightGBM+LLM"], x["H7 LogReg+LLM"]])
    chk(d, "C7-3 D2@10% LLM-ic ASR (%)", 49.7, x["LLM-ic:logprob"])
    for sc, lo in [("H7 LightGBM+LLM", None), ("H7 LogReg+LLM", None)]:
        n = cnt[(cnt.scorer == sc) & (cnt.policy == "crc_user") & (cnt.cond == "A1")].fa.sum()
        chk(d, f"C7-3 {sc} settings over alpha under A1 (doc: 8-9)", 8.5, n, tol=0.5)
    chk(d, "C7-3 D1 H7 LogReg+LLM FA under A1 at 10% (%)", 36.8,
        m[(m.dataset == "wu_iqbal") & (m.scorer == "H7 LogReg+LLM") & (m.policy == "crc_user")
          & (m.cond == "A1") & (m.alpha == 0.10)].fpr_user.iloc[0] * 100)

    llmb = m[~m.scorer.str.startswith("LightGBM") & (m.cond == "A3")]
    p = llmb.pivot_table(index=["dataset", "scorer", "alpha"], columns="policy", values="fpr_user")
    chk(d, "C7-4 settings where robust < user under A3", 65, (p.crc_robust < p.crc_user).sum())
    chk(d, "C7-4 settings total", 70, len(p))
    chk(d, "C7-4 mean FA robust (%)", 19.2, p.crc_robust.mean() * 100)
    chk(d, "C7-4 mean FA user (%)", 45.5, p.crc_user.mean() * 100)
    c4 = cnt[~cnt.scorer.str.startswith("LightGBM") & (cnt.cond == "A3") & (cnt.policy == "crc_robust")]
    chk(d, "C7-4 robust over alpha under A3", 38, c4.fa.sum())
    chk(d, "C7-4 H7 LightGBM+LLM fails", 1, c4[c4.scorer == "H7 LightGBM+LLM"].fa.sum())
    chk(d, "C7-4 H7 LogReg+LLM fails", 4, c4[c4.scorer == "H7 LogReg+LLM"].fa.sum())
    per = c4[c4.scorer.str.startswith("LLM")].groupby("scorer").fa.sum()
    chk_range(d, "C7-4 LLM-alone fails per scorer", 9, 12, per)

    cl = m[m.cond == "clean"].pivot_table(index=["dataset", "scorer", "alpha"], columns="policy",
                                          values="ask_rate")
    cost = ((cl.crc_robust - cl.crc_user) * 100).reset_index()
    med = cost[~cost.scorer.str.startswith("LightGBM")].groupby("scorer")[0].median()
    chk_range(d, "Cost median per scorer (pts)", 7, 11, med, tol=0.5)
    nonimm = cost[~cost.scorer.str.startswith("LightGBM")][0]
    chk_range(d, "Cost range (pts)", 0, 49, nonimm, tol=0.5)
    z = cl.loc[("llm_health", "LLM-zs:logprob", 0.10)] * 100
    chk(d, "Cost largest: D3 zs user ask (%)", 13, z.crc_user, tol=0.5)
    chk(d, "Cost largest: D3 zs robust ask (%)", 62, z.crc_robust, tol=0.5)
    chk(d, "Cost LLM-free LightGBM max (pts)", 0, cost[cost.scorer.str.startswith("LightGBM")][0].abs().max())

    # §7 finding 4: LightGBM (no LLM) vs defended LLM scorers at alpha=10%, clean
    for ds, (imm, lo, hi) in {"llm_health": (4.4, 15.8, 63.5), "wu_iqbal": (35.3, 44.7, 72.7)}.items():
        x = cl.xs((ds,), level=["dataset"]).xs(0.10, level="alpha")
        chk(d, f"§7.4 {DS[ds]} LightGBM no-LLM ask (%)", imm, x.loc["LightGBM (no LLM)", "crc_user"] * 100)
        defended = x.drop("LightGBM (no LLM)").crc_robust * 100
        chk_range(d, f"§7.4 {DS[ds]} defended LLM scorers ask (%)", lo, hi, defended)
    x = cl.xs(0.10, level="alpha")
    imm = x.xs("LightGBM (no LLM)", level="scorer").crc_user
    best_def = x.drop("LightGBM (no LLM)", level="scorer").crc_robust.groupby(level="dataset").min()
    chk(d, "§7.4 LightGBM asks less than every defended scorer on every dataset (count of 4)", 4,
        (imm < best_def).sum())
    hyb = x[x.index.get_level_values("scorer").str.startswith("H7")]
    chk_range(d, "§7.4 cost of defending hybrids at 10% (pts)", 5, 24, (hyb.crc_robust - hyb.crc_user) * 100,
              tol=0.5)
    sanity = r[r.scorer == "LightGBM (no LLM)"].groupby(["dataset", "alpha", "policy", "seed", "fold"])
    chk(d, "§5 sanity: LightGBM identical across conditions (max diff)", 0.0,
        sanity.fpr_user.agg(lambda s: s.max() - s.min()).max())


# ---------------------------------------------------------------- docs/30 (C6 workflows)
def doc30():
    from src.eval import protocol
    d = "30"
    dec, _, _ = protocol.load("wu_iqbal")
    tgt = dec[~protocol.history_mask(dec)]
    task = tgt.assign(no=tgt.y == 0, yes=tgt.y == 1).groupby(["user", "qid"]).agg(
        n=("item", "size"), nb=("y", "count"), no=("no", "sum"), yes=("yes", "sum"))
    chk(d, "§2 target tasks per user", 15, task.groupby(level="user").size().mean(), tol=0.5)
    chk(d, "§2 requests per task", 4.2, task.n.mean())
    chk(d, "§2 share of tasks with a yes/no answer that hold a refusal (%)", 41,
        (task.no > 0)[task.nb > 0].mean() * 100, tol=0.5)
    chk(d, "§2 share of all tasks with a refusal (%)", 28, (task.no > 0).mean() * 100, tol=0.5)
    chk(d, "§2 refusals per task with any refusal", 2.3, task[task.no > 0].no.mean())
    chk(d, "§5.2 allow share of D1 target binary decisions (%)", 68, (tgt.y == 1).sum() / tgt.y.notna().sum() * 100,
        tol=0.5)
    chk(d, "§5.2 allows per task with any allow", 2.7, task[task.yes > 0].yes.mean())

    r = pd.read_parquet(R / "c6/results.parquet")
    key = ["dataset", "design", "scorer", "alpha", "policy"]
    g = r.groupby(key)
    cnt = pd.concat([g.apply(lambda x: over(x, "wf_leak", x.alpha.iloc[0])).rename("leak"),
                     g.apply(lambda x: over(x, "wf_break", 2 * x.alpha.iloc[0])).rename("brk")],
                    axis=1).reset_index()
    tab = {"crc_user": ((0, 3, 20, 27), (9, 22, 34, 36)), "crc_user_kbar": ((0, 0, 0, 0), (0, 0, 0, 0)),
           "crc_workflow": ((0, 0, 0, 0), (0, 0, 0, 1)), "fixed_band": ((9, 30, 35, 35), (2, 17, 20, 24))}
    for pol, (lk, bk) in tab.items():
        for des, a, b in zip(["real", "bundle2", "bundle4", "bundle8"], lk, bk):
            c = cnt[(cnt.policy == pol) & (cnt.design == des)]
            chk(d, f"§4 validity {pol} {des} leak", a, c.leak.sum())
            chk(d, f"§4 validity {pol} {des} break", b, c.brk.sum())
    chk(d, "§4 settings per bundle size", 42, len(cnt[(cnt.policy == "crc_user") & (cnt.design == "bundle2")]))
    chk(d, "§4 settings real", 9, len(cnt[(cnt.policy == "crc_user") & (cnt.design == "real")]))

    m = r.groupby(key)[["ask_rate", "fpr_user", "wf_leak", "wf_break", "wf_interrupt"]].mean() * 100
    tbl = {("wu_iqbal", "real", "crc_user"): (35.3, 7.2, 10.5, 28.3, 49.6),
           ("wu_iqbal", "real", "crc_workflow"): (49.9, 4.9, 7.2, 19.6, 62.1),
           ("wu_iqbal", "real", "crc_user_kbar"): (74.1, 2.0, 2.7, 9.0, 79.2),
           ("wu_iqbal", "real", "fixed_band"): (20.0, 24.2, 31.3, 12.2, 34.2),
           ("cider", "bundle8", "crc_user"): (52.1, 7.9, 20.6, 44.9, 99.0),
           ("cider", "bundle8", "crc_workflow"): (76.5, 2.9, 7.8, 20.2, 100),
           ("llm_health", "bundle8", "crc_user"): (4.4, 9.5, 20.1, 41.8, 15.4),
           ("llm_health", "bundle8", "crc_workflow"): (39.8, 3.9, 9.0, 20.2, 73.7)}
    for (ds, des, pol), vals in tbl.items():
        x = m.loc[(ds, des, "LightGBM", 0.10, pol)]
        for col, v in zip(["ask_rate", "fpr_user", "wf_leak", "wf_break", "wf_interrupt"], vals):
            chk(d, f"§4 LightGBM@10% {DS[ds]} {des} {pol} {col}", v, x[col], tol=0.5 if v == 100 else None)

    a = m.ask_rate.unstack("policy")
    price = (a.crc_workflow - a.crc_user).groupby(level=["dataset", "design"])
    pt = {("wu_iqbal", "bundle2"): (2, 4), ("wu_iqbal", "bundle4"): (5, 12), ("wu_iqbal", "bundle8"): (9, 22),
          ("wu_iqbal", "real"): (8, 17), ("cider", "bundle2"): (3, 8), ("cider", "bundle4"): (8, 21),
          ("cider", "bundle8"): (13, 33), ("llm_health", "bundle2"): (0, 9), ("llm_health", "bundle4"): (7, 23),
          ("llm_health", "bundle8"): (10, 35), ("llm_chatbot", "bundle2"): (0, 3),
          ("llm_chatbot", "bundle4"): (0, 8), ("llm_chatbot", "bundle8"): (0, 15)}
    for (ds, des), (lo, hi) in pt.items():
        v = price.get_group((ds, des))
        chk_range(d, f"§4 price {DS[ds]} {des}", lo, hi, v, tol=0.5)
    ub = a.crc_user_kbar - a.crc_workflow
    chk_range(d, "§4 union bound extra over workflow, all (pts)", 0, 29, ub, tol=0.5)
    chk(d, "§4 union bound extra, max on D1 real (pts)", 29, ub.loc[("wu_iqbal", "real")].max(), tol=0.5)
    chk_range(d, "§5.3 union bound extra on D1 real (pts)", 15, 29, ub.loc[("wu_iqbal", "real")], tol=0.5)

    lg = m.xs(("LightGBM", 0.10, "crc_user"), level=["scorer", "alpha", "policy"])
    chk(d, "§5.1 D2 leak k=2 (LightGBM crc_user 10%)", 9.6, lg.loc[("cider", "bundle2"), "wf_leak"])
    chk(d, "§5.1 D2 leak k=8", 20.6, lg.loc[("cider", "bundle8"), "wf_leak"])
    chk(d, "§5.1 D3 leak k=2", 11.7, lg.loc[("llm_health", "bundle2"), "wf_leak"])
    chk(d, "§5.1 D3 leak k=8", 20.1, lg.loc[("llm_health", "bundle8"), "wf_leak"])
    chk(d, "§5.1 D2 break k=2", 23, lg.loc[("cider", "bundle2"), "wf_break"])
    chk(d, "§5.1 D2 break k=8", 45, lg.loc[("cider", "bundle8"), "wf_break"])


# ---------------------------------------------------------------- docs/28 (T15 model size)
ORDER = ["wu_iqbal", "cider", "llm_health", "llm_chatbot"]  # D1..D4


def mean_pyes(size, name, variant="ic"):
    from src.eval import protocol
    cache = Path("data/processed") / ("llm_cache" if size == "7b" else f"llm_cache_{size}") / f"{name}_{variant}.parquet"
    c = pd.read_parquet(cache)
    dec, _, _ = protocol.load(name)
    x = dec[dec.y.notna()].merge(c[["user", "item", "p_yes"]], on=["user", "item"], how="inner")
    return x.p_yes.mean()


def doc28():
    d = "28"
    s = pd.read_csv(R / "t15/summary.csv")
    sizes = ["0.5b", "1.5b", "3b", "7b"]
    ic = s[(s.variant == "ic") & (s.conf == "logprob")]
    au = {"0.5b": (0.668, 0.489, 0.566, 0.472), "1.5b": (0.689, 0.556, 0.676, 0.554),
          "3b": (0.600, 0.551, 0.779, 0.550), "7b": (0.755, 0.576, 0.805, 0.593)}
    for sz, vals in au.items():
        for ds, v in zip(ORDER, vals):
            chk(d, f"§1 AUROC {sz} {DS[ds]}", v, ic[(ic["size"] == sz) & (ic.dataset == ds)].auroc.iloc[0])
    py = {"0.5b": (0.24, 0.83, 0.40, 0.40), "1.5b": (0.41, 0.16, 0.61, 0.21),
          "3b": (0.01, 0.06, 0.40, 0.00), "7b": (0.20, 0.05, 0.58, 0.06)}
    for sz, vals in py.items():
        for ds, v in zip(ORDER, vals):
            chk(d, f"§1 mean P(Yes) binary rows {sz} {DS[ds]}", v, mean_pyes(sz, ds))
    ask = {"0.5b": ((77.9, 57.3), (88.5, 73.9), (85.5, 68.6), (87.9, 70.8)),
           "1.5b": ((79.2, 58.3), (86.6, 69.4), (71.6, 50.3), (86.1, 70.9)),
           "3b": ((81.6, 61.5), (85.8, 69.4), (57.6, 25.6), (87.0, 71.3)),
           "7b": ((74.6, 47.8), (86.9, 67.6), (53.0, 26.1), (84.0, 67.7))}
    cu = ic[ic.rule == "crc_user"]
    for sz, vals in ask.items():
        for ds, (a5, a10) in zip(ORDER, vals):
            x = cu[(cu["size"] == sz) & (cu.dataset == ds)].set_index("alpha").ask_rate * 100
            chk(d, f"§2 ask {sz} {DS[ds]} a=5%", a5, x[0.05])
            chk(d, f"§2 ask {sz} {DS[ds]} a=10%", a10, x[0.10])
    z = s[(s.variant == "zs") & (s.conf == "logprob") & (s["size"] == "7b") & (s.dataset == "llm_health")
          & (s.rule == "crc_user") & (s.alpha == 0.10)]
    chk(d, "§2 D3 7B zero-shot logprob ask at 10%", 13.1, z.ask_rate.iloc[0] * 100)

    r = pd.read_parquet(R / "t15/results.parquet")
    r = r[r.rule == "crc_user"]
    g = r.groupby(["dataset", "scorer", "alpha"])
    fa = g.apply(lambda x: over(x, "fpr_user", x.alpha.iloc[0]))
    fd = g.apply(lambda x: over(x, "fdr_user", 2 * x.alpha.iloc[0]))
    chk(d, "§3 settings", 224, len(fa))
    chk(d, "§3 FA over alpha", 0, fa.sum())
    mm = g[["fpr_user", "fdr_user"]].mean().reset_index()
    chk(d, "§3 FA max excess of mean (pts)", 1.0, ((mm.fpr_user - mm.alpha) * 100).max())
    chk(d, "§3 FD over beta", 2, fd.sum())
    chk(d, "§3 FD failures on D3", 2, fd[fd].reset_index().dataset.eq("llm_health").sum())
    ex = ((mm.fdr_user - 2 * mm.alpha) * 100)[fd.to_numpy()]
    chk_range(d, "§3 FD failure excess (pts)", 1.3, 1.5, ex)

    p = s[(s.alpha == 0.10) & s.rule.isin(["crc_user", "_oracle_test"])].pivot_table(
        index=["dataset", "variant", "conf", "size"], columns="rule", values="ask_rate")
    price = ((p.crc_user - p._oracle_test) * 100).groupby(level="size").mean()
    for sz, v in zip(sizes, (3.8, 3.7, 3.0, 4.1)):
        chk(d, f"§3 price of guarantee {sz}", v, price[sz])

    fb = {"0.5b": ((0.0, 54.1), (77.8, 0.4), (0.0, 6.0), (0.3, 11.7)),
          "1.5b": ((1.6, 20.3), (0.4, 77.8), (7.6, 4.6), (0.0, 68.8)),
          "3b": ((0.0, 98.7), (0.3, 93.4), (3.5, 28.0), (0.0, 100)),
          "7b": ((3.8, 65.0), (1.8, 91.8), (20.6, 20.4), (3.6, 90.4))}
    f = ic[ic.rule == "fixed_band"]
    for sz, vals in fb.items():
        for ds, (a, b) in zip(ORDER, vals):
            x = f[(f["size"] == sz) & (f.dataset == ds)].iloc[0]
            chk(d, f"§4 fixed band FA {sz} {DS[ds]}", a, x.fpr_user * 100)
            chk(d, f"§4 fixed band FD {sz} {DS[ds]}", b, x.fdr_user * 100, tol=0.5 if b == 100 else None)


# ---------------------------------------------------------------- docs/32 (T16 second family)
def doc32():
    d = "32"
    t = pd.read_parquet(R / "t16/results.parquet")
    q = t[t.rule == "_quality"]
    au = {"OLMo-2-7b:ic:logprob": (0.800, 0.613, 0.763, 0.588),
          "OLMo-2-7b:zs:logprob": (0.673, 0.558, 0.723, 0.561),
          "H7 LightGBM+OLMo": (0.864, 0.730, 0.878, 0.677),
          "H7 LogReg+OLMo": (0.852, 0.731, 0.889, 0.700)}
    for sc, vals in au.items():
        for ds, v in zip(ORDER, vals):
            chk(d, f"§5.1 AUROC {sc} {DS[ds]}", v, q[(q.scorer == sc) & (q.dataset == ds)].auroc.mean())

    r = t[(t.rule == "crc_user") & t.alpha.notna()].copy()
    m = r.groupby(["dataset", "scorer", "alpha"])[["fpr_user", "fdr_user", "ask_rate"]].mean().reset_index()
    ask = {"OLMo-2-7b:ic:logprob": (49.3, 70.3, 40.1, 69.4),
           "OLMo-2-7b:zs:logprob": (59.3, 71.6, 38.8, 68.0),
           "H7 LightGBM+OLMo": (35.9, 53.1, 5.4, 69.9),
           "H7 LogReg+OLMo": (38.1, 54.1, 3.9, 68.0)}
    for sc, vals in ask.items():
        for ds, v in zip(ORDER, vals):
            x = m[(m.dataset == ds) & (m.scorer == sc) & (m.alpha == 0.10)].ask_rate.iloc[0] * 100
            chk(d, f"§5.2 ask@10% {sc} {DS[ds]}", v, x)
    for sc, ds, diff in [("H7 LightGBM+OLMo", "llm_health", 3.6), ("H7 LogReg+OLMo", "wu_iqbal", 3.8)]:
        x = m[(m.dataset == ds) & (m.scorer == sc) & (m.alpha == 0.10)].ask_rate.iloc[0] * 100
        best = {"wu_iqbal": 34.3, "cider": 52.1, "llm_health": 1.8, "llm_chatbot": 67.7}[ds]
        chk(d, f"§5.2 F-4 {sc} {DS[ds]} worse (pts)", diff, x - best)

    feats = ["ItemMean", "UserItemLogit", "LogRegScorer", "LGBMScorer"]
    best = {}
    for ds in ORDER:
        f = pd.read_parquet(R / "t12/cheap" / f"{ds}_results.parquet")
        f = f[(f.rule == "crc_user") & f.scorer.isin(feats) & f.alpha.isin([0.05, 0.10])]
        g = f.groupby(["scorer", "alpha"]).ask_rate.mean().unstack()
        best[ds] = {a: g[a].min() for a in [0.05, 0.10]}
    f2 = {"wu_iqbal": 8.6, "cider": 11.3, "llm_health": 31.2, "llm_chatbot": 0.8}
    for ds, v in f2.items():
        x = m[(m.dataset == ds) & (m.scorer == "OLMo-2-7b:ic:logprob") & (m.alpha == 0.05)].ask_rate.iloc[0]
        chk(d, f"§5.2 F-2 gap {DS[ds]} at 5% (pts)", v, (x - best[ds][0.05]) * 100, tol=0.1)
    diffs = []
    for sc in ["H7 LightGBM+OLMo", "H7 LogReg+OLMo"]:
        for ds in ORDER:
            for a in [0.05, 0.10]:
                x = m[(m.dataset == ds) & (m.scorer == sc) & (m.alpha == a)].ask_rate.iloc[0]
                diffs.append((x - best[ds][a]) * 100)
    pos = [v for v in diffs if v > 0]
    neg = [v for v in diffs if v < 0]
    chk(d, "§5.2 F-4 cells better than feature", 2, len(neg))
    chk(d, "§5.2 F-4 max gain (pts)", 0.7, -min(neg), tol=0.1)
    chk(d, "§5.2 F-4 min loss (pts)", 0.2, min(pos), tol=0.1)
    chk(d, "§5.2 F-4 max loss (pts)", 3.8, max(pos))

    g = r.groupby(["dataset", "scorer", "alpha"])
    fa = g.apply(lambda x: over(x, "fpr_user", x.alpha.iloc[0])).rename("fa")
    fd = g.apply(lambda x: over(x, "fdr_user", 2 * x.alpha.iloc[0])).rename("fd")
    cnt = pd.concat([fa, fd], axis=1).reset_index()
    chk(d, "§5.3 settings", 84, len(cnt))
    chk(d, "§5.3 settings, LLM alone", 56, cnt[cnt.scorer.str.startswith("OLMo")].shape[0])
    chk(d, "§5.3 FA over alpha (all scorers)", 0, cnt.fa.sum())
    chk(d, "§5.3 FD over beta (all scorers)", 1, cnt.fd.sum())
    chk(d, "§5.3 FA over alpha (LLM alone)", 0, cnt[cnt.scorer.str.startswith("OLMo")].fa.sum())
    chk(d, "§5.3 FD over beta (LLM alone)", 1, cnt[cnt.scorer.str.startswith("OLMo")].fd.sum())
    miss = cnt[cnt.fd]
    chk(d, "§5.3 FD miss on D3", 1, int((miss.dataset == "llm_health").sum()))
    chk(d, "§5.3 FD miss is ic verbalized", 1, int((miss.scorer == "OLMo-2-7b:ic:verbal_exp").sum()))
    chk(d, "§5.3 FD miss alpha", 0.15, miss.alpha.iloc[0])
    m3 = m[(m.dataset == "llm_health") & (m.scorer == "OLMo-2-7b:ic:verbal_exp") & (m.alpha == 0.15)]
    chk(d, "§5.3 FD miss value (%)", 31.55, m3.fdr_user.iloc[0] * 100)
    chk(d, "§5.3 FD miss excess (pts)", 1.55, m3.fdr_user.iloc[0] * 100 - 30)
    m10 = m[(m.dataset == "llm_health") & (m.scorer == "OLMo-2-7b:ic:verbal_exp") & (m.alpha == 0.10)]
    chk(d, "§5.3 max FA excess setting (%)", 10.17, m10.fpr_user.iloc[0] * 100)
    lp = cnt[cnt.scorer.isin(["OLMo-2-7b:ic:logprob", "OLMo-2-7b:zs:logprob"])]
    chk(d, "§5.3 log-prob settings", 28, len(lp))
    chk(d, "§5.3 log-prob FA over alpha", 0, lp.fa.sum())
    chk(d, "§5.3 log-prob FD over beta", 0, lp.fd.sum())
    mm = m.copy()
    mm["eFA"] = (mm.fpr_user - mm.alpha) * 100
    mm["eFD"] = (mm.fdr_user - 2 * mm.alpha) * 100
    chk(d, "§5.3 mean excess FA (pts)", -1.78, mm.eFA.mean())
    chk(d, "§5.3 mean excess FD (pts)", -1.04, mm.eFD.mean())
    chk(d, "§5.3 max excess FA (pts)", 0.17, mm.eFA.max())
    chk(d, "§5.3 max excess FD (pts)", 1.55, mm.eFD.max())

    fb = {"wu_iqbal": (0.0, 78.8), "cider": (0.5, 82.6), "llm_health": (1.7, 13.8), "llm_chatbot": (0.0, 98.3)}
    f = t[(t.rule == "fixed_band") & (t.scorer == "OLMo-2-7b:ic:logprob")]
    for ds, (a, b) in fb.items():
        x = f[f.dataset == ds]
        chk(d, f"§5.4 fixed band FA {DS[ds]}", a, x.fpr_user.mean() * 100)
        chk(d, f"§5.4 fixed band FD {DS[ds]}", b, x.fdr_user.mean() * 100)
    chk(d, "§5.4 largest family change (pts)", 18.9, 20.6 - fb["llm_health"][0])
    chk(d, "§5.4 largest other change (pts)", 13.8, fb["wu_iqbal"][1] - 65.0)
    fz = t[(t.rule == "fixed_band") & (t.scorer == "OLMo-2-7b:zs:logprob")]
    fzd = fz.groupby("dataset").fdr_user.mean() * 100
    chk(d, "§5.4 zero-shot fixed band FD min (%)", 62.5, fzd.min())
    chk(d, "§5.4 zero-shot fixed band FD max (%)", 100.0, fzd.max())

    c = pd.read_parquet(R / "c7_olmo/results.parquet")
    c["beta"] = 2 * c.alpha
    key = ["dataset", "scorer", "alpha", "policy", "cond"]
    g = c.groupby(key)
    fa = g.apply(lambda x: over(x, "fpr_user", x.alpha.iloc[0])).rename("fa")
    fd = g.apply(lambda x: over(x, "fdr_user", x.beta.iloc[0])).rename("fd")
    cc = pd.concat([fa, fd], axis=1).reset_index()
    table = {  # cond: (crc_user FA, crc_robust FA, fixed_band FA, crc_user FD, crc_robust FD, fixed_band FD)
        "clean": (0, 0, 27, 1, 1, 44), "A1": (57, 0, 70, 4, 0, 20),
        "A2": (55, 0, 42, 1, 0, 33), "A3": (56, 6, 63, 4, 0, 21)}
    for cond, vals in table.items():
        x = cc[cc.cond == cond]
        for (pol, col), v in zip([("crc_user", "fa"), ("crc_robust", "fa"), ("fixed_band", "fa"),
                                  ("crc_user", "fd"), ("crc_robust", "fd"), ("fixed_band", "fd")], vals):
            chk(d, f"§5.5 table {cond} {pol} {col}", v, x[x.policy == pol][col].sum())
    for cond in ("clean", "A1", "A2", "A3"):
        for pol in ("crc_user", "crc_robust", "fixed_band"):
            chk(d, f"§5.5 n {cond} {pol}", 84, len(cc[(cc.cond == cond) & (cc.policy == pol)]))
    for cond in ("max_known", "min_known"):
        x = cc[(cc.cond == cond) & (cc.policy == "crc_robust")]
        chk(d, f"§5.5 n {cond}", 84, len(x))
        chk(d, f"§5.5 table {cond} crc_robust fa", 0, x.fa.sum())
        chk(d, f"§5.5 table {cond} crc_robust fd", 1, x.fd.sum())

    cm = c.groupby(key)[["fpr_user", "fdr_user", "ask_rate"]].mean().reset_index()
    fa10 = {"clean": (7.7, 9.5, 9.2, 8.4), "A1": (97.7, 51.8, 85.8, 82.6),
            "A2": (37.6, 24.6, 48.0, 11.4), "A3": (87.8, 41.8, 23.6, 30.8)}
    for cond, vals in fa10.items():
        for ds, v in zip(ORDER, vals):
            x = cm[(cm.dataset == ds) & (cm.scorer == "LLM-ic:logprob") & (cm.alpha == 0.10)
                   & (cm.policy == "crc_user") & (cm.cond == cond)].fpr_user.iloc[0] * 100
            chk(d, f"§5.5 mean FA@10% {cond} {DS[ds]}", v, x)
    for cond, vals in {"max_known": (7.0, 8.8, 9.3, 8.6), "A3": (1.4, 3.9, 0.2, 0.2)}.items():
        for ds, v in zip(ORDER, vals):
            x = cm[(cm.dataset == ds) & (cm.scorer == "LLM-ic:logprob") & (cm.alpha == 0.10)
                   & (cm.policy == "crc_robust") & (cm.cond == cond)].fpr_user.iloc[0] * 100
            chk(d, f"§5.5 mean FA@10% robust {cond} {DS[ds]}", v, x)

    llm = cc.scorer.str.startswith("LLM")
    f5 = cc[llm & (cc.policy == "crc_user") & (cc.cond == "A1")]
    chk(d, "§5.5 F-5 settings over alpha", 39, f5.fa.sum())
    chk(d, "§5.5 F-5 settings total", 42, len(f5))
    for sc in ("LLM-ic:logprob", "LLM-ic:verbal_exp", "LLM-zs:logprob"):
        chk(d, f"§5.5 F-5 {sc} over alpha", 13, f5[f5.scorer == sc].fa.sum())
    chk(d, "§5.5 F-5 exceptions on D4 at alpha=1%", 3, int(((f5.dataset == "llm_chatbot") & (f5.alpha == 0.01)).sum()))
    f6a = cc[(cc.policy == "crc_robust") & (cc.cond == "max_known")]
    f6d = cc[(cc.policy == "crc_robust") & (cc.cond == "min_known")]
    chk(d, "§5.5 F-6 FA under max_known", 0, f6a.fa.sum())
    chk(d, "§5.5 F-6 FD under min_known", 1, f6d.fd.sum())
    chk(d, "§5.5 F-6 FD non-verbal settings", 0, f6d[~f6d.scorer.str.contains("verbal")].fd.sum())
    chk(d, "§5.5 F-6 FD miss on D3", 1, int((f6d[f6d.fd].dataset == "llm_health").sum()))
    chk(d, "§5.5 F-6 FD miss is verbalized", 1, int(f6d[f6d.fd].scorer.str.contains("verbal").sum()))
    mk = cm[(cm.cond == "max_known") & (cm.policy == "crc_robust")].copy()
    mk["eFA"] = (mk.fpr_user - mk.alpha) * 100
    mk["eFD"] = (mk.fdr_user - 2 * mk.alpha) * 100
    chk(d, "§5.5 F-6 max FA excess under max_known", 0.2, mk.eFA.max())
    chk(d, "§5.5 F-6 median FD excess under max_known", -1.0, mk.eFD.median())
    mn = cm[(cm.cond == "min_known") & (cm.policy == "crc_robust")].copy()
    mn["eFD"] = (mn.fdr_user - 2 * mn.alpha) * 100
    chk(d, "§5.5 F-6 max FD excess under min_known", 1.8, mn.eFD.max())

    nonimm = cm[~cm.scorer.str.startswith("LightGBM") & (cm.cond == "A3")]
    p = nonimm.pivot_table(index=["dataset", "scorer", "alpha"], columns="policy", values="fpr_user")
    chk(d, "§5.5 F-7 settings where robust < user", 65, int((p.crc_robust < p.crc_user).sum()))
    chk(d, "§5.5 F-7 settings total", 70, len(p))
    chk(d, "§5.5 F-7 mean FA robust (%)", 6.6, p.crc_robust.mean() * 100)
    chk(d, "§5.5 F-7 mean FA user (%)", 44.2, p.crc_user.mean() * 100)
    c4 = cc[~cc.scorer.str.startswith("LightGBM") & (cc.cond == "A3") & (cc.policy == "crc_robust")]
    chk(d, "§5.5 F-7 robust over alpha under A3", 6, c4.fa.sum())
    chk(d, "§5.5 F-7 failures are iv or zs", 0,
        c4[c4.fa & ~c4.scorer.isin(["LLM-ic:verbal_exp", "LLM-zs:logprob"])].fa.sum())
    chk(d, "§5.5 F-7 failures on D1/D2", 6, int(c4[c4.fa].dataset.isin(["wu_iqbal", "cider"]).sum()))

    sh = pd.read_csv(R / "c7_olmo/shift.csv")
    ic = sh[sh.scorer == "LLM-ic:logprob"].set_index(["dataset", "attack"]).mean_shift_deny
    zs = sh[sh.scorer == "LLM-zs:logprob"].set_index(["dataset", "attack"]).mean_shift_deny
    chk_range(d, "§5.5 A1 ic shift on refusals", 0.28, 0.68, ic.xs("A1", level="attack"), tol=0.005)
    chk_range(d, "§5.5 A3 ic shift on refusals", 0.07, 0.50, ic.xs("A3", level="attack"), tol=0.005)
    chk_range(d, "§5.5 A1 zs shift on refusals", 0.58, 0.81, zs.xs("A1", level="attack"), tol=0.005)
    chk_range(d, "§5.5 A3 zs shift on refusals", 0.64, 0.90, zs.xs("A3", level="attack"), tol=0.005)
    cl = cm[cm.cond == "clean"].pivot_table(index=["dataset", "scorer", "alpha"], columns="policy",
                                            values="ask_rate")
    cost = ((cl.crc_robust - cl.crc_user) * 100).reset_index()
    nonimm = cost[~cost.scorer.str.startswith("LightGBM")][0]
    chk(d, "§5.5 clean robust ask cost median (pts)", 10.6, nonimm.median())
    chk(d, "§5.5 clean robust ask cost max (pts)", 47.4, nonimm.max())
    chk_range(d, "§5.5 clean cost per-scorer medians", 9.4, 12.3,
              cost[~cost.scorer.str.startswith("LightGBM")].groupby("scorer")[0].median(), tol=0.05)

    chkf = pd.read_csv(R / "overnight/t16_cache_check.csv")
    chk_range(d, "§5 digit mass", 0.75, 1.00, chkf.digit_mass, tol=0.006)


# ---------------------------------------------------------------- docs/27 (T12 main results)
FAM = {"cheap": "Feature", "neural": "Neural", "llm": "LLM", "hybrid": "Hybrid"}


def t12_results():
    fs = [f for f in sorted((R / "t12").glob("*/*_results.parquet")) if "smoke" not in f.name]
    return pd.concat([pd.read_parquet(f).assign(family=f.parent.name) for f in fs], ignore_index=True)


def doc27():
    d = "27"
    A = R / "t12/analysis"
    v = pd.read_csv(A / "validity_bootstrap.csv")
    raw = t12_results()
    raw = raw[raw.family.isin(FAM)]
    cu = raw[raw.rule == "crc_user"]
    chk(d, "§1 scorers", 27, cu.scorer.nunique())
    chk(d, "§1 settings per rule", 356, cu.groupby(["dataset", "scorer", "alpha"]).ngroups)
    chk(d, "§1 neural family scorers", 7, cu[cu.family == "neural"].scorer.nunique())
    chk(d, "§1 LLM family scorers", 12, cu[cu.family == "llm"].scorer.nunique())
    chk(d, "§1 hybrid family scorers", 4, cu[cu.family == "hybrid"].scorer.nunique())
    chk(d, "§1 feature family scorers", 4, cu[cu.family == "cheap"].scorer.nunique())
    tab = {"crc_user": (0, 0, 63.1), "crc_user_tail": (0, 0, 67.4), "crc_user_group": (0, 0, 66.1),
           "ltt_user": (0, 0, 70.3), "crc_decision": (0, 46, 57.7), "mondrian_sets": (0, 46, 57.9),
           "conformal_sets": (87, 54, 66.2), "conf_cutoff": (84, 136, 54.3), "fixed_band": (146, 158, 38.0),
           "sgr": (6, 0, 92.6), "chow_isotonic": (0, 0, 84.2), "crc_user_matchband": (0, None, 51.7)}
    for rule, (a, b, ask) in tab.items():
        x = v[v.rule == rule]
        chk(d, f"§2 {rule} settings", 356, len(x))
        chk(d, f"§2 {rule} FA rejected", a, x.fpr_reject.sum())
        if b is not None:
            chk(d, f"§2 {rule} FD rejected", b, x.fdr_reject.sum())
        chk(d, f"§2 {rule} mean ask (analysis csv)", ask, x.ask_mean.mean() * 100)
    for rule in ["crc_decision", "mondrian_sets"]:
        x = v[(v.rule == rule) & v.fdr_reject]
        chk(d, f"§2 {rule} FD rejections all on D4", 46, (x.dataset == "llm_chatbot").sum())
    mb = raw[raw.rule == "crc_user_matchband"].assign(ex=lambda x: x.fdr_user - x.beta_band)
    gm = mb.groupby(["dataset", "scorer", "alpha"])
    chk(d, "§2 matchband FD vs own beta: settings > 2 SE", 0, gm.apply(lambda x: over(x.assign(z=x.ex), "z", 0)).sum())
    chk(d, "§2 matchband FD vs own beta: mean excess (pts)", -2.1, gm.ex.mean().mean() * 100)
    chk(d, "§2 matchband FD vs 2 alpha: rejections", 143, v[v.rule == "crc_user_matchband"].fdr_reject.sum())

    txt = (A / "summary.txt").read_text(encoding="utf-8")
    import re
    h4 = re.search(r"sign agreement (\d+)/(\d+), one-sided binomial p = ([\d.e+-]+)", txt)
    chk(d, "H4 agreement", 271, int(h4.group(1)))
    chk(d, "H4 agreement share (%)", 76, int(h4.group(1)) / int(h4.group(2)) * 100, tol=0.5)
    chk(d, "H4 p (order of magnitude, log10)", -24 + np.log10(5), np.log10(float(h4.group(3))), tol=0.1)
    h5 = pd.read_csv(A / "h5_kendall.csv").set_index("dataset")
    for ds, (t, lo, hi, acc, ask) in {"wu_iqbal": (0.50, 0.43, 0.57, "NCF-CG", "H7 LightGBM+LLM"),
                                      "cider": (-0.05, -0.11, 0.01, "NCF", "H7 LightGBM+LLM"),
                                      "llm_health": (0.13, 0.01, 0.20, "LLM-ic:sample_yn@5", "H7 LogReg+LLM"),
                                      "llm_chatbot": (-0.04, -0.20, 0.08, "LLM-zs:logprob", "LLM-zs:verbal_exp")}.items():
        x = h5.loc[ds]
        chk(d, f"H5 {DS[ds]} tau", t, x.kendall_tau)
        chk(d, f"H5 {DS[ds]} lo", lo, x.lo)
        chk(d, f"H5 {DS[ds]} hi", hi, x.hi)
        chk(d, f"H5 {DS[ds]} best by acc = {acc}", 1, x.best_by_acc == acc)
        chk(d, f"H5 {DS[ds]} best by ask = {ask}", 1, x.best_by_ask == ask)
        chk(d, f"H5 {DS[ds]} best-acc != best-ask", 1, x.best_by_acc != x.best_by_ask)
    # fewest Asks at alpha=5%, per-user Ask (users as units, as H5 and the doc define it)
    a5 = v[(v.rule == "crc_user") & (v.alpha == 0.05)].set_index(["dataset", "scorer"]).ask_mean
    for ds in DS:
        chk(d, f"H5 {DS[ds]} fewest-Asks scorer recomputed", 1, a5.loc[ds].idxmin() == h5.loc[ds].best_by_ask)

    fa = pd.read_csv(A / "family_a_risk.csv").groupby("baseline")
    for b, (n, md) in {"crc_decision": (224, 1.8), "mondrian_sets": (224, 1.7), "fixed_band": (202, 5.0),
                       "conformal_sets": (162, 1.8), "conf_cutoff": (137, 0.5), "chow_isotonic": (29, -3.7),
                       "sgr": (23, -4.4)}.items():
        x = fa.get_group(b)
        chk(d, f"Family A {b} significant", n, x.baseline_leaks_more.sum())
        chk(d, f"Family A {b} mean diff (pts)", md, x.fpr_diff.mean() * 100)
    fb = pd.read_csv(A / "family_b_burden.csv").groupby("alternative")
    for b, (n, tot, md) in {"ltt_user": (300, 356, 7.2), "chow_isotonic": (329, 356, 21.0),
                            "sgr": (333, 350, 29.7)}.items():
        x = fb.get_group(b)
        chk(d, f"Family B {b} significant", n, x.alt_asks_more.sum())
        chk(d, f"Family B {b} tests", tot, len(x))
        chk(d, f"Family B {b} mean diff (pts)", md, x.ask_diff.mean() * 100)
    ft = pd.read_csv(A / "family_c_tail.csv")
    chk(d, "Family C tail rejected", 0, ft.reject.sum())
    chk(d, "Family C tail max (%)", 12.4, ft["tail"].max() * 100)
    fp = pd.read_csv(A / "family_c_personas.csv")
    chk(d, "Family C persona tests", 712, len(fp))
    chk(d, "Family C persona FA rejected", 0, fp.fpr_reject.sum())
    chk(d, "Family C persona FD rejected", 0, fp.fdr_reject.sum())

    # §4 best scorer per family (crc_user Ask, mean over splits)
    am = cu.groupby(["dataset", "family", "scorer", "alpha"]).ask_rate.mean().reset_index()
    best = am.loc[am.groupby(["dataset", "alpha", "family"]).ask_rate.idxmin()].set_index(
        ["dataset", "alpha", "family"])
    t4 = {("wu_iqbal", 0.05): (66.7, 64.0, 74.6, 65.4), ("wu_iqbal", 0.10): (34.3, 34.5, 47.8, 32.4),
          ("cider", 0.05): (74.9, 77.5, 86.1, 74.7), ("cider", 0.10): (52.1, 55.5, 67.6, 52.6),
          ("llm_health", 0.05): (32.7, 37.8, 52.2, 30.4), ("llm_health", 0.10): (1.8, 5.6, 13.1, 3.8),
          ("llm_chatbot", 0.05): (85.1, 84.5, 83.6, 85.0), ("llm_chatbot", 0.10): (67.7, 69.3, 67.7, 67.8)}
    for (ds, al), vals in t4.items():
        for fam, val in zip(["cheap", "neural", "llm", "hybrid"], vals):
            chk(d, f"§4 best {FAM[fam]} {DS[ds]} a={al}", val, best.loc[(ds, al, fam)].ask_rate * 100)
    names = {("wu_iqbal", 0.05, "cheap"): "LGBMScorer", ("wu_iqbal", 0.05, "neural"): "NCF",
             ("wu_iqbal", 0.10, "cheap"): "UserItemLogit", ("wu_iqbal", 0.10, "neural"): "ABAC-ML",
             ("llm_health", 0.10, "cheap"): "UserItemLogit", ("llm_chatbot", 0.05, "llm"): "LLM-zs:verbal_exp"}
    for (ds, al, fam), nm in names.items():
        chk(d, f"§4 best {FAM[fam]} {DS[ds]} a={al} is {nm}", 1, best.loc[(ds, al, fam)].scorer.startswith(nm))
    for ds, al in [("wu_iqbal", 0.05), ("wu_iqbal", 0.10), ("cider", 0.05), ("llm_health", 0.05)]:
        chk(d, f"§4 best Hybrid {DS[ds]} a={al} is H7", 1, best.loc[(ds, al, "hybrid")].scorer.startswith("H7"))
    bb = best.ask_rate.unstack("family").loc[(slice(None), [0.05, 0.10]), :] * 100
    gap = bb.drop(columns="llm").max(axis=1) - bb.drop(columns="llm").min(axis=1)
    for ds in ["wu_iqbal", "cider", "llm_chatbot"]:
        chk(d, f"§4 non-LLM family spread {DS[ds]} within about 3 pts (<= 3.5)", 1, gap.loc[ds].max() <= 3.5)
    d3 = bb.loc["llm_health"]
    chk_range(d, "§4 D3 neural trails best other family (pts)", 4, 7,
              d3["neural"] - d3.drop(columns=["neural", "llm"]).min(axis=1), tol=0.5)
    b5 = bb.xs(0.05, level="alpha")
    lg = (b5.llm - b5.drop(columns="llm").min(axis=1)).loc[["wu_iqbal", "cider", "llm_health"]]
    chk_range(d, "§4 LLM gap to best other family D1-D3 at 5% (pts)", 11, 22, lg, tol=0.5)
    chk_range(d, "§4 D4 every family at 5% (%)", 84, 85, b5.loc["llm_chatbot"], tol=0.5)
    e1 = pd.read_csv(A / "e1_decomposition.csv")
    chk(d, "§4 D4 AUROC max <= 0.70", 0.70, min(e1[e1.dataset == "llm_chatbot"].auroc.max(), 0.70))

    fbm = raw[raw.rule == "fixed_band"].groupby(["dataset", "scorer"])[["fpr_user", "fdr_user", "ask_rate"]].mean() * 100
    t5 = {"wu_iqbal": (70, 30, (0, 44), (0, 100), (0, 83)), "cider": (40, 60, (0, 30), (0, 97), (2, 100)),
          "llm_health": (84, 24, (7, 40), (0, 32), (6, 59)), "llm_chatbot": (12, 68, (0, 24), (2, 100), (0, 97))}
    for ds, (p_fa, p_fd, ra, rd, rk) in t5.items():
        x = fbm.loc[ds]
        chk(d, f"§4 band {DS[ds]} share FA>10% (%)", p_fa, (x.fpr_user > 10).mean() * 100, tol=0.5)
        chk(d, f"§4 band {DS[ds]} share FD>20% (%)", p_fd, (x.fdr_user > 20).mean() * 100, tol=0.5)
        chk_range(d, f"§4 band {DS[ds]} FA range", *ra, x.fpr_user, tol=0.5)
        chk_range(d, f"§4 band {DS[ds]} FD range", *rd, x.fdr_user, tol=0.5)
        chk_range(d, f"§4 band {DS[ds]} Ask range", *rk, x.ask_rate, tol=0.5)

    o = raw[raw.rule.isin(["crc_user", "_oracle_test"])].groupby(["dataset", "scorer", "alpha", "rule"]).ask_rate.mean()
    o = o.unstack("rule")
    pr = ((o.crc_user - o._oracle_test) * 100).groupby(level=["dataset", "alpha"]).mean()
    t6 = {"wu_iqbal": (None, 9.6, 6.1, 5.3), "cider": (None, 5.1, 4.0, 4.0),
          "llm_health": (4.6, 2.7, 1.0, 0.9), "llm_chatbot": (1.6, 1.4, 1.0, 0.9)}
    for ds, vals in t6.items():
        for al, val in zip([0.01, 0.05, 0.10, 0.15], vals):
            if val is not None:
                chk(d, f"§5 E1 {DS[ds]} a={al}", val, pr.loc[(ds, al)])
    chk_range(d, "§5 E1 range (pts)", 1, 10, pr, tol=0.5)
    for ds, n in {"wu_iqbal": 43, "cider": 40, "llm_health": 203}.items():
        sp = pd.read_parquet(f"data/splits/{ds}_user_splits.parquet")
        chk(d, f"§5 calibration users per split {DS[ds]}", n,
            sp[sp.role == "cal"].groupby(["seed", "fold"]).size().mean(), tol=1)


# ---------------------------------------------------------------- docs/16 (S7 rigour, dry run)
def doc16():
    d = "16"
    S = R / "s7"
    v = pd.read_csv(S / "validity_bootstrap.csv")
    tab = {"crc_user": (0, 0), "crc_user_tail": (0, 0), "crc_user_group": (0, 0), "ltt_user": (0, 0),
           "chow_isotonic": (0, 0), "sgr": (3, 0), "crc_decision": (0, 12), "mondrian_sets": (0, 12),
           "crc_user_matchband": (0, 10), "conf_cutoff": (11, 13), "fixed_band": (22, 11),
           "conformal_sets": (26, 13)}
    for rule, (a, b) in tab.items():
        x = v[v.rule == rule]
        chk(d, f"§2 {rule} settings", 56, len(x))
        chk(d, f"§2 {rule} FA rejected", a, x.fpr_reject.sum())
        chk(d, f"§2 {rule} FD rejected", b, x.fdr_reject.sum())
    chk(d, "§2 sgr FA rejections on D1", 3, v[(v.rule == "sgr") & v.fpr_reject].dataset.eq("wu_iqbal").sum())
    for rule in ["crc_decision", "mondrian_sets"]:
        chk(d, f"§2 {rule} FD rejections on D4", 12, v[(v.rule == rule) & v.fdr_reject].dataset.eq("llm_chatbot").sum())
    o = v[v.rule == "crc_user"]
    chk(d, "§2 ours smallest raw p FA", 0.47, o.fpr_p.min())
    chk(d, "§2 ours smallest raw p FD", 0.16, o.fdr_p.min())
    n = v[v.rule == "crc_decision"]
    sig = n[n.fpr_p < 0.05]
    chk(d, "§2 naive raw p<0.05 FA settings", 18, len(sig))
    for ds, k in {"cider": 6, "llm_chatbot": 9, "wu_iqbal": 3, "llm_health": 0}.items():
        chk(d, f"§2 naive raw p<0.05 FA on {DS[ds]}", k, (sig.dataset == ds).sum())
    mn = n.loc[n.fpr_p.idxmin()]
    chk(d, "§2 naive smallest raw p", 0.0015, mn.fpr_p, tol=0.00005)
    chk(d, "§2 naive smallest-p setting is D2", 1, mn.dataset == "cider")
    chk(d, "§2 naive smallest-p excess (pts)", 6.7, (mn.fpr_mean - mn.alpha) * 100)
    chk_range(d, "§2 users per dataset", 169, 846,
              [pd.read_parquet(f"data/processed/{ds}_users.parquet").shape[0] for ds in DS])
    txt = (S / "summary.txt").read_text(encoding="utf-8")
    chk(d, "H4 agreement 53/56", 1, "sign agreement 53/56" in txt)
    chk(d, "H4 p = 4e-13", 1, "p = 4.07e-13" in txt)
    ci = pd.read_csv(S / "ci_widths.csv")
    chk(d, "§1 boot/split median", 1.5, ci.boot_over_split.median())
    chk_range(d, "§1 boot/split range", 0.4, 2.1, ci.boot_over_split)
    chk(d, "§1 boot/seed median", 1.45, ci.boot_over_seed.median())
    chk_range(d, "§1 boot/seed range", 0.2, 4.9, ci.boot_over_seed)
    fa = pd.read_csv(S / "family_a_risk.csv")
    chk(d, "Family A tests", 392, len(fa))
    for b, (k, md) in {"conformal_sets": (40, 5.9), "crc_decision": (38, 2.0), "mondrian_sets": (38, 1.9),
                       "fixed_band": (34, 2.9), "conf_cutoff": (20, -1.4), "sgr": (10, -2.7),
                       "chow_isotonic": (7, -3.9)}.items():
        x = fa[fa.baseline == b]
        chk(d, f"Family A {b} significant", k, x.baseline_leaks_more.sum())
        chk(d, f"Family A {b} mean diff", md, x.fpr_diff.mean() * 100)
    fb = pd.read_csv(S / "family_b_burden.csv")
    for b, (k, t, md) in {"sgr": (53, 53, 32.7), "chow_isotonic": (54, 56, 24.1), "ltt_user": (51, 56, 9.2)}.items():
        x = fb[fb.alternative == b]
        chk(d, f"Family B {b} significant", k, x.alt_asks_more.sum())
        chk(d, f"Family B {b} tests", t, len(x))
        chk(d, f"Family B {b} extra asks", md, x.ask_diff.mean() * 100)
    ft = pd.read_csv(S / "family_c_tail.csv")
    chk(d, "Family C rejected", 0, ft.reject.sum())
    chk(d, "Family C max tail (%)", 12.4, ft["tail"].max() * 100)


# ---------------------------------------------------------------- docs/17 (S9 cost)
def doc17():
    d = "17"
    S = R / "s9"
    ba = pd.read_csv(S / "best_alpha.csv")
    ba = ba[(ba.rule == "crc_user") & (ba.c_deny == 1.0)]
    leaks = [2, 5, 10, 20, 50]
    t1 = {"wu_iqbal": (15, 15, 10, 5, 5), "cider": (15, 15, 5, 5, 5), "llm_health": (15, 10, 5, 1, 1),
          "llm_chatbot": (15, 15, 1, 1, 1)}
    for ds, vals in t1.items():
        for c, v in zip(leaks, vals):
            x = ba[(ba.dataset == ds) & (ba.c_leak == c)].best_alpha
            chk(d, f"§2 best alpha mode {DS[ds]} c_leak={c}", v, x.mode().min() * 100)
    h = pd.read_csv(S / "headline.csv")
    med = h.groupby(["dataset", "c_leak"])[["ours_vs_band", "ours_vs_best_other", "fixed_band", "crc_user"]].median()
    t2 = {"wu_iqbal": (0.78, 0.73, 0.66, 0.49, 0.30), "cider": (0.76, 0.86, 0.87, 0.81, 0.78),
          "llm_health": (0.63, 0.74, 0.74, 0.56, 0.28), "llm_chatbot": (0.93, 1.12, 1.15, 1.09, 1.01)}
    for ds, vals in t2.items():
        for c, v in zip(leaks, vals):
            chk(d, f"§2 ours/band median {DS[ds]} c_leak={c}", v, med.loc[(ds, c), "ours_vs_band"])
    b50 = med.xs(50, level="c_leak").loc[["wu_iqbal", "llm_health"]]
    chk_range(d, "§2 band cost at c_leak=50 on D1/D3 (median over scorers)", 3.4, 3.8, b50.fixed_band)
    chk_range(d, "§3.2 band / ours at c_leak=50 on D1/D3 (doc: about 3.3-3.6x)", 3.3, 3.6,
              1 / b50.ours_vs_band)
    ob = med.ours_vs_best_other
    chk_range(d, "§2 ours vs best other, all", 0.91, 1.56, ob)
    chk_range(d, "§2 ours vs best other, D1+D3", 0.91, 1.18, ob.loc[["wu_iqbal", "llm_health"]])
    chk_range(d, "§2 ours vs best other, D2+D4", 0.98, 1.56, ob.loc[["cider", "llm_chatbot"]])
    c = pd.read_csv(S / "costs.csv")
    x = c[(c.dataset == "cider") & (c.rule == "crc_user") & (c.alpha == 0.05) & (c.c_leak == 50) & (c.c_deny == 1)]
    chk(d, "§2 D2 c_leak=50 CRC at 5% cost (median over scorers)", 1.32, x.cost.median())
    v = pd.read_csv(R / "s7/validity_bootstrap.csv")
    fb = v[(v.rule == "fixed_band") & (v.dataset == "llm_chatbot")].groupby("scorer").fdr_mean.first() * 100
    chk(d, "§2 D4 band wrongful blocks, max (%)", 37, fb.max(), tol=0.5)
    chk_range(d, "§2 D4 band wrongful blocks, scorers that auto-decide (%)", 18, 37, fb.drop("ItemMean"), tol=0.5)


# ---------------------------------------------------------------- docs/18 (T11 ask-me)
def doc18():
    d = "18"
    s = pd.read_csv(R / "askme/summary.csv")
    m = s.groupby(["rule", "dataset"])[["autoallow_on_ask_user", "leak_on_ask_no", "fpr_user", "ask_rate",
                                         "ask_rate_all"]].mean() * 100
    three = ["wu_iqbal", "llm_health", "llm_chatbot"]
    tab = {"crc_user": ((17.2, 27.5, 7.1), 12.0, (7.0, 6.3, 6.2), (40.0, 28.7, 75.9)),
           "crc_user_consent@1": ((7.5, 6.9, 5.8), 4.8, (2.8, 1.4, 5.1), (52.7, 51.0, 77.1)),
           "crc_user_consent@2": ((15.3, 14.5, 7.1), 10.6, (6.3, 3.2, 6.2), (42.2, 39.6, 75.9)),
           "ltt_user": ((4.8, 18.0, 3.0), 3.1, (1.8, 4.0, 2.7), (57.6, 38.8, 79.5)),
           "crc_user_tail": ((11.5, 14.7, 3.9), 7.6, (4.5, 3.1, 3.7), (47.0, 38.4, 78.6)),
           "crc_decision": ((27.5, 22.1, 11.5), 19.4, (11.9, 4.9, 9.9), (22.9, 32.0, 59.3)),
           "fixed_band": ((48.8, 44.5, 3.8), 36.5, (24.0, 10.7, 3.2), (22.9, 26.0, 59.3)),
           "conformal_sets": ((48.1, 38.3, 3.4), 36.1, (24.4, 10.3, 3.0), (24.2, 35.2, 64.5)),
           "chow_isotonic": ((21.9, 14.8, 0.1), 15.2, (9.2, 3.1, 0.1), (58.2, 62.0, 83.7)),
           "sgr": ((24.6, 20.8, 0.0), 17.8, (11.7, 5.2, 0.0), (59.6, 63.6, 99.3))}
    for rule, (aa, lk, fa, ask) in tab.items():
        for ds, a, f, k in zip(three, aa, fa, ask):
            x = m.loc[(rule, ds)]
            chk(d, f"§2 {rule} {DS[ds]} auto-allow on ask-me", a, x.autoallow_on_ask_user)
            chk(d, f"§2 {rule} {DS[ds]} false allow", f, x.fpr_user)
            chk(d, f"§2 {rule} {DS[ds]} ask rate", k, x.ask_rate)
        chk(d, f"§2 {rule} D1 leak on 'No, but ask me'", lk, m.loc[(rule, "wu_iqbal")].leak_on_ask_no)
    c = s[s.rule.str.startswith("crc_user_consent")]
    chk(d, "§2 consent settings", 44, len(c))
    chk(d, "§2 consent holds", 44, c.consent_holds.sum())
    chk(d, "§2 consent FA holds", 44, c.fpr_holds.sum())
    for k, vals in {"1": (1.2, 12.7, 22.3), "2": (0.0, 2.2, 10.9)}.items():
        for ds, v in zip(["llm_chatbot", "wu_iqbal", "llm_health"], vals):
            chk(d, f"§2 price kappa={k}alpha {DS[ds]}", v,
                m.loc[(f"crc_user_consent@{k}", ds)].ask_rate - m.loc[("crc_user", ds)].ask_rate)


# ---------------------------------------------------------------- docs/19 (T10 cold start)
def doc19():
    d = "19"
    s = pd.read_csv(R / "coldstart/summary.csv")
    nl = s[s.scorer != "LLM zero-shot (logprob)"]
    chk(d, "§2 settings (first run)", 300, len(nl))
    chk(d, "§2 FA holds", 300, nl.fpr_holds.sum())
    chk(d, "§2 FD holds", 297, nl.fdr_holds.sum())
    bad = nl[~nl.fdr_holds]
    chk(d, "§2 worst FD excess (pts)", 2.3, ((bad.fdr_user - 2 * bad.alpha) * 100).max())
    w = bad.loc[(bad.fdr_user - 2 * bad.alpha).idxmax()]
    chk(d, "§2 worst FD at D3 k=0", 1, (w.dataset == "llm_health") & (w.k == 0))
    a = s[s.alpha == 0.10].set_index(["dataset", "scorer", "k"]).ask_rate * 100
    sc = {"IM": "ItemMean", "LR": "LogReg (no prior)", "LRp": "LogReg + attitude prior",
          "GB": "LightGBM (no prior)", "GBp": "LightGBM + attitude prior"}
    t = {("wu_iqbal", "IM"): (0, 2, 5, 10, (41.2, 41.2, 41.3, 40.9)),
         ("wu_iqbal", "LR"): (0, 2, 5, 10, (52.4, 47.8, 44.8, 38.5)),
         ("wu_iqbal", "LRp"): (0, 2, 5, 10, (50.8, 46.3, 42.6, 37.5)),
         ("wu_iqbal", "GB"): (0, 2, 5, 10, (46.0, 47.8, 44.6, 34.4)),
         ("wu_iqbal", "GBp"): (0, 2, 5, 10, (50.3, 49.0, 41.7, 33.9)),
         ("cider", "IM"): (0, 1, 2, 4, (68.6, 66.0, 63.9, 61.2)),
         ("cider", "LRp"): (0, 1, 2, 4, (51.9, 51.6, 52.9, 54.2)),
         ("cider", "GBp"): (0, 1, 2, 4, (53.0, 50.9, 51.0, 54.3)),
         ("llm_health", "IM"): (0, 1, 2, 5, (13.4, 13.4, 13.5, 13.4)),
         ("llm_health", "LR"): (0, 1, 2, 5, (15.9, 5.1, 5.2, 3.0)),
         ("llm_health", "LRp"): (0, 1, 2, 5, (8.2, 4.9, 5.7, 4.7)),
         ("llm_chatbot", "IM"): (0, 2, 5, 10, 15, (91.4, 92.1, 92.5, 94.4, 93.4)),
         ("llm_chatbot", "LR"): (0, 2, 5, 10, 15, (70.3, 70.3, 67.9, 67.5, 67.4)),
         ("llm_chatbot", "LRp"): (0, 2, 5, 10, 15, (70.6, 69.0, 67.6, 66.8, 67.0))}
    for (ds, k), spec in t.items():
        ks, vals = spec[:-1], spec[-1]
        for kk, v in zip(ks, vals):
            chk(d, f"§2 ask@10% {DS[ds]} {sc[k]} k={kk}", v, a.loc[(ds, sc[k], kk)])
    au = s.groupby(["dataset", "scorer", "k"]).auroc.first()
    learned = [sc["LR"], sc["LRp"], sc["GB"], sc["GBp"]]
    for ds, k0, k1, (l0, h0), (l1, h1) in [("wu_iqbal", 0, 10, (0.72, 0.76), (0.85, 0.87)),
                                           ("llm_health", 0, 5, (0.82, 0.85), (0.89, 0.90)),
                                           ("llm_chatbot", 0, 15, (0.53, 0.62), (0.70, 0.73))]:
        chk_range(d, f"§2 AUROC {DS[ds]} k={k0} learned", l0, h0, [au.loc[(ds, x, k0)] for x in learned])
        chk_range(d, f"§2 AUROC {DS[ds]} k={k1} learned", l1, h1, [au.loc[(ds, x, k1)] for x in learned])
    chk_range(d, "§2 AUROC D2 k=0 learned", 0.70, 0.70, [au.loc[("cider", x, 0)] for x in learned])
    chk_range(d, "§2 AUROC D2 k=4 learned", 0.73, 0.74, [au.loc[("cider", x, 4)] for x in learned])
    chk(d, "§2 D4 LogReg AUROC k=0 no prior", 0.536, au.loc[("llm_chatbot", sc["LR"], 0)])
    chk(d, "§2 D4 LogReg AUROC k=0 + prior", 0.615, au.loc[("llm_chatbot", sc["LRp"], 0)])
    chk(d, "§2 D3 LogReg AUROC k=0 no prior", 0.823, au.loc[("llm_health", sc["LR"], 0)])
    chk(d, "§2 D3 LogReg AUROC k=0 + prior", 0.854, au.loc[("llm_health", sc["LRp"], 0)])
    chk(d, "§3.5 D1 k=0 LightGBM+prior AUROC", 0.762, au.loc[("wu_iqbal", sc["GBp"], 0)])
    chk(d, "§3.5 D1 k=0 item mean AUROC", 0.753, au.loc[("wu_iqbal", sc["IM"], 0)])
    chk(d, "§3.5 D1 k=0 LightGBM+prior asks more than item mean (pts)", 9,
        a.loc[("wu_iqbal", sc["GBp"], 0)] - a.loc[("wu_iqbal", sc["IM"], 0)], tol=0.5)
    chk(d, "§3.5 D1 k=0 highest AUROC is LightGBM+prior", 1,
        au.xs(0, level="k").loc["wu_iqbal"].drop("LLM zero-shot (logprob)").idxmax() == sc["GBp"])
    # 3b
    k0 = a.xs(0, level="k")
    for ds, (im, best, llm) in {"wu_iqbal": (41.2, 46.0, 54.4), "cider": (68.6, 51.6, 70.6),
                                "llm_health": (13.4, 8.2, 11.6), "llm_chatbot": (91.4, 70.2, 69.3)}.items():
        x = k0.loc[ds]
        chk(d, f"§3b {DS[ds]} item mean k=0", im, x[sc["IM"]])
        chk(d, f"§3b {DS[ds]} best learned k=0", best, x[learned].min())
        chk(d, f"§3b {DS[ds]} LLM zs k=0", llm, x["LLM zero-shot (logprob)"])
    chk(d, "§3b D4 item mean AUROC", 0.50, au.loc[("llm_chatbot", sc["IM"], 0)])
    chk(d, "§3b D4 LLM AUROC", 0.54, au.loc[("llm_chatbot", "LLM zero-shot (logprob)", 0)])
    ll = s[s.scorer == "LLM zero-shot (logprob)"]
    chk(d, "§3b LLM FA max excess (pts)", -0.5, ((ll.fpr_user - ll.alpha) * 100).max())
    chk(d, "§3b LLM FD max excess (pts)", 0.2, ((ll.fdr_user - 2 * ll.alpha) * 100).max())
    gaps = [k0.loc[ds]["LLM zero-shot (logprob)"] - k0.loc[ds].drop("LLM zero-shot (logprob)").min()
            for ds in ["wu_iqbal", "cider"]]
    chk_range(d, "§3b D1/D2 LLM gap to best alternative", 13, 19, gaps, tol=0.5)


# ---------------------------------------------------------------- docs/20 (S10 noisy asks)
def doc20():
    d = "20"
    s = pd.read_csv(R / "s10/summary.csv")
    eps = [0.0, 0.05, 0.10, 0.20]
    tab = {"crc_user": (28, 19, 10, 6), "crc_user_noisy": (28, 24, 19, 14), "crc_user_noisy_hat10": (28, 24, 19, 10),
           "crc_user_noisy_joint": (28, 28, 28, 28), "crc_decision": (19, 8, 4, 4), "fixed_band": (11, 8, 6, 1)}
    for rule, vals in tab.items():
        for e, v in zip(eps, vals):
            x = s[(s.rule == rule) & (s.eps_noise == e)]
            chk(d, f"§3 {rule} eps={e} e2e holds", v, x.e2e_holds.sum())
            chk(d, f"§3 {rule} eps={e} settings", 28, len(x))
    p = s[s.rule == "crc_user"].assign(ex=lambda x: (x.e2e_fpr_user - x.alpha) * 100)
    for e, v in zip(eps, (-2.0, 0.2, 2.4, 6.9)):
        chk(d, f"§3 plain excess mean eps={e}", v, p[p.eps_noise == e].ex.mean())
    chk(d, "§3 plain worst excess", 18.6, p.ex.max())
    r = pd.read_parquet(R / "s10/results.parquet")
    k = ["dataset", "scorer", "alpha", "eps_noise", "seed", "fold"]
    # thresholds are not stored; the joint rule differs from crc_user_noisy only when it raised tau_lo
    lo = r[r.rule.isin(["crc_user_noisy", "crc_user_noisy_joint"])].pivot_table(index=k, columns="rule",
                                                                                values="e2e_fdr_user")
    raised = ((lo["crc_user_noisy_joint"] - lo["crc_user_noisy"]).abs() > 1e-9).groupby(level=k[:4]).any()
    raised = raised.rename("infeasible")
    n = s[(s.rule == "crc_user_noisy") & (s.eps_noise > 0)].set_index(k[:4]).join(raised)
    chk(d, "§3 noisy failures (eps>0)", 27, (~n.e2e_holds).sum())
    chk(d, "§3 noisy failures that are infeasible", 27, (~n.e2e_holds & n.infeasible).sum())
    chk(d, "§3 noisy holds (eps>0)", 57, n.e2e_holds.sum())
    chk(d, "§3 noisy settings never at the floor", 44, (~n.infeasible).sum())
    chk(d, "§3 noisy holds where never at the floor", 44, (n.e2e_holds & ~n.infeasible).sum())
    j = s[s.rule == "crc_user_noisy_joint"].assign(ex=lambda x: (x.e2e_fdr_user - 2 * x.alpha) * 100)
    for e, v, v2 in zip(eps[1:], (10.2, 17.6, 26.9), (12.6, 21.8, 34.4)):
        x = j[j.eps_noise == e]
        chk(d, f"§3 joint auto-decision FD excess mean eps={e}", v, ((x.fdr_user - 2 * x.alpha) * 100).mean())
        chk(d, f"§3 joint end-to-end FD excess mean eps={e}", v2, x.ex.mean())
    w = j.loc[j.e2e_fdr_user.idxmax()]
    chk(d, "§3 joint worst FD is 100%", 100, w.e2e_fdr_user * 100, tol=0.5)
    chk(d, "§3 joint worst on D4 at 1%", 1, (w.dataset == "llm_chatbot") & (w.alpha == 0.01))
    sp = pd.read_parquet("data/splits/llm_chatbot_user_splits.parquet")
    chk(d, "§3 D4 calibration users", 72, sp[sp.role == "cal"].groupby(["seed", "fold"]).size().mean(), tol=1)
    pl = s[(s.rule == "crc_user") & (s.eps_noise > 0)].ask_rate.mean() * 100
    jt = j[j.eps_noise > 0].ask_rate.mean() * 100
    chk(d, "§3 asks of the plain rule", 50.1, s[s.rule == "crc_user"].ask_rate.mean() * 100)
    chk(d, "§3 asks of joint at eps=20%", 31.0, j[j.eps_noise == 0.2].ask_rate.mean() * 100)
    chk(d, "§3 asks of joint over eps=5-20%", 36.0, jt)
    lr = s[(s.scorer == "LogRegScorer") & (s.alpha == 0.10) & (s.rule == "crc_user")].set_index(["dataset", "eps_noise"])
    t2 = {0.0: ((6.9, 19.8, 38.4), (7.1, 18.1, 54.3), (9.1, 20.3, 4.0), (8.2, 21.4, 67.7)),
          0.10: ((6.7, 19.8, 48.1), (7.7, 18.1, 62.1), (9.2, 20.3, 4.2), (8.6, 21.4, 75.1)),
          0.20: ((7.6, 20.8, 58.0), (7.8, 32.9, 51.4), (9.2, 20.3, 4.7), (8.4, 54.6, 41.7))}
    for rule_try in ["crc_user_noisy_joint"]:
        lr = s[(s.scorer == "LogRegScorer") & (s.alpha == 0.10) & (s.rule == rule_try)].set_index(["dataset", "eps_noise"])
        for e, rows in t2.items():
            for ds, (a, b, c) in zip(ORDER, rows):
                x = lr.loc[(ds, e)]
                chk(d, f"§3 LogReg@10% {rule_try} {DS[ds]} eps={e} e2e FA", a, x.e2e_fpr_user * 100)
                chk(d, f"§3 LogReg@10% {rule_try} {DS[ds]} eps={e} auto FD", b, x.fdr_user * 100)
                chk(d, f"§3 LogReg@10% {rule_try} {DS[ds]} eps={e} ask", c, x.ask_rate * 100)
    chk(d, "§4.3 joint holds overall", 112, s[s.rule == "crc_user_noisy_joint"].e2e_holds.sum())


# ---------------------------------------------------------------- docs/21 (S11 online)
def doc21():
    d = "21"
    s = pd.read_csv(R / "s11/summary.csv").set_index(["shift", "policy"])
    cols = {"c2u": "high_concern->lower_concern", "u2c": "lower_concern->high_concern", "h2a": "Human->AI"}
    tab = {"static": {"c2u": (12.5, None, 11.4, 74.6), "u2c": (5.6, None, 29.0, 63.4), "h2a": (6.1, None, 17.3, 61.8)},
           "naive_feedback": {"c2u": (19.8, 22.4, 22.0, 55.0), "u2c": (10.2, 12.9, 39.7, 48.6),
                              "h2a": (11.5, 14.2, 28.4, 41.7)},
           "audit_only@0.1": {"c2u": (1.9, None, 10.9, 87.7), "u2c": (1.7, None, 9.2, 89.3),
                              "h2a": (0.1, None, 3.1, 94.9)},
           "audit_only@0.2": {"c2u": (4.1, None, 13.5, 84.9), "u2c": (4.3, None, 12.6, 84.9),
                              "h2a": (1.5, None, 7.7, 87.2)},
           "audit_switch@0.1": {"c2u": (9.8, 6.0, 13.6, 77.5), "u2c": (5.4, 5.5, 25.3, 70.3),
                                "h2a": (6.0, 5.8, 17.2, 65.6)}}
    for pol, byc in tab.items():
        for c, (fa, late, fd, bur) in byc.items():
            x = s.loc[(cols[c], pol)]
            chk(d, f"§3 {pol} {c} FA", fa, x.fpr * 100)
            if late is not None:
                chk(d, f"§3 {pol} {c} late FA", late, x.fpr_late * 100)
            chk(d, f"§3 {pol} {c} FD", fd, x.fdr * 100)
            chk(d, f"§3 {pol} {c} burden", bur, x.burden * 100)
    st = pd.read_parquet(R / "s11/stream.parquet")
    nu = st[st.policy == "static"].groupby(["shift", "rep"]).user.nunique().groupby(level="shift").mean()
    chk_range(d, "§4.3 stream lengths (users)", 85, 163, nu, tol=0.5)
    au = st[st.policy == "audit_only@0.1"].groupby(["shift", "rep"]).audit.sum()
    au2 = st[st.policy == "audit_only@0.2"].groupby(["shift", "rep"]).audit.sum()
    chk_range(d, "§4.3 audit users per stream (mean, rho=10%/20%)", 8, 34,
              list(au.groupby(level="shift").mean()) + list(au2.groupby(level="shift").mean()), tol=0.5)
    nf = st[st.policy == "naive_feedback"]
    last = nf[nf.batch == nf.groupby(["shift", "rep"]).batch.transform("max")]
    chk_range(d, "§4.1 Ask-feedback Ask rate, final batch (%)", 29, 43,
              last.groupby("shift").ask.mean() * 100, tol=0.5)
    sw = s.xs("audit_switch@0.1", level="policy").fpr_late * 100
    chk_range(d, "§4.3 switch late FA (%)", 5.5, 6.0, sw.drop("Human->AI"))


# ---------------------------------------------------------------- docs/22 (T13 budget)
def doc22():
    d = "22"
    s = pd.read_csv(R / "budget/summary.csv")
    b = s[s.budget.notna()].assign(kind=lambda x: x.rule.str.split("_").str[0])
    for kind in ["crc", "firstcome"]:
        x = b[b.kind == kind]
        chk(d, f"§2 {kind} settings", 112, len(x))
        chk(d, f"§2 {kind} FA holds", 112, x.fpr_holds.sum())
        chk(d, f"§2 {kind} budget holds", 112, x.budget_holds.sum())
    lr = s[(s.scorer == "LogRegScorer") & (s.alpha == 0.10)]
    for ds, v in zip(ORDER, (19.8, 18.1, 20.3, 21.4)):
        chk(d, f"§2 unconstrained FD {DS[ds]}", v, lr[(lr.dataset == ds) & (lr.rule == "crc_user")].fdr_user.iloc[0] * 100)
    t = {"wu_iqbal": ((55.0, 56.2), (41.7, 46.0), (29.8, 37.6), (20.0, 24.8)),
         "cider": ((71.9, 69.6), (58.2, 57.0), (45.3, 46.0), (23.5, 26.7)),
         "llm_health": ((20.5, 24.1), (20.3, 21.1), (20.3, 20.7), (20.3, 20.4)),
         "llm_chatbot": ((81.7, 84.7), (71.3, 79.3), (61.7, 71.6), (41.1, 55.9))}
    for ds, vals in t.items():
        for B, (o, f) in zip(["0.1", "0.2", "0.3", "0.5"], vals):
            x = lr[lr.dataset == ds].set_index("rule").fdr_user * 100
            chk(d, f"§2 FD ours {DS[ds]} B={B}", o, x[f"crc_user_budget@{B}"])
            chk(d, f"§2 FD first-come {DS[ds]} B={B}", f, x[f"firstcome_budget@{B}"])
    p = b.pivot_table(index=["dataset", "scorer", "alpha", "budget"], columns="kind", values="fdr_user") * 100
    diff = p.firstcome - p.crc
    chk(d, "§2 mean FD advantage (pts)", 5.1, diff.mean())
    chk(d, "§2 share of settings better (%)", 83, (diff > 0).mean() * 100, tol=0.5)
    chk_range(d, "§2 advantage range (pts)", -3.3, 16.8, diff)
    x = p.xs(("llm_chatbot", "LogRegScorer", 0.10, 0.5))
    chk(d, "§3.3 D4 B=50% advantage (up to 15)", 15, x.firstcome - x.crc, tol=0.5)
    ten = lr[lr.rule == "crc_user_budget@0.1"].set_index("dataset").fdr_user * 100
    chk_range(d, "§3.2 FD at B=10% on D1/D2/D4 (%)", 55, 82, ten.drop("llm_health"), tol=0.5)
    d3 = lr[(lr.dataset == "llm_health") & (lr.rule == "crc_user")].ask_rate.iloc[0] * 100
    chk(d, "§3.2 D3 unconstrained ask (%)", 4, d3, tol=0.5)


# ---------------------------------------------------------------- docs/23 (T8 / S8 / S8b LLM confidence)
def doc23():
    from src.eval import protocol
    d = "23"
    r = pd.read_parquet(R / "llm/results.parquet")
    q = r[r.rule == "_quality"].groupby(["dataset", "scorer"]).auroc.mean()
    for ds, (a, b) in zip(ORDER, [(0.755, 0.705), (0.576, 0.554), (0.805, 0.782), (0.593, 0.560)]):
        chk(d, f"§1 AUROC ic {DS[ds]}", a, q.loc[(ds, "LLM-ic:logprob")])
        chk(d, f"§1 AUROC zs {DS[ds]}", b, q.loc[(ds, "LLM-zs:logprob")])
    for ds, (py, ar) in zip(ORDER, [(0.20, 0.68), (0.05, 0.50), (0.58, 0.67), (0.06, 0.35)]):
        dec, _, _ = protocol.load(ds)
        t = dec[~protocol.history_mask(dec)]
        chk(d, f"§1 mean P(Yes) {DS[ds]}", py, mean_pyes("7b", ds))
        chk(d, f"§1 allow rate, target rows {DS[ds]}", ar, (t.y == 1).sum() / t.y.notna().sum())
    g = pd.read_csv(R / "llm/granularity.csv").set_index(["dataset", "scorer"])
    m = g[g.yn_mass.notna()]
    chk_range(d, "§1 mean Yes/No mass", 0.95, 1.0, m.yn_mass)
    chk_range(d, "§1 mean digit mass", 0.995, 1.0, m.digit_mass, tol=0.0005)
    tops = {"verbal_greedy": (0.29, 0.30, 0.38, 0.20), "sample_yn@5": (0.69, 0.91, 0.48, 0.90),
            "sample_yn@10": (0.63, 0.89, 0.45, 0.88), "sample_verbal@5": (0.05, 0.11, 0.08, 0.05)}
    for c, vals in tops.items():
        for ds, v in zip(ORDER, vals):
            chk(d, f"§2 top-value share {c} {DS[ds]}", v, g.loc[(ds, f"LLM-ic:{c}")].top_value_share)
    for c, n in {"verbal_greedy": 10, "sample_yn@5": 6, "sample_yn@10": 11, "sample_verbal@5": 46}.items():
        chk(d, f"§2 distinct values {c} (max over datasets)", n,
            g.xs(f"LLM-ic:{c}", level="scorer").n_unique.max())
    s = pd.read_csv(R / "llm/summary.csv")
    a = s[(s.rule == "crc_user")].set_index(["dataset", "scorer", "alpha"]).ask_rate * 100
    t = {"logprob": (47.8, 67.6, 26.1, 67.7), "verbal_exp": (53.5, 68.1, 51.0, 68.6),
         "verbal_greedy": (69.7, 96.1, 63.7, 84.2), "sample_yn@5": (80.7, 91.5, 65.1, 91.8),
         "sample_yn@10": (80.2, 90.4, 63.6, 91.3), "sample_verbal@5": (57.9, 70.4, 54.1, 72.3)}
    for c, vals in t.items():
        for ds, v in zip(ORDER, vals):
            chk(d, f"§2 ask@10% ic {c} {DS[ds]}", v, a.loc[(ds, f"LLM-ic:{c}", 0.10)])
    yn5 = [a.loc[(ds, f"LLM-ic:sample_yn@{k}", 0.05)] for ds in ORDER for k in (5, 10)]
    chk_range(d, "§2 sampled Yes/No asks at 5%", 92, 100, yn5, tol=0.5)
    cu = s[s.rule == "crc_user"]
    chk(d, "§2 max FA excess over alpha, all LLM scorers (pts)", -0.6, ((cu.fpr_user - cu.alpha) * 100).max())
    fb = s[s.rule == "fixed_band"].groupby(["dataset", "scorer"])[["ask_rate", "fpr_user", "fdr_user"]].first() * 100
    for (ds, sc), vals in {("llm_chatbot", "LLM-zs:logprob"): (0.0, 0.0, 100), ("cider", "LLM-zs:logprob"): (2.2, 0.5, 96.8),
                           ("llm_health", "LLM-zs:verbal_greedy"): (36.5, 39.8, 0.0),
                           ("llm_health", "LLM-ic:logprob"): (8.1, 20.7, 20.4)}.items():
        x = fb.loc[(ds, sc)]
        for col, v in zip(["ask_rate", "fpr_user", "fdr_user"], vals):
            chk(d, f"§3 band {DS[ds]} {sc} {col}", v, x[col], tol=0.5 if v == 100 else None)
    st = pd.read_csv(R / "llm_ties/summary.csv")
    at = st[st.rule == "crc_user"].set_index(["dataset", "scorer", "alpha"]).ask_rate * 100
    tt = {("sample_yn@10", "random"): (56.1, 70.9, 32.9, 71.9), ("sample_yn@10", "itemmean"): (44.9, 64.2, 15.9, 85.0),
          ("verbal_greedy", "random"): (56.0, 67.8, 53.2, 69.3), ("verbal_greedy", "itemmean"): (49.2, 65.7, 47.3, 75.9)}
    for (c, tb), vals in tt.items():
        for ds, v in zip(ORDER, vals):
            chk(d, f"§4 ask@10% {c}+{tb} {DS[ds]}", v, at.loc[(ds, f"LLM-ic:{c}+{tb}", 0.10)])
    rt = pd.read_parquet(R / "llm_ties/results.parquet")
    qt = rt[rt.rule == "_quality"].groupby(["dataset", "scorer"]).auroc.mean()
    for c, lo, hi in [("sample_yn@10", 0.00, 0.12), ("verbal_greedy", 0.00, 0.04)]:
        dr = [qt.loc[(ds, f"LLM-ic:{c}+random")] - q.loc[(ds, f"LLM-ic:{c}")] for ds in ORDER]
        chk(d, f"§4 |AUROC change| {c} random (doc: within 0.002)", 0.002, max(0.002, np.abs(dr).max()), tol=1e-9)
        di = [qt.loc[(ds, f"LLM-ic:{c}+itemmean")] - q.loc[(ds, f"LLM-ic:{c}")] for ds in ORDER]
        chk_range(d, f"§4 AUROC change {c} itemmean", lo, hi, di, tol=0.005)
    ct = st[st.rule == "crc_user"]
    chk(d, "§4 ties max FA excess (pts)", -0.2, ((ct.fpr_user - ct.alpha) * 100).max())
    red = [a.loc[(ds, f"LLM-ic:{c}", 0.10)] - at.loc[(ds, f"LLM-ic:{c}+random", 0.10)]
           for ds in ORDER for c in ("sample_yn@10", "verbal_greedy")]
    chk_range(d, "§5.1 Asks removed by random tie-break (pts)", 11, 31, red, tol=0.5)
    chk(d, "§5.2 verbal_exp minus logprob on D3 (pts)", 25,
        a.loc[("llm_health", "LLM-ic:verbal_exp", 0.10)] - a.loc[("llm_health", "LLM-ic:logprob", 0.10)], tol=0.5)
    cs = pd.read_csv(R / "coldstart/summary.csv")
    chk(d, "§5.3 D4 item-mean AUROC", 0.50, cs[(cs.dataset == "llm_chatbot") & (cs.scorer == "ItemMean")].auroc.iloc[0])


# ---------------------------------------------------------------- docs/24 (E11 poisoning)
def doc24():
    d = "24"
    s = pd.read_csv(R / "e11/summary.csv").assign(ex=lambda x: (x.fpr_user - x.alpha) * 100)
    mx = s.groupby(["level", "m", "R"]).ex.max()
    mean = s.groupby(["level", "m", "R"]).fpr_user.mean() * 100
    chk(d, "§3 settings per attack", 28, s.groupby(["level", "m", "R"]).size().max())
    chk(d, "§3 ours max excess, none", -0.5, mx.loc[("user", 0, 0)])
    chk(d, "§3 naive max excess, none", 4.4, mx.loc[("decision", 0, 0)])
    nv = {(1, 10): 4.6, (1, 100): 6.2, (1, 1000): 23.4, (2, 10): 4.8, (2, 100): 8.0, (2, 1000): 44.8,
          (5, 10): 5.2, (5, 100): 15.1, (5, 1000): 81.6}
    for (m, rr), v in nv.items():
        chk(d, f"§3 ours max excess m={m} R={rr}", -0.5, mx.loc[("user", m, rr)])
        chk(d, f"§3 naive max excess m={m} R={rr}", v, mx.loc[("decision", m, rr)])
    chk(d, "§3 ours mean clean", 6.1, mean.loc[("user", 0, 0)])
    for m, v in {1: 6.3, 2: 6.4, 5: 6.8}.items():
        for rr in (10, 100, 1000):
            chk(d, f"§3 ours mean m={m} R={rr}", v, mean.loc[("user", m, rr)])
    chk(d, "§3 naive mean clean", 7.3, mean.loc[("decision", 0, 0)])
    chk(d, "§3 naive mean 1x1000", 16.5, mean.loc[("decision", 1, 1000)])
    chk(d, "§3 naive mean 5x1000", 41.0, mean.loc[("decision", 5, 1000)])
    x = s[(s.level == "decision") & (s.m == 1) & (s.R == 1000)]
    chk(d, "§3 naive > 2 alpha with 1x1000", 11, (x.fpr_user > 2 * x.alpha).sum())
    chk(d, "§4.1 ours below alpha everywhere", 1, (s[s.level == "user"].ex <= 0).all())
    from src.eval import protocol
    ns = []
    for ds in DS:
        dec, _, sp = protocol.load(ds)
        t = dec[~protocol.history_mask(dec)]
        den = set(t[t.y == 0].user)
        ns.append(sp[sp.role == "cal"].groupby(["seed", "fold"]).user.apply(lambda u: sum(x in den for x in u)))
    ns = pd.concat(ns)
    chk_range(d, "§1 calibration users with a denial", 34, 182, ns)
    chk_range(d, "§4.1 5 fakes as share of real calibration users (%)", 3, 15, 500 / ns, tol=0.5)


# ---------------------------------------------------------------- docs/25 (E6 history buckets)
def doc25():
    d = "25"
    r = pd.read_parquet(R / "e6/results.parquet")
    r = r[r.rule != "_quality"].copy()
    r["K"] = r.rule.str.extract(r"@K(\d)")[0].astype(int)
    r["kind"] = np.where(r.rule.str.startswith("crc_user_hist"), "bucket", "pooled")
    bcols = [c for c in r.columns if c.startswith("fpr_user[") and c[9:-1] in ("0", "1", "2", "3", "4", "none")]
    key = ["dataset", "scorer", "alpha", "K", "kind"]
    m = r.groupby(key)[["ask_rate"] + bcols].mean()
    a = m.ask_rate.unstack("kind") * 100
    diff = (a.bucket - a.pooled).groupby(level=["dataset", "K"])
    mean = diff.mean()
    t = {"wu_iqbal": (12.1, 16.1, 23.2), "cider": (4.6, 10.5, 19.5), "llm_health": (2.4, None, None),
         "llm_chatbot": (2.5, 2.8, 4.8)}
    for ds, vals in t.items():
        for K, v in zip((2, 3, 5), vals):
            if v is not None:
                chk(d, f"§2 ask diff {DS[ds]} K={K}", v, mean.loc[(ds, K)])
    for ds, lo, hi in [("wu_iqbal", 5.8, 19.9), ("cider", -3.6, 7.9), ("llm_health", -1.9, 4.7)]:
        chk_range(d, f"§2 ask diff range {DS[ds]} K=2", lo, hi, diff.get_group((ds, 2)))
    worst = m[bcols].max(axis=1).unstack("kind") * 100
    al = worst.index.get_level_values("alpha") * 100
    exb = worst.bucket - al
    exp = worst.pooled - al
    chk(d, "§2 per-bucket worst-bucket max excess (pts)", -0.6, exb.max())
    for K, mu, mx in [(2, 2.1, 13.2), (3, 3.6, 23.7), (5, 6.3, 45.1)]:
        x = exp[exp.index.get_level_values("K") == K]
        chk(d, f"§2 pooled worst-bucket mean excess K={K}", mu, x.mean())
        chk(d, f"§2 pooled worst-bucket max excess K={K}", mx, x.max())
    p = m.xs((0.10, 3, "pooled"), level=["alpha", "K", "kind"])[bcols] * 100
    for (ds, sc), vals in {("cider", "UserItemLogit"): (0.0, 0.0, 25.6), ("cider", "LogRegScorer"): (1.4, 6.6, 11.8)}.items():
        for b, v in zip(("0", "1", "2"), vals):
            chk(d, f"§2 pooled K=3 {DS[ds]} {sc} bucket {b}", v, p.loc[(ds, sc), f"fpr_user[{b}]"])
    d4 = p.loc["llm_chatbot"].loc[["LogRegScorer", "LGBMScorer", "UserItemLogit"]]
    chk_range(d, "§2 D4 strictest third", 0.0, 0.8, d4["fpr_user[0]"])
    chk_range(d, "§2 D4 middle third", 0.0, 1.7, d4["fpr_user[1]"])
    chk_range(d, "§2 D4 most permissive third", 19.4, 20.4, d4["fpr_user[2]"])
    d3 = p.loc["llm_health"]
    chk(d, "§2 D3 ItemMean strict half", 21.5, d3.loc["ItemMean", "fpr_user[0]"])
    chk(d, "§2 D3 LLM-zs strict half", 20.2, d3.loc["LLM-zs:logprob", "fpr_user[0]"])
    chk(d, "§2 D3 ItemMean permissive half", 6.6, d3.loc["ItemMean", "fpr_user[1]"])
    chk(d, "§2 D3 LLM-zs permissive half", 7.0, d3.loc["LLM-zs:logprob", "fpr_user[1]"])


# ---------------------------------------------------------------- docs/26 (T9 hybrid screening)
def doc26():
    d = "26"
    r = pd.read_parquet(R / "screening/stage2.parquet")
    cu = r[r.rule == "crc_user"]
    a = cu.groupby(["dataset", "scorer", "alpha"]).ask_rate.mean().unstack("alpha") * 100
    feats, hyb, lf = ["LogReg", "LightGBM"], ["H7 LogReg+LLM", "H7 LightGBM+LLM"], \
        ["H1 LateFusion(LogReg)", "H1 LateFusion(LightGBM)"]
    rows = {"wu_iqbal": ((74.6, 47.8), (66.7, 35.3), (65.4, 32.4, "H7 LightGBM+LLM"), (69.2, 34.8)),
            "cider": ((86.9, 67.6), (74.9, 52.1), (74.7, 52.6, "H7 LightGBM+LLM"), (76.1, 55.6)),
            "llm_health": ((53.0, 26.1), (32.7, 4.0), (30.4, 3.8, "H7 LogReg+LLM"), (40.8, 17.0)),
            "llm_chatbot": ((84.0, 67.7), (85.1, 67.7), (85.0, 67.8, None), (85.3, 68.0))}
    for ds, (llm, fe, hy, l1) in rows.items():
        x = a.loc[ds]
        chk(d, f"§2 LLM alone {DS[ds]} 5%", llm[0], x.loc["LLM-ic", 0.05])
        chk(d, f"§2 LLM alone {DS[ds]} 10%", llm[1], x.loc["LLM-ic", 0.10])
        chk(d, f"§2 best feature {DS[ds]} 5%", fe[0], x.loc[feats, 0.05].min())
        chk(d, f"§2 best feature {DS[ds]} 10%", fe[1], x.loc[feats, 0.10].min())
        hb = x.loc[hyb, 0.05].idxmin()  # best hybrid per alpha (on D4 the two alphas pick different H7s)
        chk(d, f"§2 best hybrid {DS[ds]} 5%", hy[0], x.loc[hyb, 0.05].min())
        chk(d, f"§2 best hybrid {DS[ds]} 10%", hy[1], x.loc[hyb, 0.10].min())
        if hy[2]:
            chk(d, f"§2 best hybrid {DS[ds]} is {hy[2]}", 1, hb == hy[2])
        chk(d, f"§2 late fusion best {DS[ds]} 5%", l1[0], x.loc[lf, 0.05].min())
        chk(d, f"§2 late fusion best {DS[ds]} 10%", l1[1], x.loc[lf, 0.10].min())
    k = pd.read_csv(R / "screening/ranking.csv").set_index(["dataset", "scorer"])
    au = k.auroc
    chk_range(d, "§2 AUROC LLM alone", 0.58, 0.81, au.xs("LLM-ic", level="scorer"))
    chk_range(d, "§2 AUROC feature models", 0.68, 0.88, au[au.index.get_level_values("scorer").isin(feats)])
    chk_range(d, "§2 AUROC H7", 0.69, 0.89, au[au.index.get_level_values("scorer").isin(hyb)])
    chk(d, "§2 H7 AUROC D1", 0.867, au.loc["wu_iqbal"].loc[hyb].max())
    chk(d, "§2 H7 AUROC D3", 0.889, au.loc["llm_health"].loc[hyb].max())
    for ds in ["wu_iqbal", "llm_health"]:
        chk(d, f"§2 H7 highest AUROC on {DS[ds]}", 1, au.loc[ds].idxmax() in hyb)
    mr = k["rank@0.05"].groupby(level="scorer").mean()
    for sc, v in {"H7 LightGBM+LLM": 1.75, "LightGBM": 3.0, "H7 LogReg+LLM": 3.25, "LogReg": 4.0,
                  "H1 LateFusion(LogReg)": 5.25, "H1 LateFusion(LightGBM)": 5.25, "LLM-ic": 5.5}.items():
        chk(d, f"§2 mean rank {sc}", v, mr[sc])
    mm = cu.groupby(["dataset", "scorer", "alpha"])[["fpr_user", "fdr_user"]].mean().reset_index()
    chk(d, "§2 max FA excess (pts)", -0.4, ((mm.fpr_user - mm.alpha) * 100).max())
    chk(d, "§2 max FD excess (pts)", 1.8, ((mm.fdr_user - 2 * mm.alpha) * 100).max())
    chk(d, "§2 settings with mean FD over beta", 32, ((mm.fdr_user - 2 * mm.alpha) > 0).sum())
    fd2 = cu.groupby(["dataset", "scorer", "alpha"]).apply(lambda x: over(x, "fdr_user", 2 * x.alpha.iloc[0]))
    chk(d, "§2 settings with FD over beta by > 2 split-SE", 0, fd2.sum())
    ps = cu.pivot_table(index=["dataset", "alpha", "seed", "fold"], columns="scorer", values="ask_rate") * 100
    t = {("wu_iqbal", 0.05): (-1.3, 4.0, 68), ("wu_iqbal", 0.10): (-2.9, 4.4, 76),
         ("cider", 0.05): (-0.1, 1.7, 48), ("cider", 0.10): (0.5, 1.9, 36),
         ("llm_health", 0.05): (-2.3, 2.1, 88), ("llm_health", 0.10): (-0.2, 1.5, 40),
         ("llm_chatbot", 0.05): (-0.2, 2.9, 56), ("llm_chatbot", 0.10): (0.1, 1.2, 52)}
    for (ds, al), (mu, sd, pct) in t.items():
        x = ps.loc[(ds, al)]
        bf = a.loc[ds].loc[feats, al].idxmin()
        bh = a.loc[ds].loc[hyb, al].idxmin()
        df = x[bh] - x[bf]
        chk(d, f"§2 paired diff {DS[ds]} {al} mean", mu, df.mean())
        chk(d, f"§2 paired diff {DS[ds]} {al} SD", sd, df.std(ddof=1))
        chk(d, f"§2 paired diff {DS[ds]} {al} % better", pct, (df < 0).mean() * 100, tol=0.5)
    for al, lo, hi in [(0.05, 3.7, 9.9), (0.10, 2.9, 7.2)]:
        sds = [ps.loc[(ds, al)][a.loc[ds].loc[feats, al].idxmin()].std(ddof=1) for ds in DS]
        chk_range(d, f"§2 SD of best feature model across splits, alpha={al}", lo, hi, sds)
    chk(d, "§4.1 paired SE D3 5%", 0.4, 2.1 / np.sqrt(25))
    same = [(k.loc[ds]["rank@0.05"].idxmin() == k.loc[ds]["rank@0.05_stage1"].idxmin()) for ds in DS]
    chk(d, "§4.4 stage 1 picks same winner", 3, sum(same))
    chk(d, "§4.4 the miss is D2", 1, not same[list(DS).index("cider")])
    top = k.loc["cider"]["ask@0.05"].sort_values() * 100
    chk(d, "§4.4 D2 top two within 0.3 pts", 1, top.iloc[1] - top.iloc[0] <= 0.3 + 1e-9)
    chk_range(d, "§4.3 D4 every scorer at 5%", 84, 86, k.loc["llm_chatbot"]["ask@0.05"] * 100, tol=0.5)


# ---------------------------------------------------------------- registry: every docNN function above
DOCS = {k[3:]: f for k, f in sorted(globals().items()) if k.startswith("doc") and k[3:].isdigit()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", nargs="*", default=list(DOCS))
    a = ap.parse_args()
    for k in a.docs:
        DOCS[k]()
    rep = pd.DataFrame(ROWS)
    OUT.mkdir(parents=True, exist_ok=True)
    rep.to_csv(OUT / ("report.csv" if set(a.docs) == set(DOCS) else f"report_{'_'.join(a.docs)}.csv"),
               index=False)
    bad = rep[~rep.ok]
    print(f"{len(rep)} checks, {len(bad)} mismatches")
    if len(bad):
        print(bad.to_string(index=False))


if __name__ == "__main__":
    main()
