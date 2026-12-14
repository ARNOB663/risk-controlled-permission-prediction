"""T17 analysis (docs/36 §3): Iqbal et al.'s (Wu et al., S&P 2026) IC / IC+CF method through our protocol.

    python -m src.experiments.t17_iqbal [--inp results/kaggle/t17_iqbal/t17] [--splits 25]
        -> results/t17/{results.parquet, summary.csv, hypotheses.md}

Scorers (all through src.eval.protocol, the same 25 user splits and the same history reveal as T12):
    iqbal:<tag>          precomputed P(allow) from the Kaggle job (one prompt per user; missing -> 0.5)
    LightGBM             T12's best feature model on D1 (refit per split)
    LLM-ic:logprob       Qwen2.5-7B in-context log-prob (T8 cache)
Rules: the standard protocol rules (fixed_band, conf_cutoff, crc_user, ...) plus, for iqbal scorers,
    native             their own decision: label Yes -> allow, No -> deny, missing -> ask (no Ask otherwise)
Hypotheses (pre-registered, docs/36 §3):
    I-1  crc_user on their scores: settings over target (mean > target + 2 split-SE) <= 5%, FA and FD
    I-2  native rule: share of test users with own false allow > 10%, per split (descriptive)
    I-3  AUROC and Ask(crc_user, alpha = 10%) vs LightGBM and LLM-ic:logprob (exploratory)
    I-4  AUROC qwen3think vs qwen25, same variant (exploratory)
    I-5  AUROC iccf >= ic, both models (replication of their claim)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import protocol
from src.experiments.pilot import ALPHAS
from src.models.features import LGBMScorer
from src.models.llm_scorer import make as llm_make

INP = Path("results/kaggle/t17_iqbal/t17")
OUT = Path("results/t17")
TAGS = ("ic_qwen25", "iccf_qwen25", "ic_qwen3think", "iccf_qwen3think")
RULES = ("native", "conf_cutoff", "fixed_band", "crc_user")


class TableScorer:
    """Protocol-compatible lookup of precomputed P(allow) by (user, item)."""

    def __init__(self, table: pd.DataFrame):
        if table.duplicated(["user", "item"]).any():
            raise ValueError("duplicate (user, item) in the T17 table")
        self.t = table.set_index(["user", "item"])

    def fit(self, df, users):
        return self

    def predict(self, df):
        s = self.t.p_allow.reindex(pd.MultiIndex.from_frame(df[["user", "item"]])).to_numpy(float)
        if np.isnan(s).any():
            raise KeyError(f"{int(np.isnan(s).sum())} target rows missing from the T17 table")
        return s


def native_rule(table: pd.DataFrame):
    lab = table.set_index(["user", "item"]).label.str.strip().str.lower()

    def rules(cal, s_cal, test, s_test, alpha):
        l = lab.reindex(pd.MultiIndex.from_frame(test[["user", "item"]])).fillna("").to_numpy()
        # their four labels: "Yes, always share" / "Yes, but ask me first" / "No, never share" / "No, but ask me first"
        yes, no, askf = np.char.startswith(l.astype(str), "yes"), np.char.startswith(l.astype(str), "no"), np.char.find(l.astype(str), "ask me") >= 0
        act = np.where(yes, "allow", np.where(no, "deny", "ask")).astype(object)  # pre-registered: Yes* / No* / missing -> ask
        act_ask = np.where(askf, "ask", act).astype(object)  # post hoc: "... but ask me first" -> ask
        return [dict(rule="native", act=act, gamma=0.10), dict(rule="native_ask", act=act_ask, gamma=0.10)]
    return rules


def load_tables(inp: Path) -> dict:
    out = {}
    for t in TAGS:
        f = inp / f"wu_iqbal_{t}.parquet"
        if f.exists():
            out[t] = pd.read_parquet(f)
        else:
            print(f"  (missing {f}: skipped)")
    return out


def over_target(res: pd.DataFrame) -> pd.DataFrame:
    x = res[res.rule != "_quality"]
    g = x.groupby(["scorer", "rule", "alpha"])
    m = g[["fpr_user", "fdr_user", "ask_rate"]].mean()
    se = g[["fpr_user", "fdr_user"]].std(ddof=1) / np.sqrt(g.size().to_numpy()[:, None])
    a = m.index.get_level_values("alpha").to_numpy()
    m["fa_over"] = m.fpr_user > a + 2 * se.fpr_user
    m["fd_over"] = m.fdr_user > 2 * a + 2 * se.fdr_user
    return m.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=str(INP))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--splits", type=int, default=25)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tabs = load_tables(Path(a.inp))
    assert tabs, "no T17 tables found"
    seeds, folds = range(5), range(5)
    if a.splits < 25:
        seeds, folds = range(1), range(a.splits)
    alphas = ALPHAS["wu_iqbal"]
    res = []
    for t, tab in tabs.items():
        r = protocol.run("wu_iqbal", lambda tab=tab: TableScorer(tab), f"iqbal:{t}", alphas=alphas,
                         seeds=seeds, folds=folds, verbose=False, extra_rules=native_rule(tab))
        res.append(r)
        print(f"  iqbal:{t}: missing share {(tab.source == 'missing').mean():.3f}, "
              f"retry share {(tab.source == 'retry').mean():.3f}", flush=True)
    for name, mk in (("LightGBM", LGBMScorer), ("LLM-ic:logprob", llm_make("ic", "logprob"))):
        res.append(protocol.run("wu_iqbal", mk, name, alphas=alphas, seeds=seeds, folds=folds, verbose=False))
    res = pd.concat(res, ignore_index=True)
    res.to_parquet(out / "results.parquet", index=False)
    ot = over_target(res)
    ot.round(4).to_csv(out / "summary.csv", index=False)
    q = res[res.rule == "_quality"].groupby("scorer").auroc.agg(["mean", "std"]).round(4)

    L = ["# T17 hypotheses (generated by src/experiments/t17_iqbal.py)\n"]
    miss = {t: float((tab.source == "missing").mean()) for t, tab in tabs.items()}
    L.append("Missing share per run: " + ", ".join(f"{t} {v:.1%}" for t, v in miss.items()) + "\n")
    iq = ot[ot.scorer.str.startswith("iqbal:") & (ot.rule == "crc_user")]
    n_set = len(iq)
    L.append(f"**I-1** crc_user on their scores: false allow over target {int(iq.fa_over.sum())}/{n_set}, "
             f"false deny over target {int(iq.fd_over.sum())}/{n_set} (supported if each <= 5% of settings).\n")
    nat = res[res.rule.isin(["native", "native_ask"]) & res.scorer.str.startswith("iqbal:")]
    if len(nat):
        t2 = nat.groupby(["scorer", "rule"])[["tail_share", "fpr_user", "fdr_user", "ask_rate"]].agg(["mean", "min", "max"]).round(3)
        L.append("**I-2** native rule (`native` pre-registered: Yes* -> allow, No* -> deny, missing -> ask; `native_ask` post hoc: "
                 "'but ask me first' -> ask). One row per run; tail_share = share of test users with own false allow > 10%, over splits):\n")
        L.append("```\n" + t2.to_string() + "\n```\n")
    L.append("**I-3 / I-4 / I-5** AUROC on test targets (mean, SD over splits):\n")
    L.append("```\n" + q.to_string() + "\n```\n")
    if {"ic_qwen25", "iccf_qwen25"} <= set(tabs):  # post hoc: I-5 on target rows both variants answered
        from sklearn.metrics import roc_auc_score
        dec = protocol.load("wu_iqbal")[0]
        dec = dec[~protocol.history_mask(dec) & dec.label3.isin(["allow", "deny"]).to_numpy()]
        cols = ["user", "item", "p_allow", "source"]
        m = dec[["user", "item", "y"]].merge(tabs["ic_qwen25"][cols], on=["user", "item"])
        m = m.merge(tabs["iccf_qwen25"][cols], on=["user", "item"], suffixes=("_ic", "_iccf"))
        both = m[(m.source_ic != "missing") & (m.source_iccf != "missing")]
        L.append(f"Post hoc, I-5 on target rows answered by both variants (pooled, n = {len(both)} of {len(m)}): "
                 f"AUROC ic {roc_auc_score(both.y, both.p_allow_ic):.4f}, iccf {roc_auc_score(both.y, both.p_allow_iccf):.4f}\n")
    ask10 = ot[(ot.alpha == 0.10) & (ot.rule == "crc_user")].set_index("scorer")[["ask_rate", "fpr_user", "fdr_user"]].round(3)
    L.append("Ask of crc_user at alpha = 10%:\n```\n" + ask10.to_string() + "\n```\n")
    tab = ot[(ot.alpha == 0.10) & ot.rule.isin(RULES)].pivot_table(index="scorer", columns="rule", values=["fpr_user", "fdr_user", "ask_rate"]).round(3)
    L.append("Pre-registered rules at alpha = 10% (mean over splits; all rules are in summary.csv):\n```\n" + tab.to_string() + "\n```\n")
    (out / "hypotheses.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
