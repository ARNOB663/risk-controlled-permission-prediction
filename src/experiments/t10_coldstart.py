"""T10: cold start -- how does the Ask rate at guaranteed risk fall as a user reveals more answers,
and how much does a privacy-attitude prior help at zero history?

    python -m src.experiments.t10_coldstart [--smoke]  -> results/coldstart/{results.parquet, summary.csv, fig_coldstart.*}

Reveal-k protocol (units = questionnaire units by `order`):
  - every user (train, cal, test) reveals their first k units as history, so each scorer is trained
    under the same reveal rule it is evaluated with;
  - evaluation targets are a COMMON set across k: units after K_max, so Ask rates are comparable;
  - thresholds are calibrated per k on calibration users with the same k (bucket-wise guarantee).
Scorers: ItemMean (population prior, k-independent), LogReg / LightGBM with no profile prior and
with the full attitude prior (src/data/profile.py), and the cached zero-shot LLM if available.
"""
import argparse
import time
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import protocol
from src.experiments.pilot import ALPHAS
from src.models.features import LGBMScorer, LogRegScorer
from src.models.simple import ItemMean

warnings.filterwarnings("ignore")
OUT = Path("results/coldstart")
K_GRID = {"wu_iqbal": (0, 2, 5, 10), "cider": (0, 1, 2, 4), "llm_health": (0, 1, 2, 5),
          "llm_chatbot": (0, 2, 5, 10, 15)}


def scorers(name):
    s = {"ItemMean": ItemMean,
         "LogReg (no prior)": partial(LogRegScorer, prior="none"),
         "LogReg + attitude prior": partial(LogRegScorer, prior="full"),
         "LightGBM (no prior)": partial(LGBMScorer, prior="none"),
         "LightGBM + attitude prior": partial(LGBMScorer, prior="full")}
    if Path(f"data/processed/llm_cache/{name}_zs.parquet").exists():
        from src.models.llm_scorer import LLMScorer
        s["LLM zero-shot (logprob)"] = partial(LLMScorer, "zs", "logprob")
    return s


def unit_rank(dec):
    return dec.groupby("user")["order"].rank(method="dense").to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = []
    for name, ks in K_GRID.items():
        dec, _, _ = protocol.load(name)
        rk = unit_rank(dec)
        kmax = max(ks)
        target = rk > kmax
        for sname, make in scorers(name).items():
            for k in ks:
                t = time.time()
                r = protocol.run(name, make, sname, alphas=ALPHAS[name], verbose=False,
                                 seeds=[0] if a.smoke else range(5), folds=[0] if a.smoke else range(5),
                                 hist_mask=rk <= k, target_mask=target)
                res.append(r.assign(k=k, k_max=kmax))
                print(f"  {name:12s} {sname:26s} k={k:2d} {time.time() - t:.0f}s", flush=True)
            if a.smoke:
                break
    r = pd.concat(res, ignore_index=True)
    if a.smoke:
        print(r[r.rule.isin(["crc_user"])].groupby(["dataset", "scorer", "k", "alpha"])[["fpr_user", "ask_rate"]].mean())
        return
    r.to_parquet(OUT / "results.parquet", index=False)
    summary(r).to_csv(OUT / "summary.csv", index=False)
    plot(r)


def summary(r: pd.DataFrame) -> pd.DataFrame:
    q = r[r.rule == "_quality"].groupby(["dataset", "scorer", "k"]).auroc.mean().rename("auroc")
    x = r[r.rule == "crc_user"]
    seed = x.groupby(["dataset", "scorer", "k", "alpha", "seed"])[["fpr_user", "fdr_user", "ask_rate"]].mean()
    g = seed.groupby(level=["dataset", "scorer", "k", "alpha"])
    out = g.mean()
    se = g.std(ddof=1) / np.sqrt(g.count())
    a = out.index.get_level_values("alpha")
    out["fpr_holds"] = out.fpr_user <= a + 2 * se.fpr_user
    out["fdr_holds"] = out.fdr_user <= 2 * a + 2 * se.fdr_user
    return out.reset_index().merge(q.reset_index(), on=["dataset", "scorer", "k"]).round(4)


def plot(r: pd.DataFrame, alpha: float = 0.10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.experiments.plots import DS, INK, INK2, SERIES, _style
    s = summary(r)
    s = s[s.alpha == alpha]
    style = {"ItemMean": (INK2, "--", "o"), "LogReg (no prior)": (SERIES[0], ":", "o"),
             "LogReg + attitude prior": (SERIES[0], "-", "o"), "LightGBM (no prior)": (SERIES[1], ":", "s"),
             "LightGBM + attitude prior": (SERIES[1], "-", "s"), "LLM zero-shot (logprob)": (SERIES[2], "-", "^")}
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), constrained_layout=True)
    for ax, (ds, title) in zip(axes, DS.items()):
        d = s[s.dataset == ds]
        for sc, (col, ls, mk) in style.items():
            x = d[d.scorer == sc].sort_values("k")
            if len(x):
                ax.plot(x.k, 100 * x.ask_rate, ls, marker=mk, color=col, lw=2, ms=5, label=sc)
        _style(ax)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Revealed questionnaire units (k)", fontsize=8, color=INK2)
        ax.set_xticks(K_GRID[ds])
        ax.set_ylim(0, 100)
    axes[0].set_ylabel(f"Ask rate at α = {alpha:.0%} (%)", fontsize=9, color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=6, fontsize=8, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_coldstart.{ext}", dpi=200)


if __name__ == "__main__":
    main()
