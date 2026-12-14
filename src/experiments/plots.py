"""Pilot figures (T6).  python -m src.experiments.plots  -> results/pilot/fig_*.{png,pdf}

fig_burden_risk: Ask rate vs realised per-user false-allow rate, one line per scorer
                 (user-level CRC over the alpha grid), hollow marker = NCF-CG fixed band.
fig_validity:    realised per-user false-allow rate vs target alpha, ours vs naive decision-level.
Colours: reference categorical palette, fixed order (dataviz skill, references/palette.md).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("results/pilot")
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # slots 1-4
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SCORERS = ["ItemMean", "UserItemLogit", "LogRegScorer", "LGBMScorer"]
LABEL = {"ItemMean": "Item mean", "UserItemLogit": "User+item logit", "LogRegScorer": "Logistic reg.",
         "LGBMScorer": "LightGBM"}
DS = {"wu_iqbal": "D1 AI-agent permissions", "cider": "D2 CIDER",
      "llm_health": "D3 LLM health", "llm_chatbot": "D4 LLM chatbot"}


def _style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def load():
    r = pd.read_parquet(OUT / "results.parquet")
    return r[~r.rule.str.startswith("_")]  # _quality, _oracle_test are not rules


def burden_risk(r):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), constrained_layout=True)
    for ax, (ds, title) in zip(axes, DS.items()):
        d = r[r.dataset == ds]
        for color, sc in zip(SERIES, SCORERS):
            s = d[d.scorer == sc]
            ours = s[s.rule == "crc_user"].groupby("alpha")[["fpr_user", "ask_rate"]].mean().sort_index()
            ax.plot(100 * ours.fpr_user, 100 * ours.ask_rate, "-o", color=color, lw=2, ms=5,
                    label=f"{LABEL[sc]}: ours (α grid)")
            band = s[s.rule == "fixed_band"][["fpr_user", "ask_rate"]].mean()
            ax.plot(100 * band.fpr_user, 100 * band.ask_rate, "o", mfc="white", mec=color, mew=2, ms=9,
                    label=f"{LABEL[sc]}: fixed band")
        _style(ax)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Realised false-allow rate per user (%)", fontsize=8, color=INK2)
        ax.set_xlim(left=0)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Ask rate (%)", fontsize=9, color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.16))
    fig.suptitle("Pilot: user burden vs realised risk. Lines = user-level CRC over α; hollow = NCF-CG fixed band",
                 fontsize=10, color=INK, x=0.01, ha="left")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_burden_risk.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def validity(r):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), constrained_layout=True)
    for ax, (ds, title) in zip(axes, DS.items()):
        d = r[r.dataset == ds]
        amax = d.alpha.max()
        ax.plot([0, 100 * amax], [0, 100 * amax], color=INK2, lw=1, ls="--", label="target (y = α)")
        for color, (rule, lab) in zip(SERIES[:2], [("crc_user", "user-level CRC (ours)"),
                                                   ("crc_decision", "decision-level CRC (naive)")]):
            g = d[d.rule == rule].groupby("alpha").fpr_user
            m, se = g.mean(), g.std(ddof=1) / np.sqrt(g.size())
            ax.errorbar(100 * m.index, 100 * m, yerr=200 * se, fmt="-o", color=color, lw=2, ms=5,
                        capsize=3, label=lab)
        _style(ax)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Target α (%)", fontsize=8, color=INK2)
    axes[0].set_ylabel("Realised false-allow rate per user (%)", fontsize=8, color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Pilot validity (mean over 4 scorers × 25 splits, ±2 SE)", fontsize=10, color=INK,
                 x=0.01, ha="left")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_validity.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    r = load()
    burden_risk(r)
    validity(r)
    print("saved", sorted(p.name for p in OUT.glob("fig_*")))
