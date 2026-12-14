"""Manuscript figures from the T12 results (same data as results/t12/analysis/fig_*; labels for print).

    python -m src.experiments.paper_figures  -> manuscript/fig_{validity,frontier}.pdf

No caption text inside the figures (captions live in the .tex). Okabe-Ito colours (colour-blind safe).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.experiments.pilot import ALPHAS
from src.experiments.t12_figures import FAMILIES, load

OUT = Path("manuscript")  # flat folder: Editorial Manager reads no subfolders
BLUE, VERM, GREEN, ORANGE = "#0072B2", "#D55E00", "#009E73", "#E69F00"
FAM_COL = [BLUE, VERM, GREEN, ORANGE]
FAM_LAB = {"cheap": "Feature models", "neural": "Neural and graph models", "llm": "LLM alone",
           "hybrid": "Hybrid (LLM as a feature)"}
INK, INK2, GRID = "#111111", "#444444", "#e2e2e2"
DS = {"wu_iqbal": "D1", "cider": "D2", "llm_health": "D3", "llm_chatbot": "D4"}
# Same rules and names as Table tab:validity (crc_user_matchband is not in the table, so not here).
RULES = [("crc_user", "Per-user CRC (ours)"), ("crc_user_tail", "Per-user CRC, tail"),
         ("crc_user_group", "Per-user CRC, group"), ("ltt_user", "Per-user CRC, high-probability"),
         ("crc_decision", "Per-decision CRC"), ("mondrian_sets", "Group-conditional sets"),
         ("conformal_sets", "Conformal prediction sets"), ("conf_cutoff", "Confidence cutoff"),
         ("fixed_band", "Fixed band"), ("sgr", "Selection with guaranteed risk"),
         ("chow_isotonic", "Chow's rule (isotonic)")]
OURS = {"crc_user", "crc_user_tail", "crc_user_group", "ltt_user"}

# Figures are drawn at the real text width (5.4 in) so LaTeX does not shrink them; sans text at
# 9 pt stays sharp and readable on screen and in print.
TEXTW = 5.4
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 9,
                     "pdf.fonttype": 42, "axes.labelcolor": INK, "axes.edgecolor": INK2})


def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, labelsize=8.5)


def validity(r):
    keys = [k for k, _ in RULES]
    x = r[r.rule.isin(keys)]
    m = x.groupby(["dataset", "scorer", "alpha", "rule"])[["fpr_user", "fdr_user"]].mean().reset_index()
    n_settings = m[m.rule == "crc_user"].shape[0]
    m["fa"] = 100 * (m.fpr_user - m.alpha)
    m["fd"] = 100 * (m.fdr_user - 2 * m.alpha)
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 4.0), sharey=True)
    for ax, col, lab in zip(axes, ("fa", "fd"), (r"False allow $-\ \alpha$ (points)",
                                                 r"False deny $-\ \beta$ (points)")):
        for j, (rule, _) in enumerate(RULES[::-1]):
            v = m.loc[m.rule == rule, col].dropna().to_numpy()
            jit = (np.random.default_rng(j).random(len(v)) - 0.5) * 0.5
            ours = rule in OURS
            ax.scatter(v, j + jit, s=6, alpha=0.55, color=BLUE if ours else VERM, lw=0,
                       marker="o" if ours else "^")
            ax.plot([np.median(v)] * 2, [j - 0.32, j + 0.32], color=INK, lw=1.8)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(range(len(RULES)))
        ax.set_yticklabels([n for _, n in RULES[::-1]])
        ax.set_xlabel(lab, color=INK)
        _style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_validity.pdf", bbox_inches="tight")
    plt.close(fig)
    return n_settings


def frontier(r):
    x = r[r.rule.isin(["crc_user", "fixed_band"])]
    m = x.groupby(["family", "dataset", "scorer", "alpha", "rule"])[["fpr_user", "ask_rate"]].mean().reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(TEXTW, 4.6), sharey=True)
    for ax, (ds, title) in zip(axes.flat, DS.items()):
        d = m[m.dataset == ds]
        ours = d[d.rule == "crc_user"]
        for _, s in ours.groupby("scorer"):
            s = s.sort_values("alpha")
            ax.plot(100 * s.fpr_user, 100 * s.ask_rate, color="#cfcfcf", lw=0.8, zorder=1)
        for i, fam in enumerate(FAMILIES):
            f = ours[ours.family == fam]
            if f.empty:
                continue
            best = f.groupby("scorer").ask_rate.mean().idxmin()
            s = f[f.scorer == best].sort_values("alpha")
            ax.plot(100 * s.fpr_user, 100 * s.ask_rate, "-o", color=FAM_COL[i], ms=4, lw=1.8, zorder=3,
                    label=FAM_LAB[fam] if ds == "wu_iqbal" else None)
            b = d[(d.rule == "fixed_band") & (d.scorer == best)].iloc[:1]
            ax.scatter(100 * b.fpr_user, 100 * b.ask_rate, s=40, facecolors="none", edgecolors=FAM_COL[i],
                       lw=1.4, zorder=4)
        for a in ALPHAS[ds]:
            ax.axvline(100 * a, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=2)
        ax.set_title(title, fontsize=9.5, color=INK, fontweight="bold")
        ax.set_xlabel("Per-user false allow (%)", color=INK)
        _style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Ask rate (%)", color=INK)
    fig.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.09), fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_frontier.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r = load()
    n = validity(r)
    frontier(r)
    print("settings per rule:", n, "| figures in", OUT)


if __name__ == "__main__":
    main()
