"""S2 figure.  python -m src.experiments.plots_s2  -> results/s2/fig_individual.{png,pdf}

One panel per dataset, logistic-regression scorer, alpha = 10%, gamma = 2 alpha = 20%.
x: share of test users whose own false-allow rate exceeds gamma; y: Ask rate.
Line = our tail rule as eps goes 20% -> 10% -> 5% (the price of protecting every user);
filled square = average-only guarantee (crc_user); hollow markers = naive and fixed band.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.experiments.plots import DS, INK, INK2, SERIES, _style
from pathlib import Path

OUT = Path("results/s2")
SC, ALPHA = "LogRegScorer", 0.10


def main():
    s = pd.read_csv(OUT / "summary.csv")
    s = s[(s.scorer == SC) & (s.alpha == ALPHA)]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), constrained_layout=True)
    for ax, (ds, title) in zip(axes, DS.items()):
        d = s[s.dataset == ds]
        w = d[(d.rule == "tail_sweep") & (d.gamma_mult == 2)].sort_values("eps", ascending=False)
        avg = d[d.rule == "crc_user"].iloc[0]
        xs = [100 * avg.tail_share] + list(100 * w.tail_share)
        ys = [100 * avg.ask_rate] + list(100 * w.ask_rate)
        ax.plot(xs, ys, "-", color=SERIES[0], lw=2)
        ax.plot(100 * w.tail_share, 100 * w.ask_rate, "o", color=SERIES[0], ms=6, label="Ours, per-user tail (ε = 20, 10, 5%)")
        for _, r in w.iterrows():
            ax.annotate(f"ε={r.eps:.0%}", (100 * r.tail_share, 100 * r.ask_rate), textcoords="offset points",
                        xytext=(6, -3), fontsize=7, color=INK2)
        ax.plot(100 * avg.tail_share, 100 * avg.ask_rate, "s", color=SERIES[0], ms=7, label="Ours, average only")
        for rule, color, lab in (("crc_decision", SERIES[1], "Naive per-decision"), ("fixed_band", SERIES[3], "NCF-CG fixed band")):
            r = d[d.rule == rule].iloc[0]
            ax.plot(100 * r.tail_share, 100 * r.ask_rate, "o", mfc="white", mec=color, mew=2, ms=9, label=lab)
        _style(ax)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Users with own false-allow > 20% (%)", fontsize=8, color=INK2)
        ax.set_xlim(left=0)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Ask rate (%)", fontsize=9, color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_individual.{ext}", dpi=200)
    print("wrote", OUT / "fig_individual.png")


if __name__ == "__main__":
    main()
