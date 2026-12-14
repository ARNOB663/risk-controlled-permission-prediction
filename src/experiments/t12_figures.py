"""T12 figures fixed in advance (docs/analysis_plan.md §7, figures 1-2).

    python -m src.experiments.t12_figures  -> results/t12/analysis/fig_{frontier,validity}.{png,pdf}

fig_frontier: per dataset, Ask rate vs realised per-user false allow. Every scorer's user-level CRC
              over the alpha grid as a thin grey line; the best scorer of each family (lowest mean Ask)
              coloured; the NCF-CG fixed band of each family's best scorer as a hollow marker.
fig_validity: per rule, realised minus target (false allow - alpha, false deny - beta) over all
              settings; zero line = target.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiments.plots import DS, GRID, INK, INK2, SERIES, _style

IN = Path("results/t12")
OUT = IN / "analysis"
FAMILIES = {"cheap": "Feature models", "neural": "Neural / graph (NCF-CG etc.)", "llm": "LLM alone",
            "hybrid": "Hybrid (T9)"}


def load():
    rs = []
    for g in FAMILIES:
        for f in sorted((IN / g).glob("*_results.parquet")):
            if "_smoke" not in f.name:
                rs.append(pd.read_parquet(f).assign(family=g))
    r = pd.concat(rs, ignore_index=True)
    return r[r.rule != "_failed"]


def frontier(r):
    x = r[r.rule.isin(["crc_user", "fixed_band"])]
    m = x.groupby(["family", "dataset", "scorer", "alpha", "rule"])[["fpr_user", "ask_rate"]].mean().reset_index()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, (ds, title) in zip(axes, DS.items()):
        d = m[m.dataset == ds]
        ours = d[d.rule == "crc_user"]
        for _, s in ours.groupby("scorer"):
            s = s.sort_values("alpha")
            ax.plot(s.fpr_user, s.ask_rate, color=GRID, lw=0.9, zorder=1)
        for i, fam in enumerate(FAMILIES):
            f = ours[ours.family == fam]
            if f.empty:
                continue
            best = f.groupby("scorer").ask_rate.mean().idxmin()
            s = f[f.scorer == best].sort_values("alpha")
            ax.plot(s.fpr_user, s.ask_rate, "-o", color=SERIES[i], ms=3.5, lw=1.6, zorder=3,
                    label=f"{FAMILIES[fam]}" if ds == "wu_iqbal" else None)
            b = d[(d.rule == "fixed_band") & (d.scorer == best)].iloc[:1]
            ax.scatter(b.fpr_user, b.ask_rate, s=42, facecolors="none", edgecolors=SERIES[i], lw=1.4, zorder=4)
        for a in protocol_alphas(ds):
            ax.axvline(a, color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=2)
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("per-user false allow", fontsize=8, color=INK2)
        _style(ax)
    axes[0].set_ylabel("Ask rate", fontsize=8, color=INK2)
    fig.legend(fontsize=8, frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    fig.text(0.5, -0.04, "Lines: user-level CRC over the α grid (dotted verticals = α targets); grey = every "
             "scorer, colour = best of each family; hollow = NCF-CG fixed band on that scorer.",
             ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_frontier.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def protocol_alphas(ds):
    from src.experiments.pilot import ALPHAS
    return ALPHAS[ds]


def validity(r):
    rules = ["crc_user", "crc_user_tail", "ltt_user", "crc_user_group", "crc_decision", "mondrian_sets",
             "conformal_sets", "sgr", "chow_isotonic", "conf_cutoff", "crc_user_matchband", "fixed_band"]
    x = r[r.rule.isin(rules)]
    x = x.assign(beta=np.where(x.rule == "crc_user_matchband", x.beta_band, 2 * x.alpha))  # matchband: own beta
    m = x.groupby(["dataset", "scorer", "alpha", "rule"])[["fpr_user", "fdr_user", "beta"]].mean().reset_index()
    m["fa"] = 100 * (m.fpr_user - m.alpha)
    m["fd"] = 100 * (m.fdr_user - m.beta)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, col, lab in zip(axes, ("fa", "fd"), ("false allow − α (pts)", "false deny − β (pts)")):
        for j, rule in enumerate(rules[::-1]):
            v = m.loc[m.rule == rule, col].dropna().to_numpy()
            ours = rule in ("crc_user", "crc_user_tail", "ltt_user", "crc_user_group")
            jit = (np.random.default_rng(j).random(len(v)) - 0.5) * 0.5
            ax.scatter(v, j + jit, s=5, alpha=0.45, color=SERIES[0] if ours else SERIES[1], lw=0)
            ax.plot([np.median(v)] * 2, [j - 0.3, j + 0.3], color=INK, lw=1.4)
        ax.axvline(0, color=INK, lw=0.9)
        ax.set_yticks(range(len(rules)))
        ax.set_yticklabels(rules[::-1], fontsize=7.5)
        ax.set_xlabel(lab, fontsize=8, color=INK2)
        _style(ax)
    fig.text(0.5, -0.06, "One dot per setting (dataset × scorer × α), mean over 25 splits; bar = median. "
             "Blue = ours, orange = baselines. Right of 0 = over target (descriptive; tests in validity_bootstrap.csv).\n"
             "β = 2α, except crc_user_matchband (β = the band's own false-deny rate on calibration users); "
             "crc_user_group targets each group, not the pooled rate.",
             ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_validity.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r = load()
    frontier(r)
    validity(r)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
