"""S9: cost / utility -- turning the alpha knob into a decision a deployer can make.

    python -m src.experiments.s9_cost   -> results/s9/{costs.csv, best_alpha.csv, fig_cost.*}

Costs per binary decision, in units of one Ask prompt (c_ask = 1):
    c_leak  in {2, 5, 10, 20, 50}   an auto-allowed denial (privacy harm)
    c_deny  in {0.5, 1, 2}          an auto-denied allow (lost utility)
Per-user cost rate = (c_leak * FA + c_deny * FD + 1 * Ask) / binary decisions, averaged over users
(the same per-user view as the guarantee). Reference points: always ask = 1.
Uses the per-user counts saved by S7 (results/s7/per_user.parquet: pilot scorers, all rules, alpha grid).
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results/s9")
C_LEAK = (2, 5, 10, 20, 50)
C_DENY = (0.5, 1, 2)
RULES = ["crc_user", "crc_user_tail", "ltt_user", "crc_decision", "fixed_band", "conf_cutoff", "chow_isotonic",
         "sgr", "conformal_sets"]


def per_user_rates(pu: pd.DataFrame) -> pd.DataFrame:
    k = ["dataset", "scorer", "alpha", "rule", "user"]
    g = pu[pu.rule.isin(RULES)].groupby(k, observed=True)[["fa", "fd", "ask_bin", "n_bin"]].sum()
    g = g[g.n_bin > 0]
    return (g[["fa", "fd", "ask_bin"]].div(g.n_bin, axis=0)).reset_index()


def costs(r: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cl in C_LEAK:
        for cd in C_DENY:
            c = cl * r.fa + cd * r.fd + r.ask_bin
            m = r.assign(cost=c).groupby(["dataset", "scorer", "alpha", "rule"], observed=True).cost.mean()
            rows.append(m.reset_index().assign(c_leak=cl, c_deny=cd))
    return pd.concat(rows, ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pu = pd.read_parquet("results/s7/per_user.parquet")
    c = costs(per_user_rates(pu))
    c.to_csv(OUT / "costs.csv", index=False)
    # best alpha per rule (min over the alpha grid), per cost setting
    best = c.loc[c.groupby(["dataset", "scorer", "rule", "c_leak", "c_deny"], observed=True).cost.idxmin()]
    best = best.rename(columns={"alpha": "best_alpha", "cost": "best_cost"})
    best.to_csv(OUT / "best_alpha.csv", index=False)
    # headline: for c_deny = 1, best alpha of ours and its cost vs the fixed band and the best other rule
    b = best[best.c_deny == 1]
    piv = b.pivot_table(index=["dataset", "scorer", "c_leak"], columns="rule", values="best_cost", observed=True)
    piv["ours_vs_band"] = piv.crc_user / piv.fixed_band
    others = [r for r in RULES if r not in ("crc_user", "crc_user_tail", "ltt_user")]
    piv["ours_vs_best_other"] = piv.crc_user / piv[others].min(axis=1)
    piv["best_other"] = piv[others].idxmin(axis=1)
    piv.round(4).to_csv(OUT / "headline.csv")
    ba = b[b.rule == "crc_user"].groupby(["dataset", "c_leak"]).best_alpha.agg(lambda x: x.mode().iloc[0])
    print("best alpha for ours (mode over scorers), c_deny = 1:")
    print(ba.unstack())
    print("\nours / fixed band cost (median over scorers):")
    print(piv.ours_vs_band.groupby(level=["dataset", "c_leak"]).median().unstack().round(2))
    print("\nours / best non-guaranteed rule (median over scorers):")
    print(piv.ours_vs_best_other.groupby(level=["dataset", "c_leak"]).median().unstack().round(2))
    plot(c)


def plot(c: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.experiments.plots import DS, INK, INK2, SERIES, _style
    show = {"crc_user": ("Ours (best α)", SERIES[0], "-"), "crc_decision": ("Naive per-decision (best α)", SERIES[1], "--"),
            "fixed_band": ("NCF-CG fixed band", SERIES[3], ":"), "chow_isotonic": ("Chow rule (best α)", SERIES[2], "-.")}
    x = c[(c.c_deny == 1) & (c.scorer == "LogRegScorer")]
    best = x.groupby(["dataset", "rule", "c_leak"]).cost.min().reset_index()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), constrained_layout=True)
    for ax, (ds, title) in zip(axes, DS.items()):
        d = best[best.dataset == ds]
        for rule, (lab, col, ls) in show.items():
            z = d[d.rule == rule].sort_values("c_leak")
            ax.plot(z.c_leak, z.cost, ls, marker="o", color=col, lw=2, ms=4, label=lab)
        ax.axhline(1.0, color=INK2, lw=1, ls=(0, (1, 3)))
        ax.text(2, 1.0, " always ask", va="bottom", fontsize=7, color=INK2)
        _style(ax)
        ax.set_xscale("log")
        ax.set_xticks(C_LEAK)
        ax.set_xticklabels([str(v) for v in C_LEAK])
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Cost of one leak (in Ask prompts)", fontsize=8, color=INK2)
    axes[0].set_ylabel("Expected cost per decision", fontsize=9, color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_cost.{ext}", dpi=200)


if __name__ == "__main__":
    main()
