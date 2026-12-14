"""S11: re-calibrating online from Ask feedback -- and why it needs a random audit.

    python -m src.experiments.s11_online [--smoke]  -> results/s11/{stream.parquet, summary.csv, fig_online.*}

After deployment, every Ask reveals the user's true answer: free labels. But only for ASKED items:
an auto-allowed denial (the leak we want to measure) is never revealed. Re-calibrating on that
feedback is selection-biased: it sees almost no leaks and loosens the threshold.
A fix with a guarantee: a random AUDIT. Each arriving user is, with probability rho, asked about
everything; audit users are a random (exchangeable) sample of the target population, so user-level
CRC on them alone is valid for every other target user (S6: target-only calibration).

Setting: the S6 shifts (scorer and initial thresholds from the SOURCE population); target users
arrive in random order, in batches of 10; thresholds are updated after each batch. alpha = 10%.
Policies:
    static            source thresholds forever
    naive_feedback    source cal + every target row revealed by an Ask so far (biased)
    audit_only@rho    target-only CRC on audit users so far (valid at every step; asks a lot early)
    audit_switch@rho  source thresholds until 10 audit users, then target-only on audit users
Metrics per batch on NON-audit users: per-user false allow / false deny, Ask rate; burden on ALL
users (audits count as Asks on every item).
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.calib import crc
from src.eval import protocol
from src.experiments.s6_shift import shift_scores, shifts

warnings.filterwarnings("ignore")
OUT = Path("results/s11")
ALPHA, BATCH, M_SWITCH = 0.10, 10, 10
RHOS = (0.1, 0.2)
SHIFTS = [("llm_chatbot", "high_concern", "lower_concern"), ("llm_chatbot", "lower_concern", "high_concern"),
          ("cider", "Human", "AI")]


def cal(u, s, y):
    return crc.Thresholds(crc.fdr_threshold(u, s, y, 2 * ALPHA, "user"), crc.fpr_threshold(u, s, y, ALPHA, "user"))


def user_metrics(s, y, th):
    act = crc.decide(s, th)
    d, a = y == 0, y == 1
    return dict(fpr=float((act[d] == "allow").mean()) if d.any() else np.nan,
                fdr=float((act[a] == "deny").mean()) if a.any() else np.nan,
                ask=float((act == "ask").mean()), act=act)


def run_stream(u, s, y, rr, rng, rep):
    src = rr == "cal"
    th0 = cal(u[src], s[src], y[src])
    tusers = rng.permutation(np.unique(u[np.isin(rr, ["pool", "ttest"])]))
    idx = {k: np.nonzero(u == k)[0] for k in tusers}
    audit = {rho: rng.random(len(tusers)) < rho for rho in RHOS}
    pol = {"static": th0, "naive_feedback": th0}
    for rho in RHOS:
        pol[f"audit_only@{rho:g}"] = crc.Thresholds(-np.inf, np.inf)  # nothing known yet: ask everything
        pol[f"audit_switch@{rho:g}"] = th0
    fb = {"u": [u[src]], "s": [s[src]], "y": [y[src]]}  # naive feedback pool starts with source cal
    aud = {rho: [] for rho in RHOS}
    rows = []
    for bstart in range(0, len(tusers), BATCH):
        batch = range(bstart, min(bstart + BATCH, len(tusers)))
        for name, th in pol.items():
            rho = float(name.split("@")[1]) if "@" in name else None
            for i in batch:
                k = tusers[i]
                ix = idx[k]
                is_audit = rho is not None and audit[rho][i]
                m = user_metrics(s[ix], y[ix], th)
                rows.append(dict(rep=rep, batch=bstart // BATCH, policy=name, user=k, audit=bool(is_audit),
                                 fpr=np.nan if is_audit else m["fpr"], fdr=np.nan if is_audit else m["fdr"],
                                 ask=np.nan if is_audit else m["ask"], burden=1.0 if is_audit else m["ask"]))
                if name == "naive_feedback":  # labels revealed only where the system asked
                    asked = m["act"] == "ask"
                    fb["u"].append(u[ix][asked]); fb["s"].append(s[ix][asked]); fb["y"].append(y[ix][asked])
                if is_audit and name.startswith("audit_only"):  # record each audit user once per rho
                    aud[rho].append(ix)
        # update thresholds after the batch
        pol["naive_feedback"] = cal(np.concatenate(fb["u"]), np.concatenate(fb["s"]), np.concatenate(fb["y"]))
        for rho in RHOS:
            if aud[rho]:
                ai = np.concatenate(aud[rho])
                tt = cal(u[ai], s[ai], y[ai])
                pol[f"audit_only@{rho:g}"] = tt
                n_aud = len(aud[rho])
                pol[f"audit_switch@{rho:g}"] = tt if n_aud >= M_SWITCH else th0
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    reps = range(2) if a.smoke else range(50)
    allrows = []
    lab_fns = {(n, sr, tg): f for n, sr, tg, f in shifts()}
    for name, src, tgt in SHIFTS:
        dec, users, _ = protocol.load(name)
        dec = dec.assign(is_hist=protocol.history_mask(dec))
        lab = lab_fns[(name, src, tgt)](users).to_dict()
        t = time.time()
        for rep in reps:
            u, s, y, rr, rng, _ = shift_scores(dec, users, lab, src, tgt, rep)
            for r in run_stream(u, s, y, rr, rng, rep):
                allrows.append(dict(dataset=name, shift=f"{src}->{tgt}", **r))
        print(f"  {name} {src}->{tgt} ({time.time() - t:.0f}s)", flush=True)
    d = pd.DataFrame(allrows)
    sm = summary(d)
    print(sm.to_string())
    if a.smoke:
        return
    d.to_parquet(OUT / "stream.parquet", index=False)
    sm.to_csv(OUT / "summary.csv", index=False)
    plot(d)


def summary(d: pd.DataFrame) -> pd.DataFrame:
    # per rep: mean over non-audit users of the whole stream, then mean / SE over reps
    per_rep = d.groupby(["dataset", "shift", "policy", "rep"]).agg(fpr=("fpr", "mean"), fdr=("fdr", "mean"),
                                                                 ask=("ask", "mean"), burden=("burden", "mean"))
    g = per_rep.groupby(level=["dataset", "shift", "policy"])
    out = g.mean()
    out["fpr_se"] = g.fpr.std(ddof=1) / np.sqrt(g.fpr.count())
    out["fpr_holds"] = out.fpr <= ALPHA + 2 * out.fpr_se
    late = d[d.batch >= d.groupby(["dataset", "shift"]).batch.transform("max") - 2]  # last 3 batches
    out["fpr_late"] = late.groupby(["dataset", "shift", "policy"]).fpr.mean()
    return out.reset_index().round(4)


def plot(d: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.experiments.plots import INK, INK2, SERIES, _style
    show = {"static": ("Static source thresholds", INK2, "--"), "naive_feedback": ("Re-calibrate on Ask feedback (biased)", SERIES[1], "-"),
            "audit_switch@0.1": ("Random audit 10% (switch after 10)", SERIES[0], "-"),
            "audit_only@0.1": ("Random audit 10% (audit-only)", SERIES[2], ":")}
    panels = d[["dataset", "shift"]].drop_duplicates().values.tolist()
    fig, axes = plt.subplots(2, len(panels), figsize=(4.4 * len(panels), 6.2), constrained_layout=True, squeeze=False)
    for j, (ds, sh) in enumerate(panels):
        x = d[(d.dataset == ds) & (d["shift"] == sh)]
        for pol, (lab, col, ls) in show.items():
            z = x[x.policy == pol].groupby("batch")[["fpr", "burden"]].mean()
            axes[0, j].plot(z.index + 1, 100 * z.fpr, ls, color=col, lw=2, label=lab)
            axes[1, j].plot(z.index + 1, 100 * z.burden, ls, color=col, lw=2, label=lab)
        axes[0, j].axhline(100 * ALPHA, color=INK, lw=1, ls=(0, (1, 3)))
        axes[0, j].set_title(f"{ds}: {sh.replace('_concern', '')}", fontsize=9, color=INK, loc="left")
        for i, yl in enumerate(["Per-user false allow (%)", "Ask burden incl. audits (%)"]):
            _style(axes[i, j])
            axes[i, j].set_ylabel(yl, fontsize=8, color=INK2)
        axes[1, j].set_xlabel("Batch of 10 arriving users", fontsize=8, color=INK2)
        axes[1, j].set_ylim(0, 100)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_online.{ext}", dpi=200)


if __name__ == "__main__":
    main()
