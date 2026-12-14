"""C6: workflow-level risk. An agent task needs several permissions; one leaked refusal leaks the task.

    python -m src.experiments.c6_workflow [--splits N]  -> results/c6/{results.parquet, summary.csv}

Workflows
    real    D1 (Wu-Iqbal): each `qid` is one user task ("make me a workout plan") for which the agent
            requests several data types; ~15 tasks per user, 4.2 requests each. The 25% history rule masks
            whole tasks, so a task is either fully revealed or fully a target.
    bundle  all datasets: a user's target rows shuffled (seeded) into bundles of k in {2, 4, 8}: how does
            workflow risk grow with task length when requests are unrelated?

Workflow losses (per user, averaged over their workflows):
    wf_leak    share of the user's workflows with >= 1 denial in which >= 1 denial is auto-allowed
    wf_break   share of workflows with >= 1 allow in which >= 1 allow is auto-denied (the task fails)
    wf_interrupt  share of workflows with >= 1 Ask (the user is interrupted during the task)
Both risk losses are monotone in the thresholds, so user-level CRC applies with the workflow as the row:
    score of a workflow for false allow = max over its denials; for false deny = min over its allows.

Policies
    crc_user        per-request user-level CRC at (alpha, 2 alpha) (the T12 rule)
    crc_user_kbar   per-request CRC at alpha / kbar_deny, 2 alpha / kbar_allow, kbar = mean number of
                    denials (allows) per calibration workflow: a union-bound heuristic, no guarantee
    crc_workflow    workflow-level CRC: E[wf_leak] <= alpha, E[wf_break] <= 2 alpha (exact, Theorem 1)
    fixed_band
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.calib import crc
from src.eval import protocol
from src.eval.metrics import evaluate
from src.experiments.pilot import ALPHAS
from src.models.features import LGBMScorer, LogRegScorer
from src.models.hybrid import LGBMPlusLLM

warnings.filterwarnings("ignore")
OUT = Path("results/c6")
SCORERS = {"LogReg": LogRegScorer, "LightGBM": LGBMScorer, "H7 LightGBM+LLM": LGBMPlusLLM}
KS = (2, 4, 8)


def bundles(df: pd.DataFrame, k: int, seed: int = 0) -> np.ndarray:
    """Workflow id per row: each user's rows in a seeded random order, cut into consecutive bundles of k."""
    rng = np.random.default_rng(seed)
    key = pd.Series(rng.random(len(df)), index=df.index)
    rank = key.groupby(df.user.to_numpy()).rank(method="first").to_numpy().astype(int) - 1
    return (df.user.astype(str) + "|b" + pd.Series(rank // k, index=df.index).astype(str)).to_numpy()


def wf_table(df, s, wf):
    """Binary rows -> per-workflow user, max denial score, min allow score, #denials, #allows."""
    b = df.label3.isin(["allow", "deny"]).to_numpy()
    t = pd.DataFrame({"user": df.user.to_numpy()[b], "wf": wf[b], "s": s[b], "y": df.y.to_numpy()[b]})
    d, a = t[t.y == 0], t[t.y == 1]
    return (d.groupby("wf").agg(user=("user", "first"), s=("s", "max"), k=("s", "size")),
            a.groupby("wf").agg(user=("user", "first"), s=("s", "min"), k=("s", "size")))


def workflow_thresholds(cal, s_cal, wf_cal, alpha, beta):
    d, a = wf_table(cal, s_cal, wf_cal)
    return crc.Thresholds(crc.fdr_threshold(a.user, a.s, np.ones(len(a)), beta),
                          crc.fpr_threshold(d.user, d.s, np.zeros(len(d)), alpha))


def wf_metrics(test, act, wf):
    act = np.asarray(act, dtype=object)
    lab = test.label3.to_numpy()
    t = pd.DataFrame({"user": test.user.to_numpy(), "wf": wf, "deny": lab == "deny", "allow": lab == "allow",
                      "leak": (lab == "deny") & (act == "allow"), "brk": (lab == "allow") & (act == "deny"),
                      "ask": np.isin(lab, ["allow", "deny"]) & (act == "ask"), "bin": np.isin(lab, ["allow", "deny"])})
    w = t.groupby("wf").agg(user=("user", "first"), deny=("deny", "any"), allow=("allow", "any"), leak=("leak", "any"),
                            brk=("brk", "any"), ask=("ask", "any"), n_ask=("ask", "sum"), bin=("bin", "any"))
    out = {}
    for m, base in (("wf_leak", "deny"), ("wf_break", "allow"), ("wf_interrupt", "bin")):
        x = w[w[base]]
        col = {"wf_leak": "leak", "wf_break": "brk", "wf_interrupt": "ask"}[m]
        out[m] = float(x.groupby("user")[col].mean().mean()) if len(x) else np.nan
    x = w[w.bin]
    out["asks_per_wf"] = float(x.n_ask.mean())
    out["n_wf"] = int(len(x))
    return out


def policies(cal, s_cal, wf_cal, alpha):
    beta = 2 * alpha
    cb = cal.label3.isin(["allow", "deny"]).to_numpy()
    cu, cs, cy = cal.user.to_numpy()[cb], s_cal[cb], cal.y.to_numpy()[cb]
    d, a = wf_table(cal, s_cal, wf_cal)
    kd, ka = float(d.k.mean()), float(a.k.mean())
    th = {"crc_user": crc.Thresholds(crc.fdr_threshold(cu, cs, cy, beta), crc.fpr_threshold(cu, cs, cy, alpha)),
          "crc_user_kbar": crc.Thresholds(crc.fdr_threshold(cu, cs, cy, beta / ka),
                                          crc.fpr_threshold(cu, cs, cy, alpha / kd)),
          "crc_workflow": workflow_thresholds(cal, s_cal, wf_cal, alpha, beta)}
    return th, kd, ka


def run(name, splits, scorers):
    dec, users, sp = protocol.load(name)
    hist = protocol.history_mask(dec)
    dec = dec.assign(is_hist=hist)
    designs = ({"real": None} if name == "wu_iqbal" else {}) | {f"bundle{k}": k for k in KS}
    rows = []
    pairs = [(s, f) for s in range(5) for f in range(5)][:splits]
    for sn in scorers:
        t0 = time.time()
        for seed, fold in pairs:
            role = dec.user.map(sp[(sp.seed == seed) & (sp.fold == fold)].set_index("user").role).to_numpy()
            tr = role == "train"
            fit_rows, tgt = tr | (~tr & hist), ~tr & ~hist
            sc = SCORERS[sn]().fit(dec[fit_rows], users)
            s = np.clip(np.asarray(sc.predict(dec[tgt]), float), 0, 1)
            tdf, rt = dec[tgt].reset_index(drop=True), role[tgt]
            for design, k in designs.items():
                wf = (tdf.user.astype(str) + "|q" + tdf.qid.astype(str)).to_numpy() if k is None \
                    else bundles(tdf, k, seed=1000 * seed + fold)
                cm, tm = rt == "cal", rt == "test"
                cal, test, s_cal, s_test = tdf[cm], tdf[tm], s[cm], s[tm]
                for alpha in ALPHAS[name]:
                    th, kd, ka = policies(cal, s_cal, wf[cm], alpha)
                    acts = {p: crc.decide(s_test, t) for p, t in th.items()} | {"fixed_band": crc.fixed_band(s_test)}
                    for p, act in acts.items():
                        r = dict(dataset=name, scorer=sn, seed=seed, fold=fold, design=design, alpha=alpha,
                                 policy=p, kbar_deny=kd, kbar_allow=ka,
                                 tau_lo=th[p].tau_lo if p in th else 0.25, tau_hi=th[p].tau_hi if p in th else 0.75)
                        r.update(evaluate(test, act))
                        r.update(wf_metrics(test, act, wf[tm]))
                        rows.append(r)
        print(f"  {name:12s} {sn:18s} {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=25)
    ap.add_argument("--datasets", nargs="*", default=list(ALPHAS))
    ap.add_argument("--scorers", nargs="*", default=list(SCORERS))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = pd.concat([run(n, a.splits, a.scorers) for n in a.datasets], ignore_index=True)
    r.to_parquet(out / "results.parquet", index=False)
    m = r.groupby(["dataset", "design", "scorer", "alpha", "policy"])[
        ["fpr_user", "fdr_user", "ask_rate", "wf_leak", "wf_break", "wf_interrupt", "asks_per_wf", "kbar_deny"]].mean()
    m.round(4).to_csv(out / "summary.csv")
    print(m.xs(a.scorers[0], level="scorer").round(3).to_string())


if __name__ == "__main__":
    main()
