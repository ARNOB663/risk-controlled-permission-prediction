"""T7: reproduce NCF-CG Table 3 on its own protocol (D1, question-stratified 5 folds x 5 seeds).

    python -m src.experiments.repro_ncfcg --smoke     # 1 seed x 1 fold, all models, timings
    python -m src.experiments.repro_ncfcg             # full run -> results/repro_ncfcg/

Protocol (NCF-CG Sect. 4.1-4.2): PER-USER question folds -- for each user 4/5 of their questions
are training, 1/5 test; other users' answers to a user's test questions stay in training. Labels from the fixed band
(>= 0.75 AlwaysAllow, < 0.25 NeverAllow, else Ask). Metrics (Eq. 10): positive class =
AlwaysAllow; Ask is a non-decision. NCF-CG aggregates the 5 seeds by MAJORITY VOTE per decision
(an ensemble); we report that and the single-seed mean. Vote ties -> label of the mean score.
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.models import neural as N

warnings.filterwarnings("ignore")
OUT = Path("results/repro_ncfcg")
MODELS = {
    "CF": lambda s: N.CF(seed=s),
    "NCF": lambda s: N.NCF(seed=s),
    "NGCF": lambda s: N.NGCF(seed=s),
    "LightGCN": lambda s: N.LightGCN(seed=s),
    "ABAC-ML": lambda s: N.ABACML(),
    "NCF-CG": lambda s: N.NCFCG(seed=s),
    "NCF-CG w/o gate": lambda s: N.NeuralCF(use_gate=False, seed=s),
    "NCF-CG w/o GAT": lambda s: N.NeuralCF(context="embed", seed=s),
    "NCF-CG w/o L_comp": lambda s: N.NeuralCF(lam_comp=0.0, seed=s),
    "NCF-CG w/o L_sim": lambda s: N.NeuralCF(lam_sim=0.0, seed=s),
}
PAPER = {  # NCF-CG Table 3 / Table 4: accuracy, FPR
    "CF": (82.93, 23.11), "NCF": (85.83, 15.70), "NGCF": (86.53, 15.01), "LightGCN": (87.27, 13.07),
    "ABAC-ML": (86.34, 14.92), "NCF-CG": (89.20, 11.73), "NCF-CG w/o gate": (83.50, 19.53),
    "NCF-CG w/o GAT": (85.69, 16.95), "NCF-CG w/o L_comp": (84.90, 18.24), "NCF-CG w/o L_sim": (86.30, 15.83),
}


def _set(m, stop_on):
    m.stop_on = stop_on
    return m


def band(s):
    return np.where(s >= 0.75, "AA", np.where(s < 0.25, "NA", "Ask"))


def metrics(lab, y, s=None):
    from sklearn.metrics import roc_auc_score
    aa, na = lab == "AA", lab == "NA"
    allow, deny = y == 1, y == 0
    tp, fp = (aa & allow).sum(), (aa & deny).sum()
    acc = (tp + (na & deny).sum()) / len(y)
    prec = tp / max(aa.sum(), 1)
    rec = tp / allow.sum()
    return dict(acc=100 * acc, prec=100 * prec, rec=100 * rec, f1=100 * 2 * prec * rec / max(prec + rec, 1e-9),
                fpr=100 * fp / deny.sum(), fnr=100 * (1 - rec), ask=100 * (lab == "Ask").mean(),
                **({} if s is None else dict(acc05=100 * ((s > 0.5) == (y == 1)).mean(), auroc=roc_auc_score(y, s))))


def main(smoke=False, stop_on="loss"):
    for k, f in list(MODELS.items()):
        if k != "ABAC-ML":
            MODELS[k] = (lambda f: (lambda s: _set(f(s), stop_on)))(f)
    dec = pd.read_parquet("data/processed/wu_iqbal_decisions.parquet")
    b = dec[dec.in_benchmark].reset_index(drop=True)
    qs = pd.read_parquet("data/splits/wu_iqbal_question_splits.parquet")
    seeds, folds = ([0], [0]) if smoke else (range(5), range(5))
    OUT.mkdir(parents=True, exist_ok=True)
    rows, preds = [], {}
    for name, make in MODELS.items():
        t0 = time.time()
        S = np.full((len(seeds), len(b)), np.nan)
        for si, seed in enumerate(seeds):
            key = qs[qs.seed == seed].set_index(["user", "qid"]).fold
            fold_of = pd.Series(pd.MultiIndex.from_arrays([b.user, b.qid]).map(key))
            for fold in folds:
                te = (fold_of == fold).to_numpy()
                m = make(seed).fit(b[~te], None)
                S[si, te] = m.predict(b[te])
        dt = time.time() - t0
        y = b.y.to_numpy()
        done = ~np.isnan(S).any(0)
        single = pd.DataFrame([metrics(band(S[i, done]), y[done], S[i, done]) for i in range(len(seeds))]).mean()
        r = dict(model=name, seconds=round(dt, 1), **{f"{k}_1seed": v for k, v in single.items()})
        if not smoke:
            labs = np.array([band(S[i]) for i in range(len(seeds))])
            vote = []
            for j in range(len(b)):
                v, c = np.unique(labs[:, j], return_counts=True)
                top = v[c == c.max()]
                vote.append(top[0] if len(top) == 1 else band(np.array([S[:, j].mean()]))[0])
            r.update({f"{k}_vote": v for k, v in metrics(np.array(vote), y).items()})
            preds[name] = S.mean(0)
        r["paper_acc"], r["paper_fpr"] = PAPER[name]
        rows.append(r)
        print(f"{name:18s} {dt:6.1f}s  acc1={r['acc_1seed']:.2f} fpr1={r['fpr_1seed']:.2f} ask1={r['ask_1seed']:.2f} acc05={r['acc05_1seed']:.2f} auc={r['auroc_1seed']:.3f}"
              + (f" | vote acc={r['acc_vote']:.2f} fpr={r['fpr_vote']:.2f}" if not smoke else "")
              + f" | paper {PAPER[name][0]:.2f}/{PAPER[name][1]:.2f}", flush=True)
    res = pd.DataFrame(rows)
    tag = f"_{stop_on}"
    res.to_csv(OUT / (f"smoke{tag}.csv" if smoke else f"table3{tag}.csv"), index=False)
    if not smoke:
        pd.DataFrame(preds).assign(user=b.user, qid=b.qid, y=b.y).to_parquet(OUT / f"mean_scores{tag}.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stop_on", default="loss", choices=["loss", "acc"])
    a = ap.parse_args()
    main(a.smoke, a.stop_on)
