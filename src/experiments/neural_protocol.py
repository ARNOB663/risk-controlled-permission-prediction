"""T7b: neural / graph scorers through OUR per-user protocol (burden at guaranteed risk).

    python -m src.experiments.neural_protocol --dataset wu_iqbal --smoke
    python -m src.experiments.neural_protocol --dataset wu_iqbal        # 25 splits -> results/neural/
"""
import argparse
import time
import warnings
from pathlib import Path

import pandas as pd

from src.eval import protocol
from src.experiments.pilot import ALPHAS
from src.models import neural as N

warnings.filterwarnings("ignore")
OUT = Path("results/neural")


def models(dataset):
    m = {
        "CF": lambda: N.CF(),
        "NCF": lambda: N.NCF(),
        "LightGCN": lambda: N.LightGCN(),
        "NGCF": lambda: N.NGCF(),
        "NCF-CG (no gate)": lambda: N.NeuralCF(use_gate=False, lam_comp=0.0),
    }
    if dataset == "wu_iqbal":  # the compliance gate exists only for D1
        m["ABAC-ML"] = lambda: N.ABACML()
        m["NCF-CG"] = lambda: N.NCFCG()
    return m


def main(dataset, smoke):
    OUT.mkdir(parents=True, exist_ok=True)
    seeds, folds = ([0], [0]) if smoke else (range(5), range(5))
    res = []
    for name, make in models(dataset).items():
        t = time.time()
        r = protocol.run(dataset, make, name, alphas=ALPHAS[dataset], seeds=seeds, folds=folds, verbose=False)
        res.append(r)
        q = r[r.rule == "_quality"].auroc.mean()
        c = r[(r.rule == "crc_user") & (r.alpha == 0.05)]
        print(f"{dataset} {name:18s} {time.time() - t:6.0f}s AUROC={q:.3f} | crc_user@5%: "
              f"fpr_user={c.fpr_user.mean():.3f} ask={c.ask_rate.mean():.3f}", flush=True)
    out = pd.concat(res, ignore_index=True)
    out.to_parquet(OUT / f"{dataset}{'_smoke' if smoke else ''}.parquet", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.dataset, a.smoke)
