"""T9: hybrid screening -- rank candidate scorers by Ask rate at guaranteed risk (not by accuracy).

    python -m src.experiments.t9_hybrid   -> results/screening/{stage1.parquet, stage2.parquet, ranking.csv}

Candidates (all CPU, over cached LLM outputs; datasets with both ic and zs caches):
    LogReg, LightGBM                       feature models (references)
    LLM-ic                                 cached LLM alone (token log-prob)
    H1  LateFusion(LogReg) / (LightGBM)    fixed average of logits
    H7  LogReg+LLM / LightGBM+LLM          LLM outputs as features (covers H5)
Successive halving as pre-registered in the guide: stage 1 = 1 seed x 1 fold, all candidates;
stage 2 = the full 25 splits for every candidate (cheap enough), so we also report whether the
stage-1 ranking would have picked the same winner. Primary metric: Ask rate of crc_user at alpha = 5%
(10% where 5% is infeasible), averaged over datasets' ranks; AUROC and validity also logged.
"""
import time
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import protocol
from src.experiments.pilot import ALPHAS
from src.models import hybrid
from src.models.features import LGBMScorer, LogRegScorer
from src.models.llm_scorer import LLMScorer

warnings.filterwarnings("ignore")
OUT = Path("results/screening")
CANDIDATES = {
    "LogReg": LogRegScorer, "LightGBM": LGBMScorer, "LLM-ic": partial(LLMScorer, "ic", "logprob"),
    "H1 LateFusion(LogReg)": partial(hybrid.LateFusion, LogRegScorer),
    "H1 LateFusion(LightGBM)": partial(hybrid.LateFusion, LGBMScorer),
    "H7 LogReg+LLM": hybrid.LogRegPlusLLM, "H7 LightGBM+LLM": hybrid.LGBMPlusLLM,
}


def datasets():
    return [d for d in ALPHAS if all((hybrid.CACHE / f"{d}_{v}.parquet").exists() for v in ("ic", "zs"))]


def stage(seeds, folds, tag):
    res = []
    for name in datasets():
        for cn, make in CANDIDATES.items():
            t = time.time()
            res.append(protocol.run(name, make, cn, alphas=ALPHAS[name], seeds=seeds, folds=folds, verbose=False))
            print(f"  [{tag}] {name:12s} {cn:26s} {time.time() - t:.0f}s", flush=True)
    return pd.concat(res, ignore_index=True)


def table(r: pd.DataFrame) -> pd.DataFrame:
    q = r[r.rule == "_quality"].groupby(["dataset", "scorer"]).auroc.mean()
    x = r[r.rule == "crc_user"]
    m = x.groupby(["dataset", "scorer", "alpha"])[["ask_rate", "fpr_user", "fdr_user"]].mean().reset_index()
    m = m[m.alpha.isin([0.05, 0.10])]
    w = m.pivot_table(index=["dataset", "scorer"], columns="alpha", values="ask_rate")
    w.columns = [f"ask@{c:g}" for c in w.columns]
    w["auroc"] = q
    w["rank@0.05"] = w.groupby(level="dataset")["ask@0.05"].rank()
    return w.reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not datasets():
        print("no LLM caches yet")
        return
    s1 = stage([0], [0], "stage1")
    s1.to_parquet(OUT / "stage1.parquet", index=False)
    s2 = stage(range(5), range(5), "stage2")
    s2.to_parquet(OUT / "stage2.parquet", index=False)
    t1, t2 = table(s1), table(s2)
    rk = t2.merge(t1[["dataset", "scorer", "rank@0.05"]], on=["dataset", "scorer"], suffixes=("", "_stage1"))
    rk.round(4).to_csv(OUT / "ranking.csv", index=False)
    print(rk.round(3).to_string())
    print("\nmean rank (stage 2):", rk.groupby("scorer")["rank@0.05"].mean().sort_values().round(2).to_dict())


if __name__ == "__main__":
    main()
