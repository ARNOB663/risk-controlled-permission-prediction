"""T6 pilot: cheap CPU scorers x all datasets x 25 frozen splits x all decision rules.

    python -m src.experiments.pilot   -> results/pilot/{results.parquet, summary.csv, quality.csv}
"""
import time
import warnings
from pathlib import Path

import pandas as pd

from src.eval import protocol
from src.models.features import LGBMScorer, LogRegScorer
from src.models.simple import ItemMean, UserItemLogit

warnings.filterwarnings("ignore")
OUT = Path("results/pilot")
SCORERS = [ItemMean, UserItemLogit, LogRegScorer, LGBMScorer]
ALPHAS = {"wu_iqbal": (0.05, 0.10, 0.15), "cider": (0.05, 0.10, 0.15),
          "llm_health": (0.01, 0.05, 0.10, 0.15), "llm_chatbot": (0.01, 0.05, 0.10, 0.15)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    allres = []
    for name, alphas in ALPHAS.items():
        for sc in SCORERS:
            t = time.time()
            r = protocol.run(name, sc, sc.__name__, alphas=alphas, verbose=False)
            allres.append(r)
            print(f"{name:12s} {sc.__name__:14s} done in {time.time() - t:.0f}s", flush=True)
    res = pd.concat(allres, ignore_index=True)
    res.to_parquet(OUT / "results.parquet", index=False)
    protocol.summarize(res).to_csv(OUT / "summary.csv")
    q = res[res.rule == "_quality"].groupby(["dataset", "scorer"])[["auroc", "acc05"]].agg(["mean", "std"])
    q.round(4).to_csv(OUT / "quality.csv")
    print(q.round(3))


if __name__ == "__main__":
    main()
