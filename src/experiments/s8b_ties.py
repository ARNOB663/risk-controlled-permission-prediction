"""S8b: can the cost of coarse LLM confidence (S8) be removed by breaking ties?

    python -m src.experiments.s8b_ties [--datasets ...]  -> results/llm_ties/{results.parquet, summary.csv}

Coarse confidences (verbalized 0-9, k sampled Yes/No answers) put many rows on one value. A threshold
cannot split a tie block, so CRC must ask the whole block. Two tie-breakers that keep the guarantee
(the secondary score is a fixed function of the row, or independent noise, so calibration and test
rows stay exchangeable):
    random    independent U(0, 1) per row and split (randomised decisions inside a tie block)
    itemmean  the item's allow rate among training users (src/models/simple.ItemMean): what any
              deployer without log-probs (API-only LLM) can compute
Score = (s + w * secondary) / (1 + w), w = 1e-4: inside [0, 1] and strictly below the smallest gap
between levels (1/45), so the coarse order is never changed, only refined.
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import protocol
from src.experiments.pilot import ALPHAS
from src.models.llm_scorer import LLMScorer
from src.models.simple import ItemMean

warnings.filterwarnings("ignore")
OUT = Path("results/llm_ties")
CACHE = Path("data/processed/llm_cache")
COARSE = [("verbal_greedy", 0), ("sample_yn", 5), ("sample_yn", 10), ("sample_verbal", 5)]
W = 1e-4


class TieBreak:
    def __init__(self, primary, how: str, seed: int = 0):
        self.primary, self.how, self.rng = primary, how, np.random.default_rng(seed)
        self.sec = ItemMean() if how == "itemmean" else None

    def fit(self, df, users):
        self.primary.fit(df, users)
        if self.sec is not None:
            self.sec.fit(df, users)
        return self

    def predict(self, df):
        s = np.asarray(self.primary.predict(df), float)
        sec = self.rng.random(len(df)) if self.sec is None else np.clip(self.sec.predict(df), 0, 1)
        return (s + W * sec) / (1 + W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=list(ALPHAS))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = []
    for name in a.datasets:
        for variant in ("ic", "zs"):
            if not (CACHE / f"{name}_{variant}.parquet").exists():
                print(f"skip {name}/{variant}: no cache")
                continue
            for conf, k in COARSE:
                for how in ("random", "itemmean"):
                    t = time.time()
                    sn = f"LLM-{variant}:{conf}" + (f"@{k}" if k else "") + f"+{how}"
                    seeds = iter(range(10 ** 6))  # a fresh random stream for every split
                    res.append(protocol.run(
                        name, lambda: TieBreak(LLMScorer(variant, conf, k or 10), how, next(seeds)), sn,
                        alphas=ALPHAS[name], seeds=range(5), verbose=False))
                    print(f"  {name:12s} {sn:36s} {time.time() - t:.0f}s", flush=True)
    if not res:
        return
    r = pd.concat(res, ignore_index=True)
    old = OUT / "results.parquet"
    if old.exists():
        prev = pd.read_parquet(old)
        r = pd.concat([prev[~prev.dataset.isin(a.datasets)], r], ignore_index=True)
    r.to_parquet(old, index=False)
    protocol.summarize(r).to_csv(OUT / "summary.csv")


if __name__ == "__main__":
    main()
