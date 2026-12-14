"""T8 + S8: cached LLM scorers through the standard protocol, and the cost of coarse confidence.

    python -m src.experiments.s8_llm [--datasets ...]  -> results/llm/{results.parquet, summary.csv, granularity.csv}

For every dataset with a cache in data/processed/llm_cache/: variants ic / zs x confidence types
(logprob, verbal_greedy, verbal_exp, sample_yn k=5/10, sample_verbal k=5) x 25 splits x all rules.
S8 question: at the same model and the same information, does a coarser confidence (fewer distinct
values) force more Asks at a guaranteed risk? Compared at equal alpha, per dataset.
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import protocol
from src.experiments.pilot import ALPHAS
from src.models.llm_scorer import LLMScorer, confidence

warnings.filterwarnings("ignore")
OUT = Path("results/llm")
CACHE = Path("data/processed/llm_cache")
CONF_GRID = [("logprob", 0), ("verbal_greedy", 0), ("verbal_exp", 0), ("sample_yn", 5), ("sample_yn", 10),
             ("sample_verbal", 5)]


def scorer_name(variant, conf, k):
    return f"LLM-{variant}:{conf}" + (f"@{k}" if k else "")


def granularity(name: str, variant: str) -> list[dict]:
    c = pd.read_parquet(CACHE / f"{name}_{variant}.parquet")
    rows = []
    for conf, k in CONF_GRID:
        s = confidence(c, conf, k or 10)
        rows.append(dict(dataset=name, scorer=scorer_name(variant, conf, k), n_unique=int(len(np.unique(s))),
                         top_value_share=float(pd.Series(s).value_counts(normalize=True).iloc[0])))
    rows.append(dict(dataset=name, scorer=f"LLM-{variant}:mass", yn_mass=float(c.yn_mass.mean()),
                     digit_mass=float(c.digit_mass.mean())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=list(ALPHAS))
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res, gran = [], []
    for name in a.datasets:
        for variant in ("ic", "zs"):
            if not (CACHE / f"{name}_{variant}.parquet").exists():
                print(f"skip {name}/{variant}: no cache")
                continue
            gran += granularity(name, variant)
            for conf, k in CONF_GRID:
                t = time.time()
                sn = scorer_name(variant, conf, k)
                res.append(protocol.run(name, lambda: LLMScorer(variant, conf, k or 10), sn, alphas=ALPHAS[name],
                                        seeds=range(a.seeds), verbose=False))
                print(f"  {name:12s} {sn:28s} {time.time() - t:.0f}s", flush=True)
    if not res:
        return
    r = pd.concat(res, ignore_index=True)
    old = OUT / "results.parquet"
    if old.exists():  # keep other datasets' results when re-running a subset
        prev = pd.read_parquet(old)
        r = pd.concat([prev[~prev.dataset.isin(a.datasets)], r], ignore_index=True)
    r.to_parquet(old, index=False)
    g = pd.DataFrame(gran)
    gp = OUT / "granularity.csv"
    if gp.exists():
        pg = pd.read_csv(gp)
        g = pd.concat([pg[~pg.dataset.isin(a.datasets)], g], ignore_index=True)
    g.to_csv(gp, index=False)
    protocol.summarize(r).to_csv(OUT / "summary.csv")
    q = r[r.rule == "_quality"].groupby(["dataset", "scorer"]).auroc.mean().unstack(0).round(3)
    print(q)


if __name__ == "__main__":
    main()
