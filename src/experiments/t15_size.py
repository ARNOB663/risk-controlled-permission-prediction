"""T15: LLM model-size ablation (Qwen2.5-Instruct 0.5B / 1.5B / 3B from Kaggle job rcpp-t15-llm-size, 7B from T8).

    python -m src.experiments.t15_size  -> results/t15/{results.parquet, summary.csv}

Caches: data/processed/llm_cache_<size>/<dataset>_<ic|zs>.parquet (7B: data/processed/llm_cache/).
For every size x variant: log-prob and verbalized-expectation confidence through the full protocol.
Questions: does a bigger model ask less at the same guaranteed risk? Does validity depend on size
(it should not)? Where does the LLM alone stop being worse than the cheap feature models?
"""
import time
import warnings
from pathlib import Path

import pandas as pd

from src.eval import protocol
from src.experiments.pilot import ALPHAS
from src.models.llm_scorer import LLMScorer

warnings.filterwarnings("ignore")
OUT = Path("results/t15")
SIZES = {"0.5b": "data/processed/llm_cache_0.5b", "1.5b": "data/processed/llm_cache_1.5b",
         "3b": "data/processed/llm_cache_3b", "7b": "data/processed/llm_cache"}
CONFS = ("logprob", "verbal_exp")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = []
    for name, alphas in ALPHAS.items():
        for size, d in SIZES.items():
            for v in ("ic", "zs"):
                if not (Path(d) / f"{name}_{v}.parquet").exists():
                    print(f"skip {name} {size} {v}")
                    continue
                for conf in CONFS:
                    t = time.time()
                    sn = f"Qwen2.5-{size}:{v}:{conf}"
                    r = protocol.run(name, lambda: LLMScorer(v, conf, cache_dir=d), sn, alphas=alphas, verbose=False)
                    res.append(r.assign(size=size, variant=v, conf=conf))
                    print(f"  {name:12s} {sn:30s} {time.time() - t:.0f}s", flush=True)
    r = pd.concat(res, ignore_index=True)
    r.to_parquet(OUT / "results.parquet", index=False)
    x = r[r.rule.isin(["crc_user", "_oracle_test", "fixed_band", "ltt_user"])]
    s = x.groupby(["dataset", "variant", "conf", "size", "alpha", "rule"])[["ask_rate", "fpr_user", "fdr_user"]].mean()
    q = r[r.rule == "_quality"].groupby(["dataset", "variant", "conf", "size"]).auroc.mean()
    s.join(q).round(4).to_csv(OUT / "summary.csv")


if __name__ == "__main__":
    main()
