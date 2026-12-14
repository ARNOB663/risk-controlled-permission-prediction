"""T16: a second LLM family. OLMo-2-1124-7B-Instruct (Kaggle jobs rcpp-t16-olmo-{a,b}) through the same protocol
as Qwen2.5-7B (T8 / T12 / T15), to test whether the LLM findings depend on the model family. Design and
hypotheses: docs/32_second_family.md (fixed before the OLMo scores were computed).

    python -m src.experiments.t16_family  -> results/t16/{results.parquet, summary.csv}

Scorers (OLMo caches in data/processed/llm_cache_olmo/):
    OLMo-2-7b:{ic,zs}:{logprob,verbal_exp}   the LLM alone (as T15)
    H7 LightGBM+OLMo, H7 LogReg+OLMo         the T9 hybrids with OLMo features instead of Qwen features
The Qwen2.5-7B counterparts are in results/t15 (LLM alone) and results/t12/hybrid (H7).
The injection part of T16 reuses C7:
    python -m src.experiments.c7_injection --clean data/processed/llm_cache_olmo \\
        --inj data/processed/llm_cache_olmo_inj --out results/c7_olmo
T18 (docs/36 §4) reuses it: --cache data/processed/llm_cache_q14 --out results/t18 --label Qwen2.5-14b Q14
"""
import argparse
import time
import warnings
from pathlib import Path

import pandas as pd

from src.eval import protocol
from src.experiments.pilot import ALPHAS
from src.models.hybrid import LGBMPlusLLM, LogRegPlusLLM
from src.models.llm_scorer import LLMScorer

warnings.filterwarnings("ignore")
OUT = Path("results/t16")
CACHE = "data/processed/llm_cache_olmo"


def scorers(cache, label="OLMo-2-7b", short="OLMo"):
    class H7LGBM(LGBMPlusLLM):
        cache_dir = cache

    class H7LogReg(LogRegPlusLLM):
        cache_dir = cache

    s = {f"{label}:{v}:{c}": (lambda v=v, c=c: LLMScorer(v, c, cache_dir=cache))
         for v in ("ic", "zs") for c in ("logprob", "verbal_exp")}
    s.update({f"H7 LightGBM+{short}": H7LGBM, f"H7 LogReg+{short}": H7LogReg})
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--datasets", nargs="*", default=list(ALPHAS))
    ap.add_argument("--label", nargs=2, default=["OLMo-2-7b", "OLMo"], help="scorer names (T18: Qwen2.5-14b Q14)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = []
    for name in a.datasets:
        if not all((Path(a.cache) / f"{name}_{v}.parquet").exists() for v in ("ic", "zs")):
            print(f"skip {name}: OLMo caches missing")
            continue
        for sn, mk in scorers(a.cache, *a.label).items():
            t = time.time()
            res.append(protocol.run(name, mk, sn, alphas=ALPHAS[name], verbose=False))
            print(f"  {name:12s} {sn:28s} {time.time() - t:.0f}s", flush=True)
    r = pd.concat(res, ignore_index=True)
    r.to_parquet(out / "results.parquet", index=False)
    x = r[r.rule.isin(["crc_user", "_oracle_test", "fixed_band", "ltt_user"])]
    s = x.groupby(["dataset", "scorer", "alpha", "rule"])[["ask_rate", "fpr_user", "fdr_user"]].mean()
    q = r[r.rule == "_quality"].groupby(["dataset", "scorer"]).auroc.mean()
    s.join(q).round(4).to_csv(out / "summary.csv")
    print(s.xs("crc_user", level="rule").xs(0.10, level="alpha").round(3).to_string()
          if 0.10 in r.alpha.unique() else s.head())


if __name__ == "__main__":
    main()
