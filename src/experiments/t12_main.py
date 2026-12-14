"""T12: main experiments, exactly as pre-registered in docs/analysis_plan.md.

    python -m src.experiments.t12_main --group cheap  --dataset wu_iqbal [--smoke]
    python -m src.experiments.t12_main --group neural --dataset wu_iqbal          (Kaggle CPU)
    python -m src.experiments.t12_main --group llm    --dataset wu_iqbal          (needs LLM caches)
    python -m src.experiments.t12_main --group hybrid --dataset wu_iqbal          (needs ic + zs caches)
-> results/t12/<group>/<dataset>_{results,per_user}.parquet; analysed by src/experiments/t12_analysis.py

All rules in protocol.RULES (plus the E1 hindsight oracle) for every scorer, the persona rule of S3 as
an extra rule, 5 seeds x 5 folds, the pre-registered alpha grid, per-user counts for the user bootstrap.
"""
import argparse
import time
import warnings
from functools import partial
from pathlib import Path

import pandas as pd

from src.data.personas import personas
from src.eval import protocol
from src.experiments.pilot import ALPHAS, SCORERS
from src.experiments.s3_personas import make_rules as persona_rules

warnings.filterwarnings("ignore")
OUT = Path("results/t12")
CACHE = Path("data/processed/llm_cache")


def scorers(group: str, dataset: str) -> dict:
    if group == "cheap":
        return {sc.__name__: sc for sc in SCORERS}
    if group == "neural":
        from src.experiments.neural_protocol import models
        return models(dataset)
    if group == "llm":
        from src.experiments.s8_llm import CONF_GRID, scorer_name
        from src.models.llm_scorer import LLMScorer
        return {scorer_name(v, c, k): partial(LLMScorer, v, c, k or 10) for v in ("ic", "zs")
                if (CACHE / f"{dataset}_{v}.parquet").exists() for c, k in CONF_GRID}
    if group == "hybrid":
        from src.experiments.t9_hybrid import CANDIDATES
        ok = all((CACHE / f"{dataset}_{v}.parquet").exists() for v in ("ic", "zs"))
        return {k: v for k, v in CANDIDATES.items() if k.startswith("H")} if ok else {}
    raise ValueError(group)


def main(group, dataset, smoke):
    out = OUT / group
    out.mkdir(parents=True, exist_ok=True)
    seeds, folds = ([0], [0]) if smoke else (range(5), range(5))
    _, users, _ = protocol.load(dataset)
    extra = persona_rules(personas(dataset, users))
    res, pus = [], []
    for sn, make in scorers(group, dataset).items():
        t = time.time()
        try:
            r, pu = protocol.run(dataset, make, sn, alphas=ALPHAS[dataset], seeds=seeds, folds=folds,
                                 verbose=False, per_user=True, extra_rules=extra)
        except Exception as e:  # pre-registered: a scorer that fails to train is reported as failed
            print(f"FAILED {dataset} {sn}: {type(e).__name__}: {e}", flush=True)
            res.append(pd.DataFrame([dict(dataset=dataset, scorer=sn, rule="_failed", error=str(e)[:500])]))
            continue
        keep = r.rule.isin(protocol.RULES + ["_quality", "_oracle_test", "crc_user_persona"])
        res.append(r[keep])
        pus.append(pu[pu.rule.isin(protocol.RULES + ["_oracle_test", "crc_user_persona"])])
        c = r[(r.rule == "crc_user") & (r.alpha == 0.05)]
        print(f"{dataset} {sn:26s} {time.time() - t:6.0f}s AUROC={r[r.rule == '_quality'].auroc.mean():.3f} "
              f"crc_user@5%: fpr_user={c.fpr_user.mean():.3f} ask={c.ask_rate.mean():.3f}", flush=True)
    tag = "_smoke" if smoke else ""
    if res:
        pd.concat(res, ignore_index=True).to_parquet(out / f"{dataset}{tag}_results.parquet", index=False)
    if pus:
        pu = pd.concat(pus, ignore_index=True)
        for c in ("dataset", "scorer", "rule", "user"):
            pu[c] = pu[c].astype(str).astype("category")
        pu.to_parquet(out / f"{dataset}{tag}_per_user.parquet", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=["cheap", "neural", "llm", "hybrid"])
    ap.add_argument("--dataset", required=True, choices=list(ALPHAS))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.group, a.dataset, a.smoke)
