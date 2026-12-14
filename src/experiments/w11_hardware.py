"""W11 (docs/35): does a threshold calibrated on one GPU's numerics stay valid on another?

    python -m src.experiments.w11_hardware -> results/w11_hardware/{results.parquet, summary.csv}

Same model (OLMo-2-7B-Instruct), same prompts, two numerics: local NF4 (the T16 caches) and Kaggle T4 fp16
(data/processed/llm_cache_olmo_kaggle_fp16, D1 ic + zs, D3 zs). LLM-alone log-prob scorer, 25 user splits.
    same_nf4     calibrate and deploy on NF4
    same_fp16    calibrate and deploy on T4 fp16
    cross        calibrate on NF4, deploy on T4 fp16 (thresholds moved across hardware)
    cross_rev    calibrate on T4 fp16, deploy on NF4
Theorem 1 covers same_*; cross* is outside it (the deployed scorer differs from the calibrated one).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.calib import crc
from src.eval import protocol
from src.eval.metrics import evaluate
from src.experiments.pilot import ALPHAS

NF4 = Path("data/processed/llm_cache_olmo")
FP16 = Path("data/processed/llm_cache_olmo_kaggle_fp16")
OUT = Path("results/w11_hardware")
RUNS = (("wu_iqbal", "ic"), ("wu_iqbal", "zs"), ("llm_health", "zs"))


def scores(dec, d: Path, name, v):
    c = pd.read_parquet(d / f"{name}_{v}.parquet")
    key = ["text"] if v == "zs" else ["user", "item"]
    t = c.set_index(key).p_yes
    idx = pd.MultiIndex.from_frame(dec[key]) if len(key) > 1 else pd.Index(dec[key[0]])
    return t.reindex(idx).to_numpy(float)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, diff = [], []
    for name, v in RUNS:
        dec, users, sp = protocol.load(name)
        hist = protocol.history_mask(dec)
        a, b = scores(dec, NF4, name, v), scores(dec, FP16, name, v)
        ok = np.isfinite(a) & np.isfinite(b)
        tg = ~hist
        print(f"{name}/{v}: {int((tg & ~ok).sum())} target rows missing in a cache (dropped)")
        d = np.abs(a - b)[tg & ok]
        diff.append(dict(dataset=name, variant=v, mean_abs=float(d.mean()), p99=float(np.quantile(d, 0.99)), max=float(d.max())))
        for seed in range(5):
            for fold in range(5):
                role = dec.user.map(sp[(sp.seed == seed) & (sp.fold == fold)].set_index("user").role).to_numpy()
                m = tg & ok & (role != "train")
                tdf, rt, A, Bs = dec[m].reset_index(drop=True), role[m], a[m], b[m]
                cal, test = tdf[rt == "cal"], tdf[rt == "test"]
                cb = cal.label3.isin(["allow", "deny"]).to_numpy()
                cu, cy = cal.user.to_numpy()[cb], cal.y.to_numpy()[cb]
                S = {"nf4": (A[rt == "cal"][cb], A[rt == "test"]), "fp16": (Bs[rt == "cal"][cb], Bs[rt == "test"])}
                for alpha in ALPHAS[name]:
                    th = {k: crc.Thresholds(crc.fdr_threshold(cu, s[0], cy, 2 * alpha), crc.fpr_threshold(cu, s[0], cy, alpha))
                          for k, s in S.items()}
                    for cond, (tk, dk) in {"same_nf4": ("nf4", "nf4"), "same_fp16": ("fp16", "fp16"),
                                           "cross": ("nf4", "fp16"), "cross_rev": ("fp16", "nf4")}.items():
                        r = dict(dataset=name, variant=v, seed=seed, fold=fold, alpha=alpha, cond=cond)
                        r.update(evaluate(test, crc.decide(S[dk][1], th[tk])))
                        rows.append(r)
    r = pd.DataFrame(rows)
    r.to_parquet(OUT / "results.parquet", index=False)
    g = r.groupby(["dataset", "variant", "alpha", "cond"])
    s = g[["fpr_user", "fdr_user", "ask_rate"]].mean()
    se = g[["fpr_user", "fdr_user"]].std(ddof=1) / 5.0
    a = s.index.get_level_values("alpha").to_numpy()
    s["fa_over"] = s.fpr_user > a + 2 * se.fpr_user
    s["fd_over"] = s.fdr_user > 2 * a + 2 * se.fdr_user
    s.round(4).to_csv(OUT / "summary.csv")
    pd.DataFrame(diff).round(4).to_csv(OUT / "score_diff.csv", index=False)
    print(pd.DataFrame(diff).round(4).to_string())
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
