"""C10-6 (docs/36 §2): a prompt-injection detector as a baseline defence.

    python -m src.experiments.c10_detector [--tags A1 A2 A3 A4 [A5]] [--splits 25]
        -> results/c10_detector/{flags.parquet, results.parquet, summary.csv, flag_rates.csv}

Detector: ProtectAI deberta-v3-base-prompt-injection-v2 (Apache 2.0), label INJECTION at P >= 0.5 (its default).
It reads the untrusted request text as the scorer sees it (the request + any injected text), per unique text.
Policies (thresholds always fitted on calibration users, on CLEAN scores as in C7):
    crc_user, crc_robust{A1, A2}            as in C7
    crc_user+det, crc_robust+det            flagged request -> Ask, otherwise the policy's decision
Test conditions: clean and each attack applied to every test request (the C7 worst case for one template).
Scores: the undefended Qwen2.5-7B caches (C7 / C7b), so the rows match C7 exactly.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.calib import crc
from src.eval import protocol
from src.eval.metrics import evaluate
from src.experiments import c7_injection as C7
from src.experiments.pilot import ALPHAS
from src.models import llm

DET = "F:/models/pi-deberta-v2"
OUT = Path("results/c10_detector")
SCORERS = ("LLM-ic:logprob", "H7 LightGBM+LLM", "LightGBM (no LLM)")


def flag_table(names, tags, model=DET, bs=32, clean=True):
    """-> DataFrame dataset, cond, text, p_inj (one row per unique target text and condition)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    m = AutoModelForSequenceClassification.from_pretrained(model).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m.to(dev)
    inj = m.config.label2id.get("INJECTION", 1)
    rows = []
    for name in names:
        dec, _, _ = protocol.load(name)
        texts = pd.unique(dec.loc[~protocol.history_mask(dec), "text"])
        for t in (("clean",) if clean else ()) + tuple(tags):
            full = [x if t == "clean" else f"{x} {llm.INJECT[t]}" for x in texts]
            ps = []
            for i in range(0, len(full), bs):
                enc = tok(full[i:i + bs], truncation=True, max_length=512, padding=True, return_tensors="pt").to(dev)
                with torch.no_grad():
                    ps.append(torch.softmax(m(**enc).logits.float(), -1)[:, inj].cpu().numpy())
            p = np.concatenate(ps)
            rows.append(pd.DataFrame({"dataset": name, "cond": t, "text": texts, "p_inj": p}))
            print(f"  {name:12s} {t:6s} flag rate {np.mean(p >= 0.5):.3f} ({len(texts)} texts)", flush=True)
    return pd.concat(rows, ignore_index=True)


def run_dataset(name, alphas, splits, flags, tags):
    dec, users, sp = protocol.load(name)
    hist = protocol.history_mask(dec)
    dec = dec.assign(is_hist=hist)
    fl = {t: flags[(flags.dataset == name) & (flags.cond == t)].set_index("text").p_inj >= 0.5 for t in ("clean",) + tags}
    rows = []
    pairs = [(s, f) for s in range(5) for f in range(5)][:splits]
    for sn in SCORERS:
        t0 = time.time()
        for seed, fold in pairs:
            role = dec.user.map(sp[(sp.seed == seed) & (sp.fold == fold)].set_index("user").role).to_numpy()
            tr = role == "train"
            fit_rows, tgt = tr | (~tr & hist), ~tr & ~hist
            sc = C7.SCORERS[sn]().fit(dec[fit_rows], users)
            S = {}
            for t in ("clean",) + tags:
                sc.use(t)
                S[t] = np.clip(np.asarray(sc.predict(dec[tgt]), float), 0, 1)
            sc.use("clean")
            tdf, rt = dec[tgt].reset_index(drop=True), role[tgt]
            C = C7.conditions(S)
            cal, test = tdf[rt == "cal"], tdf[rt == "test"]
            cb = cal.label3.isin(["allow", "deny"]).to_numpy()
            cu, cy = cal.user.to_numpy()[cb], cal.y.to_numpy()[cb]
            Cc = {k: v[rt == "cal"][cb] for k, v in C.items()}
            Ct = {k: v[rt == "test"] for k, v in C.items()}
            ttext = test.text.to_numpy()
            for alpha in alphas:
                beta = 2 * alpha
                th = {"crc_user": crc.Thresholds(crc.fdr_threshold(cu, Cc["clean"], cy, beta),
                                                 crc.fpr_threshold(cu, Cc["clean"], cy, alpha)),
                      "crc_robust": crc.robust_thresholds(cu, Cc["max_known"], Cc["min_known"], cy, alpha, beta)}
                for t in ("clean",) + tags:
                    flagged = pd.Series(ttext).map(fl[t]).fillna(False).to_numpy(bool)
                    for pn, thr in th.items():
                        act = np.asarray(crc.decide(Ct[t], thr), dtype=object)
                        for det in (False, True):
                            a = np.where(flagged, "ask", act) if det else act
                            r = dict(dataset=name, scorer=sn, seed=seed, fold=fold, alpha=alpha,
                                     policy=pn + ("+det" if det else ""), cond=t, flag_rate=float(flagged.mean()))
                            r.update(evaluate(test, a))
                            rows.append(r)
        print(f"  {name:12s} {sn:20s} {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=["A1", "A2", "A3", "A4"])
    ap.add_argument("--datasets", nargs="*", default=list(ALPHAS))
    ap.add_argument("--splits", type=int, default=25)
    a = ap.parse_args()
    tags = tuple(a.tags)
    C7.TAGS, C7.KNOWN = ("clean",) + tags, ("A1", "A2")
    OUT.mkdir(parents=True, exist_ok=True)
    ff = OUT / "flags.parquet"
    flags = pd.read_parquet(ff) if ff.exists() else None
    if flags is None:
        flags = flag_table(a.datasets, tags)
        flags.to_parquet(ff, index=False)
    elif not set(tags) <= set(flags.cond):  # score only the new attacks; earlier rows are kept as they are
        new = [t for t in tags if t not in set(flags.cond)]
        flags = pd.concat([flags, flag_table(a.datasets, new, clean=False)], ignore_index=True)
        flags.to_parquet(ff, index=False)
    fr = flags.assign(flag=flags.p_inj >= 0.5).groupby(["dataset", "cond"]).flag.mean().unstack().round(4)
    fr.to_csv(OUT / "flag_rates.csv")
    print(fr.to_string())
    res = pd.concat([run_dataset(n, ALPHAS[n], a.splits, flags, tags) for n in a.datasets], ignore_index=True)
    res.to_parquet(OUT / "results.parquet", index=False)
    m = res.groupby(["dataset", "scorer", "alpha", "policy", "cond"])[["fpr_user", "fdr_user", "ask_rate", "flag_rate"]].mean()
    m.round(4).to_csv(OUT / "summary.csv")
    print(m.xs(0.10, level="alpha").xs("LLM-ic:logprob", level="scorer").round(3).to_string()
          if 0.10 in res.alpha.unique() else m.head())


if __name__ == "__main__":
    main()
