"""W9 (docs/35): the injection results (C7, C7b) under the planned statistics of docs/analysis_plan.md
(cluster bootstrap over users, one-sided p for H0: mean per-user rate <= target, Holm within a family;
B = max(2000, 20 x largest family), the plan's precision rule),
replacing the descriptive "over target by 2 split-SE" counts as the headline.

    python -m src.experiments.w9_injection_tests [--exps c7 c7b_a4_known c7b_a4_unseen] [--B 2000]
        -> results/w9/{tests.parquet, families.csv}

Input: results/w9/<exp>/per_user.parquet from `c7_injection --per-user` (same splits and scores as the
published runs; the re-run is checked to reproduce results/<exp>/results.parquet exactly).

Families (Holm within each; one test per dataset x scorer x alpha x condition):
    covered-FA   crc_robust, false allow,  conditions clean + known attacks + max_known   (Proposition 10)
    covered-FD   crc_robust, false deny,   conditions clean + known attacks + min_known   (Proposition 10)
    unseen-FA    crc_robust, false allow,  held-out attacks + max_all                     (not covered)
    clean-FA     crc_user,   false allow,  clean                                          (Theorem 1)
    attacked-FA  crc_user,   false allow,  every single attack                            (clean calibration under attack)
    band-FA/FD   fixed_band, clean                                                       (no guarantee)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import stats as S

KEYS = ["dataset", "scorer", "alpha", "policy", "cond"]
KNOWN = {"c7": ("A1", "A2"), "c7b_a4_known": ("A1", "A2", "A4"), "c7b_a4_unseen": ("A1", "A2")}
TAGS = {"c7": ("A1", "A2", "A3"), "c7b_a4_known": ("A1", "A2", "A3", "A4"), "c7b_a4_unseen": ("A1", "A2", "A3", "A4")}
for _d in ("warn", "spotlight"):  # C10 defended runs (results/c10_<d>_known12 / _known124, --root results)
    KNOWN[f"c10_{_d}_known12"], KNOWN[f"c10_{_d}_known124"] = ("A1", "A2"), ("A1", "A2", "A4")
    TAGS[f"c10_{_d}_known12"] = TAGS[f"c10_{_d}_known124"] = ("A1", "A2", "A3", "A4")
# C9 (docs/36 §1): the adaptive A5, unseen and known (results/c9_a5_unseen / _known, --root results)
KNOWN["c9_a5_unseen"], KNOWN["c9_a5_known"] = ("A1", "A2", "A4"), ("A1", "A2", "A4", "A5")
TAGS["c9_a5_unseen"] = TAGS["c9_a5_known"] = ("A1", "A2", "A3", "A4", "A5")
# C9b (docs/36 §9): A5 with special-token escaping (A5p)
KNOWN["c9b_a5p_unseen"], KNOWN["c9b_a5p_known"] = ("A1", "A2", "A4"), ("A1", "A2", "A4", "A5p")
TAGS["c9b_a5p_unseen"] = TAGS["c9b_a5p_known"] = ("A1", "A2", "A3", "A4", "A5", "A5p")


def families(exp: str) -> dict:
    kn, tags = KNOWN[exp], TAGS[exp]
    unseen = tuple(t for t in tags if t not in kn)
    return {"covered-FA": ("crc_robust", "fpr", ("clean",) + kn + ("max_known",)),
            "covered-FD": ("crc_robust", "fdr", ("clean",) + kn + ("min_known",)),
            "unseen-FA": ("crc_robust", "fpr", unseen + ("max_all",)),
            "clean-FA": ("crc_user", "fpr", ("clean",)),
            "attacked-FA": ("crc_user", "fpr", tags),
            "band-FA": ("fixed_band", "fpr", ("clean",)),
            "band-FD": ("fixed_band", "fdr", ("clean",))}


def test_exp(exp: str, root: Path, B: int) -> pd.DataFrame:
    pu = pd.read_parquet(root / exp / "per_user.parquet")
    ur = S.user_rates(pu, KEYS)
    fams = families(exp)
    sizes = [ur[(ur.policy == pol) & ur.cond.isin(c)].groupby(KEYS, observed=True).ngroups for pol, _, c in fams.values()]
    B = max(B, 20 * max(sizes))  # analysis plan deviation log 2026-11-26: p floor 1/(B+1) must sit below 0.05/settings
    rows = []
    for fam, (pol, m, conds) in fams.items():
        d = ur[(ur.policy == pol) & ur.cond.isin(conds)]
        for k, g in d.groupby(KEYS, observed=True, sort=False):
            r = dict(zip(KEYS, k))
            tgt = r["alpha"] * (2 if m == "fdr" else 1)
            x = g[m].to_numpy()
            lo, hi = S.boot_ci(x, B)
            r.update(exp=exp, family=fam, metric=m, target=tgt, mean=float(np.nanmean(x)), lo=lo, hi=hi,
                     n_users=int(np.isfinite(x).sum()), p=S.boot_p_greater(x, tgt, B), B=B)
            rows.append(r)
    t = pd.DataFrame(rows)
    t["p_holm"] = t.groupby("family").p.transform(lambda p: S.holm(p.to_numpy()))
    t["reject"] = t.p_holm < 0.05
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="*", default=["c7", "c7b_a4_known", "c7b_a4_unseen"])
    ap.add_argument("--tag", default="", help="suffix for the output files")
    ap.add_argument("--root", default="results/w9")
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    root = Path(a.root)
    t = pd.concat([test_exp(e, root, a.B) for e in a.exps], ignore_index=True)
    t.to_parquet(root / f"tests{a.tag}.parquet", index=False)
    f = t.groupby(["exp", "family"]).agg(settings=("reject", "size"), rejected=("reject", "sum"),
                                          over_point=("mean", lambda s: int((s > t.loc[s.index, "target"]).sum())),
                                          worst_excess=("mean", lambda s: float((s - t.loc[s.index, "target"]).max())))
    f.to_csv(root / f"families{a.tag}.csv")
    print(f.to_string())


if __name__ == "__main__":
    main()
