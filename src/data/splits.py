"""Frozen splits (T3).  python -m src.data.splits  -> data/splits/*.parquet

1) Per-user splits (all datasets), file <dataset>_user_splits.parquet, columns:
   seed, fold, user, role (train | cal | test), nontest_rank
   - 5 seeds x 5 folds; within a seed every user is `test` in exactly one fold.
   - Non-test users get nontest_rank in [0,1); role = cal if rank < CAL_FRAC (0.30) else train.
     Experiments may re-derive a 50% calibration share from nontest_rank without new splits.
   - Folds and calibration subsets are UNIFORMLY random over users (no stratification on labels:
     see make_user_splits for why stratification broke the conformal guarantee).
2) Question split for D1 only (reproduces the Iqbal / NCF-CG protocol), file
   wu_iqbal_question_splits.parquet: seed, qid, fold.

User universe: D1 = the 181 benchmark users; other datasets = all users.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = ["wu_iqbal", "cider", "llm_health", "llm_chatbot"]
SEEDS = range(5)
K = 5
CAL_FRAC = 0.30
OUT = Path("data/splits")


def user_table(dec: pd.DataFrame, name: str) -> pd.DataFrame:
    """Per-user stratification keys: group (if users have one), allow rate, #binary decisions."""
    b = dec[dec.label3 != "ask"]
    users = sorted(dec.user.unique())
    t = pd.DataFrame(index=pd.Index(users, name="user"))
    t["rate"] = b.groupby("user").y.mean().reindex(users).fillna(0.5)
    t["n"] = b.groupby("user").size().reindex(users).fillna(0)
    if name == "llm_health":
        t["grp"] = dec.groupby("user").info_type.first().reindex(users)
    elif name == "cider":
        t["grp"] = (dec.groupby("user").role.first() + "_" + dec.groupby("user").condition.first()).reindex(users)
    else:
        t["grp"] = ""
    return t


def make_user_splits(dec: pd.DataFrame, name: str) -> pd.DataFrame:
    """UNIFORM random user splits: per seed, a random permutation of users is cut into K folds
    (sizes differ by at most 1); non-test users get a uniformly random calibration subset.

    Why not stratified / re-randomised folds: an earlier version balanced folds on users' allow
    rates (blocked re-randomisation). That made test users systematically more 'typical' than
    calibration users and broke the exchangeability conformal guarantees need: on D4 the
    false-deny rate was 28.8% on calibration users but 32.6% on test users (beta = 30%), while
    uniform random splits gave 28.8% vs 28.8%. The guarantee requires cal and test users to be
    exchangeable, so splits must not look at labels. (Finding of 2026-11-25.)"""
    t = user_table(dec, name)
    users = np.array(t.index)
    out = []
    for seed in SEEDS:
        rng = np.random.default_rng(1000 + seed)
        perm = rng.permutation(users)
        fold_of = {u: int(i % K) for i, u in enumerate(perm)}
        noise = rng.random(len(users))
        for fold in range(K):
            nt = [(u, r) for u, r in zip(users, noise) if fold_of[u] != fold]
            # percentile rank among this split's non-test users -> exact calibration share
            order = np.argsort([r for _, r in nt], kind="stable")
            pct = np.empty(len(nt))
            pct[order] = (np.arange(len(nt)) + 0.5) / len(nt)
            pct_of = {u: p for (u, _), p in zip(nt, pct)}
            for u in users:
                if fold_of[u] == fold:
                    out.append((seed, fold, u, "test", np.nan))
                else:
                    p = pct_of[u]
                    out.append((seed, fold, u, "cal" if p < CAL_FRAC else "train", p))
    return pd.DataFrame(out, columns=["seed", "fold", "user", "role", "nontest_rank"])


def make_question_splits(dec: pd.DataFrame) -> pd.DataFrame:
    """PER-USER question folds (the Iqbal / NCF-CG protocol): each user's answered questions are
    split into K folds; a user's test questions are answered by other users in training.
    (Checked 2026-11-26: in the benchmark's own files 180 of 181 users have different test
    questions, and every test question is a training question for other users.)"""
    out = []
    for seed in SEEDS:
        rng = np.random.default_rng(2000 + seed)
        for u, g in dec.groupby("user", sort=True):
            qids = rng.permutation(np.array(sorted(g.qid.unique())))
            off = rng.integers(K)
            for j, q in enumerate(qids):
                out.append((seed, u, int(q), int((j + off) % K)))
    return pd.DataFrame(out, columns=["seed", "user", "qid", "fold"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in DATASETS:
        dec = pd.read_parquet(f"data/processed/{name}_decisions.parquet")
        if name == "wu_iqbal":
            dec = dec[dec.in_181]
        s = make_user_splits(dec, name)
        s.to_parquet(OUT / f"{name}_user_splits.parquet", index=False)
        r = s[(s.seed == 0) & (s.fold == 0)].role.value_counts().to_dict()
        print(f"{name:12s} users={s.user.nunique()} seed0/fold0 roles={r}")
        if name == "wu_iqbal":
            q = make_question_splits(dec[dec.in_benchmark])
            q.to_parquet(OUT / "wu_iqbal_question_splits.parquet", index=False)
            print(f"{'':12s} question splits: {q.qid.nunique()} questions x {q.seed.nunique()} seeds")


if __name__ == "__main__":
    main()
