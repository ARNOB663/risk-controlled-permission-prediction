"""Splits must be leak-free, complete, deterministic and balanced."""
import numpy as np
import pandas as pd
import pytest

from src.data import splits as S

DS = S.DATASETS


@pytest.fixture(scope="module")
def saved():
    return {n: pd.read_parquet(f"data/splits/{n}_user_splits.parquet") for n in DS}


@pytest.mark.parametrize("name", DS)
def test_roles_disjoint_and_complete(saved, name):
    s = saved[name]
    assert not s.duplicated(["seed", "fold", "user"]).any()  # one role per user per (seed, fold)
    n_users = s.user.nunique()
    for (seed, fold), g in s.groupby(["seed", "fold"]):
        assert len(g) == n_users  # every user has a role in every split
        assert set(g.role) == {"train", "cal", "test"}
    # within a seed every user is test exactly once
    t = s[s.role == "test"].groupby(["seed", "user"]).size()
    assert (t == 1).all() and len(t) == 5 * n_users


@pytest.mark.parametrize("name", DS)
def test_fold_sizes_and_cal_fraction(saved, name):
    s = saved[name]
    sizes = s[s.role == "test"].groupby(["seed", "fold"]).size()
    assert sizes.max() - sizes.min() <= 2
    nt = s[s.role != "test"]
    per_split = nt.groupby(["seed", "fold"]).role.apply(lambda r: (r == "cal").mean())
    assert (per_split - S.CAL_FRAC).abs().max() < 0.01  # exact share in every split
    assert ((nt.nontest_rank < S.CAL_FRAC) == (nt.role == "cal")).all()
    # a 50% share derived from nontest_rank is also exact
    half = nt.groupby(["seed", "fold"]).nontest_rank.apply(lambda r: (r < 0.5).mean())
    assert (half - 0.5).abs().max() < 0.01


@pytest.mark.parametrize("name", DS)
def test_deterministic(saved, name):
    dec = pd.read_parquet(f"data/processed/{name}_decisions.parquet")
    if name == "wu_iqbal":
        dec = dec[dec.in_181]
    again = S.make_user_splits(dec, name)
    pd.testing.assert_frame_equal(again.reset_index(drop=True), saved[name].reset_index(drop=True))


def test_d1_universe_is_benchmark_users(saved):
    assert saved["wu_iqbal"].user.nunique() == 181


def test_splits_do_not_depend_on_labels(saved):
    # conformal exchangeability: shuffling every label must leave the splits unchanged
    for name in DS:
        dec = pd.read_parquet(f"data/processed/{name}_decisions.parquet")
        if name == "wu_iqbal":
            dec = dec[dec.in_181]
        rng = np.random.default_rng(0)
        shuffled = dec.assign(y=rng.permutation(dec.y.to_numpy()),
                              label3=rng.permutation(dec.label3.to_numpy()))
        pd.testing.assert_frame_equal(S.make_user_splits(shuffled, name).reset_index(drop=True),
                                      saved[name].reset_index(drop=True))


def test_question_splits():
    q = pd.read_parquet("data/splits/wu_iqbal_question_splits.parquet")
    assert q.user.nunique() == 181 and not q.duplicated(["seed", "user", "qid"]).any()
    # per user, fold sizes differ by at most 1 question
    sizes = q.groupby(["seed", "user", "fold"]).size().unstack(fill_value=0)
    assert (sizes.max(1) - sizes.min(1)).max() <= 1
    # a user's test question is answered by other users in training (CF can use it)
    s0 = q[q.seed == 0]
    test_q = set(s0[s0.fold == 0].qid)
    train_q = set(s0[s0.fold != 0].qid)
    assert test_q <= train_q
