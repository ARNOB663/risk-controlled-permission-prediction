"""The decision table must reproduce the published benchmark exactly."""
import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.build_decisions import build, _split_key

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "wu_iqbal"


@pytest.fixture(scope="module")
def tables():
    return build(RAW)


def test_benchmark_counts_match_paper(tables):
    dec, _ = tables
    b = dec[dec.in_benchmark]
    assert len(b) == 7563            # Wu/Iqbal et al.; NCF-CG Sect. 4.1
    assert b.user.nunique() == 181
    assert int((b.y == 1).sum()) == 5244
    assert int((b.y == 0).sum()) == 2319
    assert b.label4.isin(["always", "never"]).all()


def test_every_benchmark_decision_matches_with_same_label(tables):
    dec, _ = tables
    proc = json.load(open(RAW / "processed_dataset.json", encoding="utf-8"))
    ymap = {"Yes, always share": 1.0, "No, never share": 0.0}
    idx = dec.set_index(["user", "qid", "tool", "dtype"])["y"]
    n = 0
    for uid, rec in proc.items():
        for role in ("training", "testing"):
            for item in rec[role]:
                for key, ans in item["answer"].items():
                    k = (uid, item["id"]) + _split_key(key)
                    assert k in idx.index, k
                    assert idx.loc[k] == ymap[ans], k
                    n += 1
    assert n == 7563


def test_no_duplicate_decisions(tables):
    dec, _ = tables
    assert not dec.duplicated(["user", "qid", "tool", "dtype"]).any()


def test_users_table(tables):
    dec, users = tables
    assert len(users) == 203 and users.user.is_unique
    assert set(dec.user) <= set(users.user)
    assert users.in_181.sum() == 181
