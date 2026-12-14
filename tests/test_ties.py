import numpy as np
import pandas as pd

from src.experiments.s8b_ties import TieBreak


class _Fixed:
    def __init__(self, s):
        self.s = np.asarray(s, float)

    def fit(self, df, users):
        return self

    def predict(self, df):
        return self.s


def test_tiebreak_refines_but_never_reorders():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 46, 2000) / 45.0  # finest coarse grid used (sample_verbal@5)
    df = pd.DataFrame({"item": rng.integers(0, 30, 2000), "y": rng.integers(0, 2, 2000).astype(float),
                       "label3": "allow"})
    for how in ("random", "itemmean"):
        t = TieBreak(_Fixed(s), how).fit(df, None)
        out = t.predict(df)
        assert out.min() >= 0 and out.max() <= 1
        hi, lo = s[:, None] > s[None, :], out[:, None] > out[None, :]
        assert not (hi & ~lo).any()  # strict order of distinct levels is kept
        assert len(np.unique(out)) > len(np.unique(s))
