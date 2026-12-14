"""S7 statistics helpers."""
import numpy as np
import pandas as pd

from src.eval import stats as S


def test_holm_known_values():
    p = [0.01, 0.04, 0.03, 0.005]
    # sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone 0.06
    assert np.allclose(S.holm(p), [0.03, 0.06, 0.06, 0.02])


def test_bootstrap_ci_covers_and_p_value_direction():
    rng = np.random.default_rng(0)
    x = rng.beta(2, 18, 300)          # mean 0.10
    lo, hi = S.boot_ci(x)
    assert lo < 0.10 < hi
    assert S.boot_p_greater(x, 0.05) < 0.01     # clearly above 5%
    assert S.boot_p_greater(x, 0.20) > 0.99     # clearly below 20%


def test_bootstrap_p_calibrated_under_null():
    rng = np.random.default_rng(1)
    ps = [S.boot_p_greater(rng.beta(2, 18, 80), 0.10, B=500, seed=i) for i in range(300)]
    assert np.mean(np.array(ps) < 0.05) <= 0.05 + 0.03


def test_user_rates_average_over_seeds():
    pu = pd.DataFrame({"rule": "r", "seed": [0, 1, 0], "user": ["a", "a", "b"],
                       "k_deny": [2, 2, 0], "fa": [1, 0, 0], "k_allow": [1, 1, 3], "fd": [0, 1, 3],
                       "n_bin": [3, 3, 3], "ask_bin": [1, 2, 0]})
    r = S.user_rates(pu, ["rule"]).set_index("user")
    assert r.loc["a", "fpr"] == 0.25 and np.isnan(r.loc["b", "fpr"])
    assert r.loc["a", "fdr"] == 0.5 and r.loc["b", "fdr"] == 1.0
    assert abs(r.loc["a", "ask"] - 0.5) < 1e-12


def test_paired_wilcoxon_direction():
    rng = np.random.default_rng(2)
    b = rng.random(100)
    d, p, n = S.paired_wilcoxon(b + 0.1 + rng.normal(0, 0.02, 100), b)
    assert d > 0 and p < 1e-6 and n == 100
