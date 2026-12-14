import numpy as np
import pandas as pd

from src.experiments.c8_human import draw_sample, human_case_labels, kappa


def test_kappa_perfect_and_chance():
    assert kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert abs(kappa([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-12


def test_human_case_labels_any_yes_and_unsure():
    lab = pd.DataFrame({"case": ["a", "a", "b", "b", "c"], "item_idx": [0, 1, 0, 1, 0],
                        "label": ["no", "yes", "no", "unsure", "no"]})
    h = human_case_labels(lab)
    assert h["a"] == 1 and np.isnan(h["b"]) and h["c"] == 0


def test_sample_takes_all_disagreements_and_is_label_blind_in_order():
    rng = np.random.default_rng(1)
    jl = pd.DataFrame({"leak_olmo": rng.integers(0, 2, 300), "leak_qwen": rng.integers(0, 2, 300)},
                      index=[f"main{i}" for i in range(300)])
    dis = jl.index[jl.leak_olmo != jl.leak_qwen]
    k = min(30, len(dis))
    jl.loc[dis[k:], "leak_qwen"] = jl.loc[dis[k:], "leak_olmo"]  # keep exactly k disagreements
    samp, strata = draw_sample(jl, n=100, seed=0)
    assert set(dis[:k]) <= set(samp.case)
    assert strata.loc["disagree", "weight"] == 1.0
    assert len(samp) == k + 2 * ((100 - k) // 2) and samp.case.is_unique
