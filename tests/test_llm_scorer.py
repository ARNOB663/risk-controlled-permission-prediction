"""T8/S8: cached-LLM scorer plumbing on a fake cache (no GPU, no model)."""
import numpy as np
import pandas as pd
import pytest

from src.eval import protocol
from src.models.llm_scorer import CONFS, LLMScorer, confidence


def fake_cache(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.random(n)
    d = rng.dirichlet(np.ones(10) * 0.5, n)
    c = pd.DataFrame({"p_yes": p, **{f"d{k}": d[:, k] for k in range(10)}})
    return c, p, d


def test_confidence_levels_and_means():
    c, p, d = fake_cache()
    assert len(np.unique(confidence(c, "verbal_greedy"))) <= 10
    assert len(np.unique(confidence(c, "sample_yn", k=5))) <= 6
    assert np.allclose(confidence(c, "logprob"), p)
    ev = d @ np.arange(10) / 9
    sv = confidence(c, "sample_verbal", k=200)
    assert abs(sv.mean() - ev.mean()) < 0.01 and np.corrcoef(sv, ev)[0, 1] > 0.95
    sy = confidence(c, "sample_yn", k=50)
    assert abs(sy.mean() - p.mean()) < 0.01
    # deterministic given the seed
    assert np.array_equal(confidence(c, "sample_yn", seed=3), confidence(c, "sample_yn", seed=3))


@pytest.mark.parametrize("variant", ["ic", "zs"])
def test_scorer_through_protocol(tmp_path, variant):
    dec, users, _ = protocol.load("wu_iqbal")
    tgt = dec[~protocol.history_mask(dec)]
    rng = np.random.default_rng(1)
    if variant == "zs":
        base = tgt.drop_duplicates("text")[["text"]].copy()
        y = tgt.groupby("text").y.mean().reindex(base.text).fillna(0.5).to_numpy()
    else:
        base = tgt[["user", "item"]].copy()
        y = tgt.y.fillna(0.5).to_numpy()
    p = 1 / (1 + np.exp(-(3 * (y - 0.5) + rng.normal(0, 1, len(base)))))
    d = np.eye(10)[np.clip((p * 9).round().astype(int), 0, 9)] * 0.9 + 0.01
    base = base.assign(p_yes=p, **{f"d{k}": d[:, k] for k in range(10)})
    base.to_parquet(tmp_path / f"wu_iqbal_{variant}.parquet", index=False)
    for conf in CONFS:
        r = protocol.run("wu_iqbal", lambda: LLMScorer(variant, conf, cache_dir=str(tmp_path)), "llm",
                         alphas=(0.10,), seeds=[0], folds=[0], verbose=False)
        q = r[r.rule == "_quality"].auroc.iloc[0]
        print(variant, conf, round(q, 3))
        assert q > (0.7 if variant == "ic" else 0.6), (conf, q)


def test_missing_rows_raise(tmp_path):
    pd.DataFrame({"user": ["x"], "item": ["y"], "p_yes": [0.5], **{f"d{k}": [0.1] for k in range(10)}}) \
        .to_parquet(tmp_path / "wu_iqbal_ic.parquet", index=False)
    dec, users, _ = protocol.load("wu_iqbal")
    s = LLMScorer("ic", cache_dir=str(tmp_path)).fit(dec.head(3), users)
    with pytest.raises(KeyError):
        s.predict(dec.head(3))
