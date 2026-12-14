"""T9 hybrids on a fake LLM cache: plumbing + they use the LLM signal."""
import numpy as np
import pandas as pd

from src.eval import protocol
from src.models import hybrid


def _fake_caches(tmp_path, strength):
    dec, _, _ = protocol.load("wu_iqbal")
    tgt = dec[~protocol.history_mask(dec)]
    rng = np.random.default_rng(0)
    y = tgt.y.fillna(0.5).to_numpy()
    p = 1 / (1 + np.exp(-(strength * (y - 0.5) + rng.normal(0, 1, len(tgt)))))
    d = np.full((len(tgt), 10), 0.1)
    ic = tgt[["user", "item"]].assign(p_yes=p, **{f"d{k}": d[:, k] for k in range(10)})
    ic.to_parquet(tmp_path / "wu_iqbal_ic.parquet", index=False)
    zs = tgt.drop_duplicates("text")[["text"]].assign(p_yes=0.5, **{f"d{k}": 0.1 for k in range(10)})
    zs.to_parquet(tmp_path / "wu_iqbal_zs.parquet", index=False)


def _auroc(make):
    r = protocol.run("wu_iqbal", make, "h", alphas=(0.10,), seeds=[0], folds=[0], verbose=False)
    return r[r.rule == "_quality"].auroc.iloc[0]


def test_hybrids_use_llm_signal(tmp_path, monkeypatch):
    _fake_caches(tmp_path, strength=8.0)  # a very informative fake LLM
    monkeypatch.setattr(hybrid._LLMFeatures, "cache_dir", tmp_path)
    from src.models.features import LGBMScorer
    base = _auroc(LGBMScorer)
    plus = _auroc(hybrid.LGBMPlusLLM)
    lr = _auroc(hybrid.LogRegPlusLLM)
    fus = _auroc(lambda: hybrid.LateFusion(cache_dir=tmp_path))
    assert plus > base + 0.03 and lr > base + 0.03 and fus > base, (base, plus, lr, fus)
