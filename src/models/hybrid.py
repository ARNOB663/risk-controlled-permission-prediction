"""T9: hybrid LLM + feature scorers, all on CPU over the cached LLM outputs (src/models/llm.py).

H7  LGBMPlusLLM / LogRegPlusLLM   feature model with the LLM outputs added as features:
        llm_ic   logit P(Yes) with the user's profile + revealed history in the prompt
        llm_icv  expected verbalized likelihood (0-9 scale / 9)
        llm_zs   logit P(Yes) for the request alone (population prior)
    The LLM never sees labels of target rows (zero-shot, prompts use only revealed history), so the
    features carry no leakage; the feature model learns how much to trust them (covers H5: LLM prior +
    learned correction).
H1  LateFusion                     sigmoid(mean of the feature model's and the LLM's logits); no training
                                   of the combination (a fixed late fusion).
Only valid under the main protocol's history rule (the cache was built with the default 25% history).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.features import LGBMScorer, LogRegScorer
from src.models.llm_scorer import confidence

CACHE = Path("data/processed/llm_cache")


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class _LLMFeatures:
    cache_dir = CACHE

    def _load_llm(self, name):
        ic = pd.read_parquet(Path(self.cache_dir) / f"{name}_ic.parquet")
        zs = pd.read_parquet(Path(self.cache_dir) / f"{name}_zs.parquet")
        ic = ic.assign(llm_ic=_logit(ic.p_yes), llm_icv=confidence(ic, "verbal_exp")).set_index(["user", "item"])
        self._ic = ic[["llm_ic", "llm_icv"]]
        self._zs = pd.Series(_logit(zs.p_yes), index=zs.text, name="llm_zs")

    def fit(self, df, users):
        self._load_llm(df.dataset.iloc[0])
        return super().fit(df, users)

    def _matrix(self, df, item_rate, ufeat):
        X = super()._matrix(df, item_rate, ufeat)
        f = self._ic.reindex(pd.MultiIndex.from_frame(df[["user", "item"]]))
        X["llm_ic"] = f.llm_ic.to_numpy()
        X["llm_icv"] = f.llm_icv.to_numpy()
        X["llm_zs"] = self._zs.reindex(df.text).to_numpy()
        return X


class LGBMPlusLLM(_LLMFeatures, LGBMScorer):
    pass


class LogRegPlusLLM(_LLMFeatures, LogRegScorer):
    pass


class LateFusion:
    """sigmoid((logit feature-model score + logit LLM-ic P(Yes)) / 2)."""

    def __init__(self, base=LogRegScorer, cache_dir=CACHE):
        self.base, self.cache_dir = base(), Path(cache_dir)

    def fit(self, df, users):
        self.base.fit(df, users)
        ic = pd.read_parquet(self.cache_dir / f"{df.dataset.iloc[0]}_ic.parquet")
        self._ic = pd.Series(_logit(ic.p_yes), index=pd.MultiIndex.from_frame(ic[["user", "item"]]))
        return self

    def predict(self, df):
        a = _logit(self.base.predict(df))
        b = self._ic.reindex(pd.MultiIndex.from_frame(df[["user", "item"]])).to_numpy()
        if np.isnan(b).any():
            raise KeyError(f"{int(np.isnan(b).sum())} rows missing from the LLM cache")
        return 1 / (1 + np.exp(-(a + b) / 2))
