"""T8 + S8: scorers built from the cached LLM outputs (src/models/llm.py). CPU only, no training.

Confidence types (S8), all from ONE cached forward pass per prompt:
    logprob        p_yes = P(Yes) / (P(Yes) + P(No))                   continuous
    verbal_greedy  argmax digit / 9: what greedy decoding of "0-9, how likely?" returns   10 levels
    verbal_exp     sum_k k * P(digit k) / 9                              continuous
    sample_yn      mean of k Yes/No answers sampled at T = 1  = Binomial(k, p_yes) / k     k+1 levels
    sample_verbal  mean of k sampled digits / 9                          9k+1 levels
Sampling at T = 1 draws the first answer token from exactly the cached distribution, so sampled
confidences are simulated exactly (one fixed draw per prompt, seeded, identical in every split).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CONFS = ("logprob", "verbal_greedy", "verbal_exp", "sample_yn", "sample_verbal")
DIG = [f"d{k}" for k in range(10)]


def confidence(cache: pd.DataFrame, conf: str, k: int = 10, seed: int = 0) -> np.ndarray:
    d = cache[DIG].to_numpy(float)
    if conf == "logprob":
        return cache.p_yes.to_numpy(float)
    if conf == "verbal_greedy":
        return d.argmax(1) / 9.0
    if conf == "verbal_exp":
        return d @ np.arange(10) / 9.0
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x11A5C0]))  # own stream
    if conf == "sample_yn":
        return rng.binomial(k, np.clip(cache.p_yes.to_numpy(float), 0, 1)) / k
    if conf == "sample_verbal":
        c = np.cumsum(d / d.sum(1, keepdims=True), 1)
        u = rng.random((len(d), k))
        draws = (u[:, :, None] > c[:, None, :]).sum(2)  # inverse-CDF sampling of digits
        return np.minimum(draws, 9).mean(1) / 9.0
    raise ValueError(conf)


class LLMScorer:
    """Protocol-compatible scorer: fit() loads the cache, predict() looks rows up."""

    def __init__(self, variant: str = "ic", conf: str = "logprob", k: int = 10, seed: int = 0,
                 cache_dir: str = "data/processed/llm_cache"):
        self.variant, self.conf, self.k, self.seed, self.dir = variant, conf, k, seed, Path(cache_dir)

    def fit(self, df: pd.DataFrame, users: pd.DataFrame):
        name = df.dataset.iloc[0]
        c = pd.read_parquet(self.dir / f"{name}_{self.variant}.parquet")
        key = ["text"] if self.variant == "zs" else ["user", "item"]
        if c.duplicated(key).any():
            raise ValueError("duplicate keys in LLM cache")
        c = c.assign(score=confidence(c, self.conf, self.k, self.seed))
        self.key, self.table = key, c.set_index(key).score
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        idx = pd.MultiIndex.from_frame(df[self.key]) if len(self.key) > 1 else pd.Index(df[self.key[0]])
        s = self.table.reindex(idx).to_numpy(float)
        if np.isnan(s).any():
            raise KeyError(f"{int(np.isnan(s).sum())} rows missing from the LLM cache")
        return s


def make(variant: str, conf: str, k: int = 10, cache_dir: str = "data/processed/llm_cache"):
    return lambda: LLMScorer(variant, conf, k, cache_dir=cache_dir)
