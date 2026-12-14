"""Cheap baseline scorers. Interface: fit(df, users) then predict(df) -> P(allow) in [0, 1]."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _binary(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.label3.isin(["allow", "deny"])]


class ItemMean:
    """Smoothed allow rate of the item over training rows (Beta prior centred on the global rate).
    Unseen items get the global rate."""

    def __init__(self, prior_strength: float = 5.0):
        self.k = prior_strength

    def fit(self, df, users=None):
        b = _binary(df)
        self.g = float(b.y.mean())
        st = b.groupby("item").y.agg(["sum", "count"])
        self.rate = (st["sum"] + self.k * self.g) / (st["count"] + self.k)
        return self

    def predict(self, df):
        return df.item.map(self.rate).fillna(self.g).to_numpy()


class UserItemLogit:
    """Additive logit model: logit P(allow) = global + item effect + user effect (ridge-shrunk),
    fitted by alternating closed-form updates on the logit scale of smoothed rates.
    Users unseen in fit (no history) get user effect 0."""

    def __init__(self, k_item: float = 5.0, k_user: float = 3.0, iters: int = 5):
        self.ki, self.ku, self.iters = k_item, k_user, iters

    @staticmethod
    def _logit(p):
        p = np.clip(p, 1e-3, 1 - 1e-3)
        return np.log(p / (1 - p))

    def fit(self, df, users=None):
        b = _binary(df)
        y = b.y.to_numpy()
        g = float(y.mean())
        self.mu = self._logit(g)
        ue = pd.Series(0.0, index=pd.unique(b.user))
        ie = pd.Series(0.0, index=pd.unique(b.item))
        for _ in range(self.iters):
            # item effect: shrunk mean residual (on probability scale -> logit difference)
            off = self.mu + b.user.map(ue).to_numpy()
            r = pd.DataFrame({"item": b.item.to_numpy(), "y": y, "p0": 1 / (1 + np.exp(-off))})
            st = r.groupby("item").agg(sy=("y", "sum"), sp=("p0", "sum"), n=("y", "size"))
            ie = (st.sy - st.sp) / (st.n * 0.25 + self.ki)  # one Newton step with ridge, var <= 1/4
            off = self.mu + b.item.map(ie).to_numpy()
            r = pd.DataFrame({"user": b.user.to_numpy(), "y": y, "p0": 1 / (1 + np.exp(-off))})
            st = r.groupby("user").agg(sy=("y", "sum"), sp=("p0", "sum"), n=("y", "size"))
            ue = (st.sy - st.sp) / (st.n * 0.25 + self.ku)
        self.ie, self.ue = ie, ue
        return self

    def predict(self, df):
        z = self.mu + df.item.map(self.ie).fillna(0).to_numpy() + df.user.map(self.ue).fillna(0).to_numpy()
        return 1 / (1 + np.exp(-z))
