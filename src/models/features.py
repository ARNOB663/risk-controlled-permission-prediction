"""Feature scorers (T6): LightGBM and logistic regression on item metadata + leak-free
target-encoded item/user rates + user profile numbers.

Leakage control: training users are treated like evaluation users.
  - history rows = first 25% of each user's questionnaire (protocol.history_mask);
    user features come only from a user's history rows.
  - item rate for a training row comes from training users in OTHER user-folds (5-fold by user);
    item rate for an evaluation row comes from all training rows.
  - the model is trained only on non-history rows of training users.
Evaluation users' history rows arrive in fit() (they are known at deployment) and are used only
for their user features, never as training targets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.protocol import history_mask

CAT_COLS = {
    "wu_iqbal": ["domain", "tool", "dtype", "group"],
    "cider": ["scenario", "role", "condition", "scenario_type", "tp_type", "group"],
    "llm_health": ["info_type", "question_kind", "target"],
    "llm_chatbot": ["recipient", "location", "purpose", "data", "consent", "anonymized", "pii"],
}
NUM_COLS = {
    "wu_iqbal": ["unnecessary"],
    "cider": ["granularity", "identifiability"],
    "llm_health": [],
    "llm_chatbot": [],
}
USER_NUM = {
    "wu_iqbal": ["privacy_importance", "ai_trust"],
    "cider": ["need_for_privacy", "ai_attitude"],
    "llm_health": [],
    "llm_chatbot": [],
}


def _binary(df):
    return df[df.label3.isin(["allow", "deny"])]


class _FeatureBase:
    def __init__(self, k_item: float = 5.0, k_user: float = 3.0, seed: int = 0, prior: str | None = None):
        """prior (T10): None = USER_NUM columns (pilot default); "none" = no profile numbers;
        "full" = every parsed attitude item (src/data/profile.py), for all four datasets."""
        self.ki, self.ku, self.seed, self.prior = k_item, k_user, seed, prior

    # -------------------------------------------------------------- feature building
    def _user_feats(self, hist: pd.DataFrame) -> pd.DataFrame:
        b = _binary(hist)
        st = b.groupby("user").y.agg(["sum", "count"])
        f = pd.DataFrame(index=st.index)
        f["u_rate"] = (st["sum"] + self.ku * self.g) / (st["count"] + self.ku)
        f["u_n"] = st["count"]
        ask = hist.groupby("user").label3.apply(lambda s: (s == "ask").mean())
        f["u_ask"] = ask.reindex(f.index)
        # group-specific history rate (e.g. unnecessary data) if present
        return f

    def _item_rate(self, src: pd.DataFrame) -> pd.Series:
        b = _binary(src)
        st = b.groupby("item").y.agg(["sum", "count"])
        return (st["sum"] + self.ki * self.g) / (st["count"] + self.ki)

    def _matrix(self, df: pd.DataFrame, item_rate: pd.Series, ufeat: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        for c in self.cats:
            X[c] = pd.Categorical(df[c].astype(str), categories=self.cat_levels[c])
        for c in self.nums:
            X[c] = df[c].astype(float)
        X["i_rate"] = df.item.map(item_rate).fillna(self.g).to_numpy()
        uf = ufeat.reindex(df.user)
        X["u_rate"] = uf.u_rate.fillna(self.g).to_numpy()
        X["u_n"] = uf.u_n.fillna(0).to_numpy()
        X["u_ask"] = uf.u_ask.fillna(0).to_numpy()
        for c in self.unum:
            X[c] = df.user.map(self.uprof[c]).astype(float).to_numpy()
        return X

    # -------------------------------------------------------------- fit / predict
    def fit(self, df: pd.DataFrame, users: pd.DataFrame):
        name = df.dataset.iloc[0]
        self.cats, self.nums = CAT_COLS[name], NUM_COLS[name]
        self.cat_levels = {c: sorted(df[c].astype(str).unique()) for c in self.cats}
        if self.prior is None:
            self.unum = USER_NUM[name]
            self.uprof = {c: pd.to_numeric(users.set_index("user")[c], errors="coerce") for c in self.unum}
        elif self.prior == "none":
            self.unum, self.uprof = [], {}
        elif self.prior == "full":
            from src.data.profile import profile_numbers
            P = profile_numbers(name, users)
            self.unum, self.uprof = list(P.columns), {c: P[c] for c in P.columns}
        else:
            raise ValueError(self.prior)
        b = _binary(df)
        self.g = float(b.y.mean())
        # history flag computed by the protocol on the full questionnaire. Evaluation users arrive
        # here with history rows only; training users with all rows (first 25% flagged as history).
        hist = df.is_hist.to_numpy() if "is_hist" in df.columns else history_mask(df)
        self.ufeat = self._user_feats(df[hist])
        # training targets: non-history binary rows
        tr = df[~hist & df.label3.isin(["allow", "deny"])]
        # out-of-fold item rates by user-fold
        rng = np.random.default_rng(self.seed)
        uu = pd.unique(df.user)
        fold = pd.Series(rng.integers(0, 5, len(uu)), index=uu)
        parts = []
        for k in range(5):
            m = tr.user.map(fold).to_numpy() == k
            other = df[df.user.map(fold).to_numpy() != k]
            parts.append(self._matrix(tr[m], self._item_rate(other), self.ufeat))
        X = pd.concat(parts).loc[tr.index]
        self.item_rate = self._item_rate(df)
        self._train(X, tr.y.to_numpy())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self._predict(self._matrix(df, self.item_rate, self.ufeat))


class LGBMScorer(_FeatureBase):
    def _train(self, X, y):
        import lightgbm as lgb
        self.m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                    min_child_samples=20, subsample=0.8, subsample_freq=1,
                                    colsample_bytree=0.8, reg_lambda=1.0, random_state=self.seed,
                                    verbose=-1)
        self.m.fit(X, y)

    def _predict(self, X):
        return self.m.predict_proba(X)[:, 1]


class LogRegScorer(_FeatureBase):
    def _train(self, X, y):
        from sklearn.linear_model import LogisticRegression
        self.cols = None
        Z = self._design(X, fit=True)
        self.m = LogisticRegression(C=1.0, max_iter=2000)
        self.m.fit(Z, y)

    def _design(self, X, fit=False):
        Z = pd.get_dummies(X, columns=self.cats, dummy_na=False, dtype=float)
        for c in ["i_rate", "u_rate"]:
            p = np.clip(Z[c].to_numpy(), 1e-3, 1 - 1e-3)
            Z[c + "_logit"] = np.log(p / (1 - p))
        Z = Z.fillna(0)
        if fit:
            self.cols = list(Z.columns)
            self.mu, self.sd = Z.mean(), Z.std().replace(0, 1)
        Z = Z.reindex(columns=self.cols, fill_value=0.0)
        return ((Z - self.mu) / self.sd).to_numpy()

    def _predict(self, X):
        return self.m.predict_proba(self._design(X))[:, 1]
