"""S3: privacy personas from users' OWN attitude answers (never from their permission labels).

Fixed a priori on 2026-11-26, before any S3 result. Two personas per dataset:
    high   = top response category (ordinal scales: D1, D3) or above the sample median
             (continuous scales: D2, D4)
    lower  = everyone else
D1 wu_iqbal    "Privacy importance (1-5)" == 5
D2 cider       Need-for-Privacy score (NFP-S) > median over all users
D3 llm_health  "You are concerned about health privacy" == "Strongly agree"
D4 llm_chatbot "I have privacy concerns about conversations with ChatGPT" (0-100) > median
Personas are user-level covariates, so calibrating within each persona keeps users exchangeable
inside the persona (Mondrian / group-conditional CRC with disjoint user groups).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HIGH, LOW = "high_concern", "lower_concern"


def _d3(text: pd.Series) -> pd.Series:
    v = text.str.extract(r"You are concerned about health privacy -> ([^.]+)\.")[0]
    return (v == "Strongly agree").where(v.notna())


def _d4(text: pd.Series) -> pd.Series:
    v = text.str.extract(r"I have privacy concerns about conversations with ChatGPT\..*?-> (\d+)\.")[0].astype(float)
    return (v > v.median()).where(v.notna())


def personas(name: str, users: pd.DataFrame) -> pd.Series:
    """Series user -> HIGH / LOW for the users in `users` (median over the rows given)."""
    u = users.set_index("user")
    if name == "wu_iqbal":
        high = u.privacy_importance.astype(str) == "5"
    elif name == "cider":
        high = u.need_for_privacy > u.need_for_privacy.median()
    elif name == "llm_health":
        high = _d3(u.profile_text)
    elif name == "llm_chatbot":
        high = _d4(u.profile_text)
    else:
        raise ValueError(name)
    if high.isna().any():
        raise ValueError(f"{name}: persona undefined for {int(high.isna().sum())} users")
    return pd.Series(np.where(high.astype(bool).to_numpy(), HIGH, LOW), index=u.index, name="persona")
