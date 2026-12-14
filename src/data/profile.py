"""T10: numeric privacy-attitude profile per user (the cold-start prior), from the users table only.

D1 privacy importance (1-5), AI trust (1-5)
D2 Need-for-Privacy score, AI attitude score
D3 four Likert attitude items (1 strongly disagree .. 5 strongly agree)
D4 five agreement items (0-100)
Missing answers stay NaN (the scorers impute).
"""
from __future__ import annotations

import pandas as pd

LIKERT = {"Strongly disagree": 1, "Somewhat disagree": 2, "Neutral": 3, "Somewhat agree": 4, "Strongly agree": 5}
D3_ITEMS = {
    "att_online_riskier": r"Is online healthcare consultation more likely to compromise privacy than asking a doctor face-to-face\? -> ([^.]+)\.",
    "att_will_use": r"You will use reliable LLM-based healthcare consultation services in the future -> ([^.]+)\.",
    "att_understand": r"You understand health privacy -> ([^.]+)\.",
    "att_concerned": r"You are concerned about health privacy -> ([^.]+)\.",
}
D4_ITEMS = {
    "att_collect_too_much": r"Online companies collect too much personal information\..*?-> (\d+)\.",
    "att_trust_websites": r"In general, I trust websites\..*?-> (\d+)\.",
    "att_privacy_important": r"In general, I believe privacy is important\..*?-> (\d+)\.",
    "att_chatgpt_concern": r"I have privacy concerns about conversations with ChatGPT\..*?-> (\d+)\.",
    "att_chats_private": r"my conversations with chatbots like ChatGPT will remain private\..*?-> (\d+)\.",
}


def profile_numbers(name: str, users: pd.DataFrame) -> pd.DataFrame:
    u = users.set_index("user")
    if name == "wu_iqbal":
        return u[["privacy_importance", "ai_trust"]].apply(pd.to_numeric, errors="coerce")
    if name == "cider":
        return u[["need_for_privacy", "ai_attitude"]].apply(pd.to_numeric, errors="coerce")
    if name == "llm_health":
        return pd.DataFrame({c: u.profile_text.str.extract(rx)[0].map(LIKERT) for c, rx in D3_ITEMS.items()})
    if name == "llm_chatbot":
        return pd.DataFrame({c: pd.to_numeric(u.profile_text.str.extract(rx)[0], errors="coerce")
                             for c, rx in D4_ITEMS.items()})
    raise ValueError(name)
