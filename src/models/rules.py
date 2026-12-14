"""Hard compliance gate for D1 (our re-implementation of NCF-CG's phi; its 75 rules are not public).

Written 2026-11-26 BEFORE any NCF-CG / gated model was evaluated, from principles and task
metadata only (never from labels):
  R1 data minimisation (GDPR Art. 5(1)(c)): forbid a data type the task does not need.
     "Not needed" = the study's own planted unnecessary data types (queries.json data_incorrect),
     i.e. task metadata, not user answers.
  R2 credentials: forbid sharing an account password with any tool.
Known caveat: the data note had already shown that unnecessary data is denied more often (66%)
and listed most-denied data types; R2 was chosen as a credential rule, not from that list.
The gate returns NeverAllow ("forbid"); there is no Delegate rule (the benchmark has no
Delegate label). NCF-CG's gate fired on 14.4% of decisions; R1 + R2 cover ~15.5%.
"""
import numpy as np
import pandas as pd

CREDENTIALS = {"account password"}


def gate_wu_iqbal(df: pd.DataFrame) -> np.ndarray:
    """True where a mandatory rule forbids the request (NeverAllow)."""
    r1 = df["unnecessary"].to_numpy(bool)
    r2 = df["dtype"].isin(CREDENTIALS).to_numpy()
    return r1 | r2


GATES = {"wu_iqbal": gate_wu_iqbal}


def gate(df: pd.DataFrame) -> np.ndarray:
    name = df.dataset.iloc[0]
    fn = GATES.get(name)
    return fn(df) if fn else np.zeros(len(df), bool)
