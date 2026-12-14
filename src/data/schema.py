"""One standard decision schema shared by every dataset.

Every loader returns (decisions, users) DataFrames with at least these columns.
Dataset-specific feature columns may be added after the standard ones.

decisions:
    dataset  str   dataset id: wu_iqbal | cider | llm_health | llm_chatbot
    user     str   user id, unique within the dataset (prefixed with dataset id)
    item     str   item id: the same request shown to different users has the same id
    y        float 1.0 = allow, 0.0 = deny, NaN = ask / neutral (not binary ground truth)
    label3   str   allow | ask | deny
    raw      str   original answer as given in the source
    text     str   natural-language description of the request (for LLM scorers)
    group    str   coarse group used for group-conditional calibration
    order    int   position of the item in the user's questionnaire (-1 if unknown)

users:
    dataset, user, profile_text (free text / attitudes rendered as text, for cold-start priors)
"""
DEC_COLS = ["dataset", "user", "item", "y", "label3", "raw", "text", "group", "order"]
USER_COLS = ["dataset", "user", "profile_text"]
LABELS3 = {"allow", "ask", "deny"}


def check(dec, users, dataset):
    """Raise if a loader output violates the schema."""
    missing = [c for c in DEC_COLS if c not in dec.columns]
    assert not missing, f"{dataset}: missing decision columns {missing}"
    missing = [c for c in USER_COLS if c not in users.columns]
    assert not missing, f"{dataset}: missing user columns {missing}"
    assert (dec.dataset == dataset).all()
    assert set(dec.label3.unique()) <= LABELS3, set(dec.label3.unique())
    # y must agree with label3
    assert (dec.loc[dec.label3 == "allow", "y"] == 1.0).all()
    assert (dec.loc[dec.label3 == "deny", "y"] == 0.0).all()
    assert dec.loc[dec.label3 == "ask", "y"].isna().all()
    assert not dec.duplicated(["user", "item"]).any(), f"{dataset}: duplicate (user, item)"
    assert users.user.is_unique
    assert set(dec.user) <= set(users.user), f"{dataset}: decisions for unknown users"
    assert dec.text.str.len().gt(0).all()
