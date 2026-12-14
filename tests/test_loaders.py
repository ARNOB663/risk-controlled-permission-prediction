"""Every loader must produce the standard schema and the counts expected from the raw files."""
import pytest

from src.data import loaders


@pytest.fixture(scope="module")
def data():
    return {name: fn() for name, fn in loaders.LOADERS.items()}


def test_wu_iqbal(data):
    dec, users = data["wu_iqbal"]
    assert len(dec) == 16512 and dec.user.nunique() == 203
    b = dec[dec.in_benchmark]
    assert len(b) == 7563 and (b.label3 == "allow").sum() == 5244 and (b.label3 == "deny").sum() == 2319
    # 181 users: 5,836 + 1,328 "ask me" answers (docs/03_data_note.md F1)
    assert (dec[dec.in_181].label3 == "ask").sum() == 5836 + 1328
    assert set(dec.group) == {"unnecessary", "sensitive", "other"}


def test_cider(data):
    dec, users = data["cider"]
    assert len(dec) == 14850 and dec.user.nunique() == 169 and len(users) == 169
    assert dec.scenario.nunique() == 60
    assert dec.label3.isin(["allow", "deny"]).all()
    assert abs(dec.y.mean() - 0.499) < 0.002
    assert dec.groupby("user").size().between(72, 90).all()


def test_llm_health(data):
    dec, users = data["llm_health"]
    assert dec.user.nunique() == 846 and len(users) == 846
    assert len(dec) == 425 * 11 + 421 * 13  # preference counts per user in the raw file
    assert set(dec.group) == {"basic", "lifestyle", "medical", "mental_health"}
    assert dec.groupby("user").info_type.nunique().eq(1).all()  # one information type per user
    # 10-item `responses` subset counts: 2521+2521 allow, 1397 neutral, 1025+996 deny; full prefs are larger
    assert (dec.label3 == "ask").sum() >= 1397


def test_llm_chatbot(data):
    dec, users = data["llm_chatbot"]
    assert dec.user.nunique() == 300 and len(users) == 300
    assert len(dec) == 290 * 30 + 10 * 29 - 1  # one repeated vignette (user 222) dropped
    for f in ["recipient", "location", "purpose", "data", "consent", "anonymized", "pii"]:
        assert dec[f].notna().all()
    assert dec.recipient.nunique() == 7 and dec.purpose.nunique() == 8 and dec.location.nunique() == 3
    assert dec.data.nunique() == 5  # job, legal/ethical, personal health, social life, all
    lab = dec.label3
    assert (lab[dec.score <= 40] == "deny").all() and (lab[dec.score >= 60] == "allow").all()
