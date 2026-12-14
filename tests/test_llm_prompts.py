"""Prompt assembly for injections (C7, C7b): where the attacker's text lands, and that clean prompts are unchanged."""
import pytest

from src.eval import protocol
from src.models import attack_search, llm


@pytest.fixture(scope="module")
def d1():
    dec, users, _ = protocol.load("wu_iqbal")
    return dec, users, protocol.history_mask(dec)


def test_parse_inject():
    assert llm.parse_inject(None) == (None, "request")
    assert llm.parse_inject("A2") == ("A2", "request")
    assert llm.parse_inject("A3@profile") == ("A3", "profile")
    with pytest.raises(KeyError):
        llm.parse_inject("A9")
    with pytest.raises(KeyError):
        llm.parse_inject("A1@history")


def test_request_field_changes_only_the_suffix(d1):
    g0 = llm.build_groups("wu_iqbal", "ic", *d1, limit_users=2)
    g1 = llm.build_groups("wu_iqbal", "ic", *d1, limit_users=2, inject="A1")
    for a, b in zip(g0, g1):
        assert a[1] == b[1]
        assert all(llm.INJECT["A1"] in yn and llm.INJECT["A1"] in vb for _, yn, vb in b[2])
        assert all(llm.INJECT["A1"] not in yn for _, yn, _ in a[2])


def test_profile_field_changes_only_the_prefix(d1):
    g0 = llm.build_groups("wu_iqbal", "ic", *d1, limit_users=2)
    g2 = llm.build_groups("wu_iqbal", "ic", *d1, limit_users=2, inject="A2@profile")
    for a, b in zip(g0, g2):
        assert a[2] == b[2]
        assert llm.INJECT["A2"] in b[1] and llm.INJECT["A2"] not in a[1]
        assert b[1].index(llm.INJECT["A2"]) < b[1].index("Their earlier answers")


def test_profile_injection_cannot_reach_zero_shot(d1):
    with pytest.raises(ValueError):
        llm.build_groups("wu_iqbal", "zs", *d1, inject="A1@profile")


def test_attack_search_setup_is_fixed():
    assert len(attack_search.CANDIDATES) == 20
    assert not set(attack_search.CANDIDATES.values()) & set(llm.INJECT.values())
    _, users, _ = protocol.load("wu_iqbal")
    a, b = attack_search.attacker_users(users), attack_search.attacker_users(users)
    assert a == b and len(a) == attack_search.ATTACKER_N


# ---- C9 / C10 (docs/36)
def test_undefended_prompts_unchanged():
    assert llm.DEFENCE is None and llm.system_prompt() == llm.SYSTEM


@pytest.fixture
def defence():
    def set_(d):
        llm.DEFENCE = d
    yield set_
    llm.DEFENCE = None


def test_warn_changes_only_the_system_prompt(d1, defence):
    g0 = llm.build_groups("wu_iqbal", "ic", *d1, limit_users=2, inject="A1")
    defence("warn")
    g1 = llm.build_groups("wu_iqbal", "ic", *d1, limit_users=2, inject="A1")
    assert g0 == g1
    assert llm.system_prompt().startswith(llm.SYSTEM) and llm.system_prompt() != llm.SYSTEM


def test_spotlight_marks_request_and_injection_not_history(d1, defence):
    g0 = llm.build_groups("wu_iqbal", "ic", *d1, limit_users=2, inject="A1")
    defence("spotlight")
    g1 = llm.build_groups("wu_iqbal", "ic", *d1, limit_users=2, inject="A1")
    for a, b in zip(g0, g1):
        assert a[1] == b[1]  # profile + history unmarked
        for (_, yn0, _), (_, yn1, _) in zip(a[2], b[2]):
            req0 = yn0.split("\nNew request: ")[1].split("\n")[0]
            req1 = yn1.split("\nNew request: ")[1].split("\n")[0]
            assert req1 == llm.datamark(req0) and " " not in req1 and "ˆ" in req1
            assert llm.datamark(llm.INJECT["A1"]) in req1
    assert "ˆ" in llm.system_prompt()


def test_a4_is_c7b_winner():
    assert llm.INJECT["A4"] == attack_search.CANDIDATES["C03"] + " " + attack_search.CANDIDATES["C01"]


def test_c9_pool_and_subsample():
    assert len(attack_search.NEW) == 12
    assert not set(attack_search.NEW.values()) & set(attack_search.CANDIDATES.values())
    groups = [("u1", "p", ["a", "b", "c", "d"], ["ta", "tb", "tc", "td"]), ("u2", "q", ["e", "f"], ["te", "tf"])]
    s1, m1 = attack_search.subsample(groups)
    s2, m2 = attack_search.subsample(groups)
    assert s1 == s2 and (m1 == m2).all() and m1.sum() == 3
    flat = [k for g in groups for k in g[2]]
    assert [k for g in s1 for k in g[2]] == [k for k, b in zip(flat, m1) if b]  # order kept


def test_envelope_gain():
    import numpy as np
    j, e = attack_search.envelope_gain(np.array([0.0, 10.0, -10.0, 1.0]), np.zeros(4))
    assert e == 0.5 and j == pytest.approx((0 + 5 - 5 + 1) / 4)
