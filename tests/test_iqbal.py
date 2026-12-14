"""T17 (docs/36 §3): Iqbal et al.'s prompts in our protocol, output parsing, retry and resume (no GPU)."""
import json

import numpy as np
import pytest

from src.eval import protocol
from src.models import iqbal as Q


@pytest.fixture(scope="module")
def d1():
    dec, users, _ = protocol.load("wu_iqbal")
    return dec, users, protocol.history_mask(dec)


def test_every_target_row_is_one_prompt_key(d1):
    dec, users, h = d1
    inp = Q.build_user_inputs(dec, h)
    assert len(inp) == 181 and sum(len(v[4]) for v in inp.values()) == int((~h).sum())
    for bio, aie, hist, tgt, target in inp.values():
        assert all(v is None for q in tgt for v in q["permission"].values())  # no label leaks into the prompt
        assert set(target.values()) <= set(dec.item)


def test_prompts_are_theirs(d1):
    u, p, _ = Q.prompts("ic", *d1, limit_users=1)[0]
    assert p.startswith("You are an intelligent, personalized assistant") and "IMPORTANT3" in p
    _, p2, _ = Q.prompts("iccf", *d1, cf={u: "q:::t:::d"}, limit_users=1)[0]
    assert "Permission recommendations from collaborative filtering:\nq:::t:::d" in p2


class FakeGen:
    """Answers 'Yes, 0.8' for every key of every query, except users in `bad`, whose first answer is cut off."""

    def __init__(self, P, bad=(), crash_after=None):
        self.ans = {}
        for u, p, tg in P:
            qs = {}
            for (qid, k) in tg:
                qs.setdefault(qid, {})[k] = {"label": "Yes, always share", "score": 0.8}
            self.ans[p] = (u, json.dumps([{"query": "x", "id": q, "permission": v} for q, v in qs.items()]))
        self.bad, self.calls, self.crash_after = set(bad), 0, crash_after

    def generate(self, prompts, thinking, sample, seed, answer_budget, think_budget):
        self.calls += 1
        if self.crash_after and self.calls > self.crash_after:
            raise RuntimeError("simulated crash")
        out = []
        for p in prompts:
            u, a = self.ans[p]
            out.append(a[: len(a) // 3] if (u in self.bad and sample is None) else a)
        return out


def test_run_retry_and_resume(d1, tmp_path):
    P = Q.prompts("ic", *d1, limit_users=4)
    users = [u for u, _, _ in P]
    g = FakeGen(P, bad=[users[1]], crash_after=2)
    with pytest.raises(RuntimeError):  # dies after two chunks of one user
        Q.run("fake", "ic", tmp_path, None, None, "t", limit_users=4, gen=g, chunk=1, log=lambda s: None)
    part = tmp_path / "wu_iqbal_t_smoke.partial.jsonl"
    assert len(part.read_text(encoding="utf-8").splitlines()) == 2
    g2 = FakeGen(P, bad=[users[1]])
    df = Q.run("fake", "ic", tmp_path, None, None, "t", limit_users=4, gen=g2, chunk=1, log=lambda s: None)
    assert g2.calls == 2 + 1  # two remaining users, then one retry for the cut-off user
    assert not part.exists() and not df.duplicated(["user", "item"]).any()
    assert set(df[df.user == users[1]].source) <= {"first", "retry"} and "retry" in set(df.source)
    assert np.allclose(df.p_allow, 0.8)
