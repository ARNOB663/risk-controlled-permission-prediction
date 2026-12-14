"""llm.run(resume=True): an interrupted run continues from its checkpoint and ends identical to an uninterrupted one.
Uses a fake engine (deterministic log-probs from the token ids), so no GPU or model is needed."""
import numpy as np
import pandas as pd
import pytest

from src.models import llm


class FakeEngine:
    kv_budget = 1000
    yes_ids, no_ids, digit_ids = [1], [2], list(range(10, 20))

    def __init__(self, fail_after=None):
        self.calls, self.fail_after = 0, fail_after

    def split_ids(self, prefix, suffix):
        enc = lambda s: [ord(c) % 97 for c in s]
        return enc(prefix), enc(suffix)

    def _lp(self, prefix, suffixes):
        out = []
        for s in suffixes:
            r = np.random.default_rng([len(prefix), sum(s), len(s)]).normal(size=12)
            out.append(r - np.logaddexp.reduce(r))
        return np.array(out)

    def score_reuse(self, prefix, suffixes):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise KeyboardInterrupt("simulated interruption")
        return self._lp(prefix, suffixes)

    score_full = score_reuse


def test_resume_matches_uninterrupted(tmp_path):
    ref = llm.run("llm_health", "ic", "fake", tmp_path / "ref", limit_users=30, eng=FakeEngine(), check=False,
                  mode="reuse", log=lambda s: None, resume=False)
    out = tmp_path / "int"
    with pytest.raises(KeyboardInterrupt):
        llm.run("llm_health", "ic", "fake", out, limit_users=30, eng=FakeEngine(fail_after=12), check=False,
                mode="reuse", log=lambda s: None, ckpt_min=0)
    part = out / "llm_health_ic_smoke.partial.parquet"
    assert part.exists() and 0 < pd.read_parquet(part)["_group"].nunique() < 30
    eng = FakeEngine()
    res = llm.run("llm_health", "ic", "fake", out, limit_users=30, eng=eng, check=False, mode="auto",
                  log=lambda s: None)
    assert eng.calls < 30  # only the missing groups were scored
    assert not part.exists()
    assert res["mode"].unique().tolist() == ["reuse"]  # the checkpoint's mode wins over mode="auto"
    m = ref.merge(res, on=["user", "item"], suffixes=("", "_r"))
    assert len(m) == len(ref) == len(res)
    assert np.allclose(m.p_yes, m.p_yes_r) and np.allclose(m.d3, m.d3_r)
    again = llm.run("llm_health", "ic", "fake", out, limit_users=30, eng=FakeEngine(fail_after=0), check=False,
                    log=lambda s: None)  # finished output: returned without scoring anything
    assert len(again) == len(res)
