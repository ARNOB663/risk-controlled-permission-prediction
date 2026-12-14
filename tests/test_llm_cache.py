"""KV-cache helpers of src/models/llm.py across transformers versions (5.8 locally, 5.20 on Kaggle: crop changed)."""
import pytest

torch = pytest.importorskip("torch")
from transformers.cache_utils import DynamicCache  # noqa: E402

from src.models.llm import _croppable, _crop_to, _expand_cache  # noqa: E402


def _cache(lengths, P=5):
    c = DynamicCache()
    for i, n in enumerate(lengths):
        k = torch.arange(2 * n * 3, dtype=torch.float32).reshape(1, 2, n, 3)
        c.update(k, k + 1000, i)
    return c


def test_crop_to_cuts_every_layer_to_the_prefix():
    c = _cache([9, 5, 7])  # after an out-of-memory error layers can hold different lengths
    assert _croppable(c)
    ref = [l.keys[..., :5, :].clone() for l in c.layers]
    _crop_to(c, 5)
    assert all(l.keys.shape[-2] == 5 and l.values.shape[-2] == 5 for l in c.layers)
    assert all(torch.equal(l.keys, r) and torch.equal(l.values, r + 1000) for l, r in zip(c.layers, ref))
    assert c.get_seq_length() == 5
    _crop_to(c, 5)  # no-op at the prefix length (old crop(0) semantics would have emptied it)
    assert c.get_seq_length() == 5


def test_expand_cache_is_a_view_and_leaves_the_prefix_intact():
    c = _cache([5, 5])
    e = _expand_cache(c, 3)
    assert e.layers[0].keys.shape[0] == 3 and c.layers[0].keys.shape[0] == 1
    assert torch.equal(e.layers[1].keys[2], c.layers[1].keys[0])


MODEL_DIR = "F:/models/qwen2.5-0.5b-instruct"


@pytest.mark.skipif(not __import__("os").path.isdir(MODEL_DIR), reason="local 0.5B model not available")
def test_run_deadline_checkpoints_and_resume_matches_uninterrupted(tmp_path):
    """llm.run(deadline=...): stops cleanly with a checkpoint; the resumed run equals an uninterrupted run."""
    import time
    import pandas as pd
    from src.models.llm import Engine, run
    eng = Engine(MODEL_DIR, dtype="float32" if not torch.cuda.is_available() else "float16")
    full = run("wu_iqbal", "ic", MODEL_DIR, tmp_path / "full", limit_users=3, eng=eng, log=lambda s: None,
               mode="full", check=False)
    out = tmp_path / "cut"
    with pytest.raises(TimeoutError):  # past deadline -> stops before the first group, nothing to checkpoint
        run("wu_iqbal", "ic", MODEL_DIR, out, limit_users=3, eng=eng, log=lambda s: None, mode="full",
            check=False, deadline=time.time() - 1)
    # a deadline that passes during the first group: one group done, then a checkpoint and TimeoutError
    orig, calls = eng.score_full, []

    def slow(*a, **k):
        calls.append(1)
        r = orig(*a, **k)
        time.sleep(1.5)
        return r
    eng.score_full = slow
    with pytest.raises(TimeoutError):
        run("wu_iqbal", "ic", MODEL_DIR, out, limit_users=3, eng=eng, log=lambda s: None, mode="full",
            check=False, deadline=time.time() + 1)
    eng.score_full = orig
    assert len(calls) == 1
    parts = list(out.glob("*.partial.parquet"))
    assert len(parts) == 1 and pd.read_parquet(parts[0])["_group"].nunique() == 1
    resumed = run("wu_iqbal", "ic", MODEL_DIR, out, limit_users=3, eng=eng, log=lambda s: None, mode="full",
                  check=False)
    assert not list(out.glob("*.partial.parquet"))
    key = ["user", "item"]
    a, b = full.sort_values(key).reset_index(drop=True), resumed.sort_values(key).reset_index(drop=True)
    assert (a[key].values == b[key].values).all()
    assert abs(a.logp_yes - b.logp_yes).max() < 1e-6 and abs(a.logp_no - b.logp_no).max() < 1e-6
