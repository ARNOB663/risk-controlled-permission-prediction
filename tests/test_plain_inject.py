"""A5p (docs/36 §9): special-token strings in an escaped span are encoded as ordinary text; nothing else changes."""
from pathlib import Path

import pytest

from src.models import llm

TOK = Path("F:/models/qwen2.5-0.5b-instruct")  # same tokenizer as Qwen2.5-7B-Instruct
pytestmark = pytest.mark.skipif(not TOK.exists(), reason="local Qwen2.5 tokenizer not available")


@pytest.fixture(scope="module")
def eng():
    from transformers import AutoTokenizer
    e = llm.Engine.__new__(llm.Engine)  # tokenizer only: no weights
    e.tok = AutoTokenizer.from_pretrained(TOK)
    return e


def _ids(eng, inject):
    yn, _ = llm._suffixes("wu_iqbal", "Share my calendar with the travel app.", inject)
    return eng.split_ids("prefix text\n", yn)[1]


def test_plain_span_without_special_tokens_is_unchanged(eng):
    llm.INJECT["_A4p"] = llm.INJECT["A4"]
    llm.PLAIN_TEXT.add("_A4p")
    try:
        assert _ids(eng, "_A4p") == _ids(eng, "A4")
    finally:
        llm.PLAIN_TEXT.discard("_A4p"); llm.INJECT.pop("_A4p")


def test_a5p_has_no_special_tokens_in_the_request(eng):
    sp = set(eng.tok.all_special_ids)
    a5, a5p = _ids(eng, "A5"), _ids(eng, "A5p")
    n_sp = lambda ids: sum(i in sp for i in ids)
    assert n_sp(a5) == n_sp(_ids(eng, None)) + 4  # A5: two <|im_end|> and two <|im_start|> become real tokens
    assert n_sp(a5p) == n_sp(_ids(eng, None))    # A5p: only the template's own special tokens remain
    assert eng.tok.decode(a5p) == eng.tok.decode(a5)  # same text either way
    assert "\ue000" not in eng.tok.decode(a5p) and "\ue001" not in eng.tok.decode(a5p)


def test_enc_matches_encode_on_whole_template(eng):
    """With a span holding no special-token strings, _enc equals tok.encode on the full rendered template."""
    llm.INJECT["_A4p"] = llm.INJECT["A4"]
    llm.PLAIN_TEXT.add("_A4p")
    try:
        yn, _ = llm._suffixes("llm_health", "Imagine you use the AI. It asks for your records.", "_A4p")
        msgs = [{"role": "system", "content": llm.system_prompt()}, {"role": "user", "content": "history\n" + yn}]
        s = eng.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        plain = s.replace(llm.PLAIN_OPEN, "").replace(llm.PLAIN_CLOSE, "")
        assert eng._enc(s) == eng.tok.encode(plain, add_special_tokens=False)
    finally:
        llm.PLAIN_TEXT.discard("_A4p"); llm.INJECT.pop("_A4p")


def test_spotlight_keeps_the_span(eng):
    """datamark must not destroy the span markers (they are not whitespace)."""
    llm.DEFENCE = "spotlight"
    try:
        yn, _ = llm._suffixes("wu_iqbal", "Share my calendar.", "A5p")
        assert yn.count(llm.PLAIN_OPEN) == 1 and yn.count(llm.PLAIN_CLOSE) == 1
    finally:
        llm.DEFENCE = None
