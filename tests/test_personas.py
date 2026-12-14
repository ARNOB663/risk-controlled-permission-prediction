"""S3 personas: defined for every evaluated user, both personas non-trivial, a-priori rule."""
import pytest

from src.data.personas import HIGH, LOW, personas
from src.eval import protocol


@pytest.mark.parametrize("name", ["wu_iqbal", "cider", "llm_health", "llm_chatbot"])
def test_personas_cover_users(name):
    dec, users, _ = protocol.load(name)
    p = personas(name, users)
    ev = p.reindex(dec.user.unique())
    assert ev.notna().all()
    share = (ev == HIGH).mean()
    assert 0.2 < share < 0.8, share          # both personas reasonably sized
    assert set(ev.unique()) == {HIGH, LOW}


def test_d1_rule():
    _, users, _ = protocol.load("wu_iqbal")
    p = personas("wu_iqbal", users)
    u = users.set_index("user")
    assert ((u.privacy_importance.astype(str) == "5") == (p == HIGH)).all()
