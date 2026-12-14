"""Metrics on a hand example + a protocol smoke run on real data."""
import numpy as np
import pandas as pd

from src.eval import protocol
from src.eval.metrics import evaluate
from src.models.simple import ItemMean, UserItemLogit


def test_metrics_hand_example():
    df = pd.DataFrame({
        "user":   ["a", "a", "a", "b", "b", "b"],
        "label3": ["deny", "deny", "allow", "deny", "allow", "ask"],
        "y":      [0, 0, 1, 0, 1, np.nan],
        "group":  ["g", "g", "g", "h", "h", "h"],
    })
    act = np.array(["allow", "ask", "allow", "deny", "deny", "ask"], dtype=object)
    m = evaluate(df, act)
    assert m["fpr_pooled"] == 1 / 3                       # 1 of 3 denials auto-allowed
    assert m["fpr_user"] == (0.5 + 0.0) / 2               # a: 1/2, b: 0/1
    assert m["fdr_pooled"] == 1 / 2 and m["fdr_user"] == 0.5
    assert m["ask_rate"] == 1 / 5 and m["ask_rate_all"] == 2 / 6
    assert m["acc_ncfcg"] == 2 / 5                        # correct: a allow->allow, b deny->deny
    assert m["ask_recall"] == 1.0 and m["consent_violation"] == 0.0
    assert m["fpr_user[g]"] == 0.5 and m["fpr_user[h]"] == 0.0


def test_history_mask_reveals_first_quarter():
    df = pd.DataFrame({"user": ["u"] * 8, "order": [0, 0, 1, 2, 3, 4, 5, 6]})
    h = protocol.history_mask(df, 0.25)  # 7 units -> floor(1.75) = 1 unit revealed (order 0)
    assert h.tolist() == [True, True] + [False] * 6


def test_protocol_smoke_runs_and_is_sane():
    for name, sc in [("llm_health", ItemMean), ("wu_iqbal", UserItemLogit)]:
        res = protocol.run(name, sc, sc.__name__, alphas=(0.10,), seeds=[0], folds=[0, 1], verbose=False)
        r = res[res.rule != "_quality"]
        o = r[r.rule == "_oracle_test"]
        assert (o.fpr_user <= 0.10 + 1e-9).all() and (o.fdr_user <= 0.20 + 1e-9).all()  # in-sample
        r = r[r.rule != "_oracle_test"]
        assert set(r.rule) == set(protocol.RULES)
        for c in ["fpr_user", "fpr_pooled", "ask_rate", "fdr_user"]:
            assert r[c].between(0, 1).all(), (name, c)
        q = res[res.rule == "_quality"]
        assert (q.auroc > 0.6).all(), (name, q.auroc.tolist())


def test_tail_share_and_quantiles():
    import pandas as pd
    from src.eval.metrics import evaluate
    # user a: 2 denials, 1 auto-allowed (FPR 0.5); b: 1 denial, blocked (0); c: 4 denials, 1 allowed (0.25)
    df = pd.DataFrame({"user": list("aabcccc"), "y": [0] * 7, "label3": ["deny"] * 7})
    act = ["allow", "ask", "deny", "allow", "deny", "ask", "deny"]
    m = evaluate(df, act, gamma=0.25)
    assert m["tail_share"] == 1 / 3          # only a is above 0.25 (c is exactly at it)
    assert m["fpr_user_max"] == 0.5
    assert abs(m["fpr_user"] - 0.25) < 1e-12


def test_per_user_counts_rebuild_metrics():
    import pandas as pd
    from src.eval.protocol import per_user_counts
    df = pd.DataFrame({"user": list("aaabbc"), "label3": ["deny", "deny", "allow", "deny", "allow", "ask"],
                       "y": [0, 0, 1, 0, 1, None]})
    act = ["allow", "ask", "deny", "deny", "ask", "allow"]
    c = per_user_counts(df, act).set_index("user")
    m = evaluate(df, act)
    fpr_u = (c.fa / c.k_deny)[c.k_deny > 0].mean()
    fdr_u = (c.fd / c.k_allow)[c.k_allow > 0].mean()
    assert abs(fpr_u - m["fpr_user"]) < 1e-12 and abs(fdr_u - m["fdr_user"]) < 1e-12
    assert abs(c.ask_bin.sum() / c.n_bin.sum() - m["ask_rate"]) < 1e-12
    assert c.loc["c"].n_bin == 0  # ask-labelled row is not binary
    assert (c.ask_deny + c.ask_allow == c.ask_bin).all()
    assert c.loc["a"].ask_deny == 1 and c.loc["b"].ask_allow == 1


def test_e2e_noise_metric():
    df = pd.DataFrame({"user": list("aaab"), "label3": ["deny", "deny", "allow", "deny"], "y": [0, 0, 1, 0]})
    act = ["allow", "ask", "ask", "deny"]
    m = evaluate(df, act, eps_noise=0.2)
    # a: (1 + 0.2) / 2 = 0.6 ; b: 0 -> mean 0.3 ; allow side: a only, asked -> 0.2
    assert abs(m["e2e_fpr_user"] - 0.3) < 1e-12 and abs(m["e2e_fdr_user"] - 0.2) < 1e-12
