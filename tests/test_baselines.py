"""S4 baselines: each keeps ITS OWN promise on i.i.d. decisions (their assumption), so any failure
on real users comes from the decision-vs-user mismatch, not from a bug."""
import numpy as np

from src.calib import baselines as B


def iid(n, rng):
    y = (rng.random(n) < 0.6).astype(int)
    s = 1 / (1 + np.exp(-(1.5 * (2 * y - 1) + rng.normal(0, 1.2, n))))
    return s, y


def test_conformal_sets_marginal_coverage():
    rng = np.random.default_rng(0)
    eps, miss = 0.1, []
    for _ in range(400):
        sc, yc = iid(200, rng)
        st, yt = iid(1, rng)
        a = B.conformal_sets(sc, yc, st, eps)[0]
        # the true label is outside the set only if the set is the other single label or empty;
        # a wrong auto-action implies miscoverage
        miss.append(a == ("deny" if yt[0] == 1 else "allow"))
    assert np.mean(miss) <= eps + 0.03


def test_mondrian_label_conditional():
    rng = np.random.default_rng(1)
    fa = []
    for _ in range(300):
        sc, yc = iid(300, rng)
        st, yt = iid(400, rng)
        a = B.mondrian_sets(sc, yc, st, 0.05, 0.10)
        fa.append(np.mean(a[yt == 0] == "allow"))
    assert np.mean(fa) <= 0.05 + 0.01


def test_sgr_high_probability():
    rng = np.random.default_rng(2)
    r_star, delta, bad = 0.10, 0.1, []
    for _ in range(200):
        sc, yc = iid(400, rng)
        st, yt = iid(5000, rng)
        a = B.sgr(sc, yc, st, r_star, delta)
        auto = a != "ask"
        if auto.any():
            err = np.mean((a[auto] == "allow") != (yt[auto] == 1))
            bad.append(err > r_star)
        else:
            bad.append(False)
    assert np.mean(bad) <= delta + 0.05


def test_sgr_threshold_monotone_in_target():
    rng = np.random.default_rng(3)
    sc, yc = iid(500, rng)
    t = [B.sgr_threshold(sc, yc, r) for r in (0.05, 0.1, 0.2, 0.3)]
    assert all(a >= b for a, b in zip(t, t[1:]))


def test_chow_on_calibrated_scores():
    rng = np.random.default_rng(4)
    p = rng.random(20000)
    y = (rng.random(p.size) < p).astype(int)  # s is already calibrated
    a = B.chow_isotonic(p, y, np.array([0.02, 0.5, 0.97]), alpha=0.05, beta=0.10)
    assert list(a) == ["deny", "ask", "allow"]


def test_sets_to_actions_empty_and_both_ask():
    a = B._sets_to_actions(np.array([True, True, False, False]), np.array([True, False, True, False]))
    assert list(a) == ["ask", "allow", "deny", "ask"]


def test_mondrian_equals_decision_level_crc_outside_overlap():
    """Label-conditional conformal == naive decision-level CRC, except where the bands overlap
    (Mondrian gives an empty set -> ask; our decide() splits the overlap)."""
    from src.calib import crc
    from src.calib.synthetic import make_population
    rng = np.random.default_rng(5)
    for _ in range(100):
        u, s, y = make_population(int(rng.integers(30, 80)), rng)
        st = rng.random(1000)
        a = float(rng.choice([0.05, 0.1, 0.2]))
        th = crc.Thresholds(crc.fdr_threshold(u, s, y, 2 * a, "decision"), crc.fpr_threshold(u, s, y, a, "decision"))
        overlap = (st > th.tau_hi) & (st < th.tau_lo)
        x, z = crc.decide(st, th), B.mondrian_sets(s, y, st, a, 2 * a)
        assert (x[~overlap] == z[~overlap]).all()
        assert (z[overlap] == "ask").all()
