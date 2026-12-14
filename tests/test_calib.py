"""Calibration layer: exact small cases, edge cases, and the statistical guarantee."""
import numpy as np
import pandas as pd
import pytest

from src.calib import crc
from src.calib.synthetic import make_population, run


def brute_force(users, s, y, alpha, level):
    """Reference: try every candidate tau and check the CRC bound directly."""
    users, s, y = np.asarray(users), np.asarray(s, float), np.asarray(y)
    d = y == 0
    if level == "user":
        us = np.unique(users[d])
        n = len(us)
        risk = lambda t: np.mean([np.mean(s[d & (users == u)] > t) for u in us])
    else:
        n = d.sum()
        risk = lambda t: np.mean(s[d] > t)
    for t in np.unique(s[d]):
        if n / (n + 1) * risk(t) + 1 / (n + 1) <= alpha + 1e-12:
            return t
    return np.inf


@pytest.mark.parametrize("level", ["user", "decision"])
def test_matches_brute_force(level):
    rng = np.random.default_rng(0)
    for _ in range(200):
        u, s, y = make_population(rng.integers(20, 60), rng)
        s = np.round(s, 2)  # force ties
        a = rng.choice([0.05, 0.1, 0.2])
        assert crc.fpr_threshold(u, s, y, a, level) == brute_force(u, s, y, a, level)


def test_hand_example():
    # two users; user A denials at 0.2, 0.9; user B denial at 0.6. n = 2 users.
    u = ["A", "A", "B", "B"]
    s = [0.2, 0.9, 0.6, 0.95]
    y = [0, 0, 0, 1]
    # Rhat(0.6) = mean(1/2, 0) = 0.25 ; bound = 2/3*0.25 + 1/3 = 0.5
    # Rhat(0.9) = 0 ; bound = 1/3
    assert crc.fpr_threshold(u, s, y, 0.5) == 0.6
    assert crc.fpr_threshold(u, s, y, 0.34) == 0.9
    assert crc.fpr_threshold(u, s, y, 0.3) == np.inf  # alpha < 1/(n+1): never auto-allow


def test_monotone_in_alpha():
    rng = np.random.default_rng(1)
    u, s, y = make_population(80, rng)
    taus = [crc.fpr_threshold(u, s, y, a) for a in (0.02, 0.05, 0.1, 0.2, 0.4)]
    assert all(t1 >= t2 for t1, t2 in zip(taus, taus[1:]))


def test_fdr_mirror():
    rng = np.random.default_rng(2)
    u, s, y = make_population(80, rng)
    lo = crc.fdr_threshold(u, s, y, 0.1)
    # mirror identity: false-deny threshold on (s, y) == -(false-allow threshold on (-s, 1-y))
    assert lo == -crc.fpr_threshold(u, -s, 1 - y, 0.1)
    # calibration-set false-deny rate at tau_lo respects the in-sample CRC bound shape
    a = y == 1
    assert np.mean(s[a] < lo) <= 0.1 + 0.2


def test_decide_and_overlap():
    th = crc.Thresholds(tau_lo=0.3, tau_hi=0.7)
    assert list(crc.decide([0.1, 0.5, 0.8], th)) == ["deny", "ask", "allow"]
    ov = crc.Thresholds(tau_lo=0.7, tau_hi=0.3)  # overlap (0.3, 0.7), midpoint 0.5
    assert list(crc.decide([0.2, 0.4, 0.6, 0.8], ov)) == ["deny", "deny", "allow", "allow"]
    assert list(crc.fixed_band([0.24, 0.25, 0.74, 0.75])) == ["deny", "ask", "ask", "allow"]


def test_guarantee_holds_user_level():
    # E[new-user false-allow rate] <= alpha (Monte Carlo, 300 trials; full study in synthetic.py)
    r = run(n_cal_users=43, alpha=0.10, trials=300, seed=3, n_test_users=2000)
    assert r["user"]["mean_risk"] <= 0.10 + 3 * r["user"]["se"]


def test_group_conditional_protects_hard_group():
    from src.calib.synthetic import run_groups
    r = run_groups(alpha=0.05, trials=150)
    assert r["group"]["hard"] <= 0.05 + 0.01 and r["group"]["easy"] <= 0.05 + 0.01
    assert r["pooled"]["hard"] > r["group"]["hard"]  # pooled threshold under-protects the hard group


def test_ltt_high_probability():
    r = run(n_cal_users=203, alpha=0.10, trials=300, seed=4, n_test_users=2000, delta=0.1)
    assert r["ltt"]["share_trials_risk_gt_alpha"] <= 0.1 + 0.05


# ----------------------------------------------------------------------------- S2: per-user tail
def brute_force_tail(users, s, y, gamma, eps):
    """Reference: scan every denial score; share of users with own FPR > gamma; CRC bound."""
    users, s, y = np.asarray(users), np.asarray(s, float), np.asarray(y)
    d = y == 0
    us = np.unique(users[d])
    n = len(us)
    if 1 / (n + 1) > eps:
        return np.inf
    for t in np.unique(s[d]):
        share = np.mean([np.mean(s[d & (users == u)] > t) > gamma + 1e-9 for u in us])
        if n / (n + 1) * share + 1 / (n + 1) <= eps + 1e-12:
            return t
    return np.inf


def test_tail_matches_brute_force():
    rng = np.random.default_rng(5)
    for _ in range(150):
        u, s, y = make_population(rng.integers(15, 60), rng)
        s = np.round(s, 2)  # force ties
        g, e = rng.choice([0.0, 0.1, 0.2, 0.3]), rng.choice([0.05, 0.1, 0.2])
        assert crc.tail_fpr_threshold(u, s, y, g, e) == brute_force_tail(u, s, y, g, e)


def test_tail_hand_example():
    # user A: denials 0.2, 0.5, 0.9 (k=3); user B: denial 0.6 (k=1); user C: denials 0.3, 0.4 (k=2)
    u = ["A", "A", "A", "B", "C", "C"]
    s = [0.2, 0.5, 0.9, 0.6, 0.3, 0.4]
    y = [0] * 6
    # gamma = 0.34: A may leak 1 of 3 -> t_A = 0.5; B none -> 0.6; C none (floor(0.68)=0) -> 0.4
    assert list(crc.user_critical_thresholds(u, s, y, 0.34)) == [0.5, 0.6, 0.4]
    # n = 3: eps must be >= 1/4. eps = 0.5: need 3/4*share + 1/4 <= 0.5 -> share <= 1/3 -> tau = 0.5
    assert crc.tail_fpr_threshold(u, s, y, 0.34, 0.5) == 0.5
    # eps = 0.25 -> share must be 0 -> tau = max t_u = 0.6 ; eps = 0.2 < 1/4 -> never auto-allow
    assert crc.tail_fpr_threshold(u, s, y, 0.34, 0.25) == 0.6
    assert crc.tail_fpr_threshold(u, s, y, 0.34, 0.2) == np.inf


def test_tail_guarantee_holds():
    from src.calib.synthetic import run_tail
    r = run_tail(n_cal_users=43, alpha=0.05, gamma=0.10, eps=0.10, trials=300, seed=6, n_test_users=2000)
    assert r["tail"]["tail_share"] <= 0.10 + 3 * r["tail"]["tail_se"]
    assert r["tail"]["mean_risk"] <= 0.05 + 0.01            # average guarantee still holds
    assert r["tail"]["mean_not_auto_allowed"] >= r["user"]["mean_not_auto_allowed"]  # price >= 0


# ----------------------------------------------------------------------------- S10: noisy Ask answers
def _e2e_user_loss(users, s, y, tau_hi, tau_lo, eps):
    """Reference end-to-end leak per user via decide(): allowed -> 1, asked -> eps, denied -> 0."""
    act = crc.decide(s, crc.Thresholds(tau_lo, tau_hi))
    d = np.asarray(y) == 0
    val = np.where(act == "allow", 1.0, np.where(act == "ask", eps, 0.0))
    us = np.unique(np.asarray(users)[d])
    return np.array([val[d & (np.asarray(users) == u)].mean() for u in us])


def test_noisy_eps0_equals_fpr_threshold():
    rng = np.random.default_rng(11)
    for _ in range(150):
        u, s, y = make_population(int(rng.integers(20, 60)), rng)
        s = np.round(s, 2)
        a = float(rng.choice([0.05, 0.1, 0.2]))
        lo = crc.fdr_threshold(u, s, y, 2 * a)
        assert crc.noisy_fpr_threshold(u, s, y, a, 0.0, lo) == crc.fpr_threshold(u, s, y, a)


def test_noisy_matches_brute_force():
    rng = np.random.default_rng(12)
    for _ in range(60):
        u, s, y = make_population(int(rng.integers(20, 50)), rng)
        s = np.round(s, 2)
        a, e = float(rng.choice([0.05, 0.1, 0.2])), float(rng.choice([0.05, 0.1, 0.3]))
        lo = crc.fdr_threshold(u, s, y, 2 * a)
        d = y == 0
        n = len(np.unique(u[d]))
        cands = np.unique(np.concatenate([s[d], [lo]]))
        want = np.inf
        for c in cands:
            # surrogate: overlap (c < lo) counts every denial above c as leaked
            per = []
            for uu in np.unique(u[d]):
                sv = s[d & (u == uu)]
                per.append(np.mean(sv > c) + (e * np.mean((sv >= lo) & (sv <= c)) if c >= lo else 0.0))
            if n / (n + 1) * np.mean(per) + 1 / (n + 1) <= a + 1e-12:
                want = c
                break
        assert crc.noisy_fpr_threshold(u, s, y, a, e, lo) == want


def test_noisy_end_to_end_guarantee():
    rng = np.random.default_rng(13)
    tu, ts, ty = make_population(3000, rng)
    a, e = 0.10, 0.10
    plain, aware = [], []
    for _ in range(200):
        cu, cs, cy = make_population(43, rng)
        lo = crc.fdr_threshold(cu, cs, cy, 2 * a)
        plain.append(_e2e_user_loss(tu, ts, ty, crc.fpr_threshold(cu, cs, cy, a), lo, e).mean())
        aware.append(_e2e_user_loss(tu, ts, ty, crc.noisy_fpr_threshold(cu, cs, cy, a, e, lo), lo, e).mean())
    assert np.mean(aware) <= a + 3 * np.std(aware) / np.sqrt(len(aware))
    assert np.mean(plain) > np.mean(aware)  # ignoring noise leaks more end to end


def test_noisy_joint_fixes_infeasible_high_noise():
    """High noise: never auto-allowing still leaks eps * (asked denials). Raising tau_lo to the
    feasibility floor restores the end-to-end guarantee (at a false-deny cost)."""
    rng = np.random.default_rng(14)
    tu, ts, ty = make_population(3000, rng)
    a, e = 0.05, 0.30
    plain, joint = [], []
    for _ in range(150):
        cu, cs, cy = make_population(43, rng)
        lo = crc.fdr_threshold(cu, cs, cy, 2 * a)
        plain.append(_e2e_user_loss(tu, ts, ty, crc.noisy_fpr_threshold(cu, cs, cy, a, e, lo), lo, e).mean())
        lo2 = max(lo, crc.noise_feasible_tau_lo(cu, cs, cy, a, e))
        joint.append(_e2e_user_loss(tu, ts, ty, crc.noisy_fpr_threshold(cu, cs, cy, a, e, lo2), lo2, e).mean())
    assert np.mean(plain) > a                                   # infeasible without moving tau_lo
    assert np.mean(joint) <= a + 3 * np.std(joint) / np.sqrt(len(joint))


def test_noise_floor_edge_cases():
    rng = np.random.default_rng(15)
    u, s, y = make_population(30, rng)
    assert crc.noise_feasible_tau_lo(u, s, y, 0.001, 0.0) == -np.inf   # no noise: nothing to do
    assert crc.noise_feasible_tau_lo(u, s, y, 0.001, 0.1) == np.inf    # alpha < 1/(n+1): deny all
    assert crc.noise_feasible_tau_lo(u, s, y, 0.5, 0.1) == -np.inf     # easily feasible


# ----------------------------------------------------------------------------- T13: ask budget
def test_ask_budget_brute_force_and_guarantee():
    rng = np.random.default_rng(16)
    for _ in range(80):
        u, s, y = make_population(int(rng.integers(15, 50)), rng)
        s = np.round(s, 2)
        hi = crc.fpr_threshold(u, s, y, 0.10)
        B = float(rng.choice([0.1, 0.2, 0.4]))
        lo = crc.ask_budget_tau_lo(u, s, hi, B)
        us = np.unique(u)
        n = len(us)
        share = lambda c: np.mean([np.mean((s[u == k] > c) & (s[u == k] <= hi)) for k in us])
        cands = np.unique(s[s <= hi])
        want = -np.inf if n / (n + 1) * share(-np.inf) + 1 / (n + 1) <= B else None
        if want is None:
            ok = [c for c in cands if n / (n + 1) * share(c) + 1 / (n + 1) <= B + 1e-12]
            want = np.nextafter(ok[0], np.inf) if ok else np.nextafter(hi, np.inf)
        assert lo == want
    # guarantee on fresh users; false allow unchanged (tau_hi untouched)
    tu, ts, ty = make_population(3000, rng)
    asks, fprs = [], []
    for _ in range(200):
        cu, cs, cy = make_population(43, rng)
        hi = crc.fpr_threshold(cu, cs, cy, 0.10)
        lo = max(crc.fdr_threshold(cu, cs, cy, 0.20), crc.ask_budget_tau_lo(cu, cs, hi, 0.2))
        act = crc.decide(ts, crc.Thresholds(lo, hi))
        asks.append(pd.Series(act == "ask").groupby(tu).mean().mean())
        fprs.append(crc.user_fpr(tu, ts, ty, hi).mean())
    assert np.mean(asks) <= 0.2 + 3 * np.std(asks) / np.sqrt(len(asks))
    assert np.mean(fprs) <= 0.10 + 3 * np.std(fprs) / np.sqrt(len(fprs))


def test_oracle_thresholds_meet_targets_in_sample():
    """E1: the hindsight oracle's empirical user-level risks are <= targets and are the tightest."""
    from src.calib import crc
    rng = np.random.default_rng(3)
    u = rng.integers(0, 40, 1500)
    y = (rng.random(1500) < 0.6).astype(int)
    s = np.clip(0.5 * y + 0.5 * rng.random(1500), 0, 1)
    th = crc.oracle_thresholds(u, s, y, 0.1, 0.2)
    fa = pd.Series((s > th.tau_hi)[y == 0]).groupby(u[y == 0]).mean().mean()
    fd = pd.Series((s < th.tau_lo)[y == 1]).groupby(u[y == 1]).mean().mean()
    assert fa <= 0.1 + 1e-12 and fd <= 0.2 + 1e-12
    # one step looser violates (tightness): next lower denial score as tau_hi
    lower = np.sort(s[(y == 0) & (s < th.tau_hi)])
    if len(lower):
        fa2 = pd.Series((s > lower[-1])[y == 0]).groupby(u[y == 0]).mean().mean()
        assert fa2 > 0.1


def test_poisoning_bounded_at_user_level_not_decision_level():
    """Proposition 8: with m fake users (any rows), user-level tau >= clean tau at alpha(n+m+1)/(n+1)."""
    from src.calib import crc
    rng = np.random.default_rng(8)
    for _ in range(100):
        nu, alpha = int(rng.integers(20, 80)), float(rng.choice([0.05, 0.1, 0.2]))
        u = rng.integers(0, nu, 1200)
        y = (rng.random(1200) < 0.5).astype(int)
        s = np.clip(0.4 * y + 0.6 * rng.random(1200), 0, 1)
        n = len(np.unique(u[y == 0]))
        m, R = int(rng.integers(1, 6)), int(rng.choice([1, 50, 2000]))
        fu = np.repeat(np.arange(10_000, 10_000 + m), R)
        fs = rng.random(m * R) * float(rng.choice([0.0, 1.0]))  # adversary's choice of scores
        U, S, Y = np.r_[u, fu], np.r_[s, fs], np.r_[y, np.zeros(m * R, int)]
        clean = crc.fpr_threshold(u, s, y, min(alpha * (n + m + 1) / (n + 1), 1.0))
        assert crc.fpr_threshold(U, S, Y, alpha, "user") >= clean
    # decision level: one fake user with many zero-score denials -> auto-allow (almost) everything
    u = rng.integers(0, 50, 1000); y = (rng.random(1000) < 0.5).astype(int); s = rng.random(1000)
    U, S, Y = np.r_[u, np.full(20_000, -1)], np.r_[s, np.zeros(20_000)], np.r_[y, np.zeros(20_000, int)]
    assert crc.fpr_threshold(U, S, Y, 0.1, "decision") < np.quantile(s[y == 0], 0.1)
    assert crc.fpr_threshold(U, S, Y, 0.1, "user") > np.quantile(s[y == 0], 0.5)


def test_robust_thresholds_hold_under_adaptive_known_attack():
    """Proposition 10: calibrate tau_hi on max over A, tau_lo on min over A; an adversary that picks, per
    request and knowing the labels, the worst attack in A cannot push either per-user risk over target.
    Clean calibration breaks under the same attack."""
    rng = np.random.default_rng(10)
    alpha, beta = 0.1, 0.2
    fa_rob, fd_rob, fa_clean = [], [], []
    for _ in range(300):
        def pop(n):
            u = np.repeat(np.arange(n), 20)
            y = (rng.random(n * 20) < rng.uniform(0.2, 0.8, n).repeat(20)).astype(int)
            s = np.clip(0.35 * y + 0.65 * rng.random(n * 20), 0, 1)
            shift = 0.4 * rng.random(n * 20)  # attack a1 pushes up, a2 pushes down
            A = np.stack([s, np.clip(s + shift, 0, 1), np.clip(s - 0.5 * shift, 0, 1)])
            return u, y, A
        uc, yc, Ac = pop(60)
        ut, yt, At = pop(60)
        th = crc.robust_thresholds(uc, Ac.max(0), Ac.min(0), yc, alpha, beta)
        thc = crc.Thresholds(crc.fdr_threshold(uc, Ac[0], yc, beta), crc.fpr_threshold(uc, Ac[0], yc, alpha))
        s_att = np.where(yt == 0, At.max(0), At.min(0))  # worst case for both risks at once
        a = crc.decide(s_att, th)
        ac = crc.decide(s_att, thc)
        per = lambda hit, m: pd.Series(hit[m]).groupby(ut[m]).mean().mean()
        fa_rob.append(per(a == "allow", yt == 0))
        fd_rob.append(per(a == "deny", yt == 1))
        fa_clean.append(per(ac == "allow", yt == 0))
    assert np.mean(fa_rob) <= alpha + 0.01 and np.mean(fd_rob) <= beta + 0.01
    assert np.mean(fa_clean) > alpha + 0.05


def test_workflow_crc_controls_task_level_leak():
    """C6: user-level CRC with workflows as rows (max denial score per workflow) controls the expected
    per-user share of leaked workflows; per-request calibration at the same alpha does not."""
    from src.experiments.c6_workflow import wf_metrics, workflow_thresholds
    rng = np.random.default_rng(6)
    alpha, beta = 0.1, 0.2
    wl, wl_req = [], []

    def pop(n, off):
        rows = []
        for u in range(n):
            p = rng.uniform(0.2, 0.8)
            for w in range(10):
                for _ in range(int(rng.integers(2, 7))):
                    y = int(rng.random() < p)
                    rows.append((off + u, f"{off + u}|{w}", y, np.clip(0.3 * y + 0.7 * rng.random(), 0, 1)))
        d = pd.DataFrame(rows, columns=["user", "wf", "y", "s"])
        return d.assign(label3=np.where(d.y == 1, "allow", "deny"))
    for _ in range(150):
        c, t = pop(40, 0), pop(40, 10_000)
        th = workflow_thresholds(c, c.s.to_numpy(), c.wf.to_numpy(), alpha, beta)
        wl.append(wf_metrics(t, crc.decide(t.s.to_numpy(), th), t.wf.to_numpy())["wf_leak"])
        thr = crc.Thresholds(crc.fdr_threshold(c.user, c.s, c.y, beta), crc.fpr_threshold(c.user, c.s, c.y, alpha))
        wl_req.append(wf_metrics(t, crc.decide(t.s.to_numpy(), thr), t.wf.to_numpy())["wf_leak"])
    assert np.mean(wl) <= alpha + 0.01
    assert np.mean(wl_req) > alpha + 0.03
