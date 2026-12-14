"""Synthetic validity study for the calibration layer (T4).

    python -m src.calib.synthetic            # 1,000 trials per setting -> results/calib_synthetic/

Population model (made to look like D1: heterogeneous users, bimodal deny rates, scorer
quality that varies by user, users with many decisions who are easy to predict):
    deny propensity   p_u ~ 0.5*Beta(0.6, 4) + 0.5*Beta(4, 0.6)      (bimodal)
    #decisions        n_u ~ 5 + Poisson(lam_u), lam_u larger for "easy" users
    label             y = 1 (allow) w.p. 1 - p_u
    score             s = sigmoid( q_u * (2y - 1) + b_u + noise ),  q_u ~ scorer quality
                      `heavy` sets how quality relates to #decisions: heavy users easier
                      ('easy'), harder ('hard'; NCF-CG reports this on D1), or unrelated ('none')
The quantity checked is the expected false-allow rate of a NEW user, E[L_{n+1}(tau_hi)],
estimated per trial by averaging L_u(tau_hi) over a large fresh test population.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.calib import crc


def make_population(n_users: int, rng, heavy: str = "easy"):
    """heavy = 'easy' | 'hard' | 'none': how scorer quality relates to a user's #decisions."""
    mix = rng.random(n_users) < 0.5
    p = np.where(mix, rng.beta(0.6, 4, n_users), rng.beta(4, 0.6, n_users))
    heavy_user = rng.random(n_users) < 0.4
    n = 5 + rng.poisson(np.where(heavy_user, 60, 15))
    good = {"easy": heavy_user, "hard": ~heavy_user, "none": rng.random(n_users) < 0.4}[heavy]
    q = np.where(good, 3.0, 1.0) * rng.uniform(0.7, 1.3, n_users)
    b = rng.normal(0, 0.8, n_users)  # per-user miscalibration of the scorer
    users = np.repeat(np.arange(n_users), n)
    y = (rng.random(users.size) > p[users]).astype(int)
    s = 1 / (1 + np.exp(-(q[users] * (2 * y - 1) + b[users] + rng.normal(0, 1, users.size))))
    return users, s, y


def run(n_cal_users=43, alpha=0.05, trials=1000, seed=0, n_test_users=4000, delta=0.1, heavy="easy"):
    rng = np.random.default_rng(seed)
    tu, ts, ty = make_population(n_test_users, rng, heavy)
    res = {k: [] for k in ["user", "decision", "ltt"]}
    asks = {k: [] for k in res}
    for _ in range(trials):
        cu, cs, cy = make_population(n_cal_users, rng, heavy)
        taus = {"user": crc.fpr_threshold(cu, cs, cy, alpha, "user"),
                "decision": crc.fpr_threshold(cu, cs, cy, alpha, "decision"),
                "ltt": crc.ltt_fpr_threshold(cu, cs, cy, alpha, delta)}
        for k, t in taus.items():
            r = crc.user_fpr(tu, ts, ty, t)  # per new user, users with >= 1 denial
            res[k].append(float(r.mean()))
            asks[k].append(float((ts <= t).mean()))  # share not auto-allowed (upper side only)
    out = {}
    for k in res:
        r = np.array(res[k])
        out[k] = {"mean_risk": float(r.mean()), "se": float(r.std(ddof=1) / np.sqrt(len(r))),
                  "share_trials_risk_gt_alpha": float((r > alpha).mean()),
                  "mean_not_auto_allowed": float(np.mean(asks[k]))}
    return out


def make_grouped(n_users: int, rng, hard_shift: float = 2.0):
    """Two groups per user: in group 'hard' the scorer is pushed towards allow on denials
    (s shifted up by hard_shift on the logit scale), so a pooled threshold under-protects it."""
    u, s, y = make_population(n_users, rng, "none")
    g = np.where(rng.random(u.size) < 0.3, "hard", "easy")
    logit = np.log(s / (1 - s)) + np.where((g == "hard") & (y == 0), hard_shift, 0.0)
    return u, 1 / (1 + np.exp(-logit)), y, g


def run_groups(n_cal_users=203, alpha=0.05, trials=300, seed=7, n_test_users=4000):
    rng = np.random.default_rng(seed)
    tu, ts, ty, tg = make_grouped(n_test_users, rng)
    out = {"pooled": {"easy": [], "hard": []}, "group": {"easy": [], "hard": []}}
    for _ in range(trials):
        cu, cs, cy, cg = make_grouped(n_cal_users, rng)
        th = crc.calibrate(cu, cs, cy, alpha, alpha, "user", groups=cg)
        for grp in ("easy", "hard"):
            m = tg == grp
            out["pooled"][grp].append(crc.user_fpr(tu[m], ts[m], ty[m], th[None].tau_hi).mean())
            out["group"][grp].append(crc.user_fpr(tu[m], ts[m], ty[m], th[grp].tau_hi).mean())
    return {k: {g: float(np.mean(v)) for g, v in d.items()} for k, d in out.items()}


def run_tail(n_cal_users=43, alpha=0.05, gamma=0.10, eps=0.10, trials=1000, seed=11,
             n_test_users=4000, heavy="easy"):
    """S2 check: share of NEW users whose own false-allow rate exceeds gamma, under the average-risk
    threshold (crc_user) and under the combined rule max(crc_user, tail). Target for the tail
    rule: P(L_new > gamma) <= eps, i.e. the mean over trials of the test tail share <= eps."""
    rng = np.random.default_rng(seed)
    tu, ts, ty = make_population(n_test_users, rng, heavy)
    rec = {k: {"tail": [], "mean": [], "not_auto": []} for k in ("user", "tail")}
    for _ in range(trials):
        cu, cs, cy = make_population(n_cal_users, rng, heavy)
        t_user = crc.fpr_threshold(cu, cs, cy, alpha, "user")
        t_tail = max(t_user, crc.tail_fpr_threshold(cu, cs, cy, gamma, eps))
        for k, t in (("user", t_user), ("tail", t_tail)):
            L = crc.user_fpr(tu, ts, ty, t)
            rec[k]["tail"].append(float((L > gamma + 1e-9).mean()))
            rec[k]["mean"].append(float(L.mean()))
            rec[k]["not_auto"].append(float((ts <= t).mean()))
    out = {}
    for k, d in rec.items():
        tl = np.array(d["tail"])
        out[k] = {"tail_share": float(tl.mean()), "tail_se": float(tl.std(ddof=1) / np.sqrt(len(tl))),
                  "mean_risk": float(np.mean(d["mean"])), "mean_not_auto_allowed": float(np.mean(d["not_auto"]))}
    return out


def main():
    outdir = Path("results/calib_synthetic")
    outdir.mkdir(parents=True, exist_ok=True)
    results = {}
    for heavy in ("easy", "hard", "none"):
      for n_cal in (43, 72, 203):
        for alpha in (0.05, 0.10):
            key = f"heavy={heavy},ncal={n_cal},alpha={alpha}"
            results[key] = run(n_cal, alpha, trials=1000, seed=n_cal, heavy=heavy)
            r = results[key]
            print(key, {k: (round(v["mean_risk"], 4), round(v["share_trials_risk_gt_alpha"], 3)) for k, v in r.items()})
    (outdir / "validity.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    groups = {f"alpha={a}": run_groups(alpha=a, trials=1000) for a in (0.05, 0.10)}
    print("group-conditional:", groups)
    (outdir / "groups.json").write_text(json.dumps(groups, indent=2), encoding="utf-8")
    tail = {}
    for heavy in ("easy", "hard", "none"):
        for n_cal in (43, 203):
            for alpha in (0.05, 0.10):
                key = f"heavy={heavy},ncal={n_cal},alpha={alpha},gamma={2 * alpha},eps=0.1"
                tail[key] = run_tail(n_cal, alpha, 2 * alpha, 0.10, trials=1000, seed=n_cal, heavy=heavy)
                print("tail", key, {k: (round(v["tail_share"], 3), round(v["mean_not_auto_allowed"], 3))
                                    for k, v in tail[key].items()})
    (outdir / "tail.json").write_text(json.dumps(tail, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
