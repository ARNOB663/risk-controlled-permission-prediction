"""Experiment protocol (T5): one function that runs any scorer through the frozen splits.

For each (seed, fold):
  1. train users: all rows.  cal and test users: treated identically -- the first HIST_FRAC of
     each user's questionnaire (by `order`) is revealed as history, the rest are targets.
  2. scorer.fit(train rows + history rows of cal/test users); scorer.predict(target rows)
     -> score in [0, 1] = P(allow).
  3. Thresholds are fitted on cal targets (binary rows), applied to test targets.
  4. Every decision rule is evaluated on the same test targets.

Rules (A PRIORI, fixed 2026-11-25):
  fixed_band       NCF-CG nearest-anchor rule (0.25 / 0.75)
  conf_cutoff      NCF-CG / Iqbal style: symmetric |s - 0.5| >= c, c chosen on cal users to
                   maximise accuracy subject to coverage >= 30%; others ask
  crc_decision     naive decision-level CRC (alpha, beta)
  crc_user         user-level CRC, pooled (ours)
  crc_user_group   user-level CRC per a-priori group (ours, group-conditional)
  ltt_user         user-level LTT, delta = 0.1 (upper side only; lower side = crc_user)
  crc_user_matchband  user-level CRC with beta = the fixed band's per-user false-deny rate
                   measured on calibration users (added after the pilot showed the band buys
                   low Ask rates with ~30% false denies on D4): compares Ask at equal false deny
  crc_user_tail    S2 (added 2026-11-26, parameters fixed before any S2 result): crc_user PLUS
                   P(new user's own FPR > GAMMA_MULT * alpha) <= TAIL_EPS; tau_hi = max of the two,
                   so both guarantees hold at once
  S4 baselines (added 2026-11-26, src/calib/baselines.py; all decision-level):
  sgr              selective classification with guaranteed risk, r* = alpha, delta = 0.1
  chow_isotonic    isotonic-calibrated P(allow) + Chow rule: allow iff P(deny) <= alpha,
                   deny iff P(allow) <= beta
  conformal_sets   KnowNo-style LAC prediction sets, miscoverage alpha; ask unless one label
  mondrian_sets    label-conditional conformal sets (alpha on denials, beta on allows)
beta = 2 * alpha (false deny is less harmful than false allow).
Every rule also reports tail_share = share of test users whose own FPR > GAMMA_MULT * alpha.
"""
from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np
import pandas as pd

from src.calib import baselines, crc
from src.eval.metrics import evaluate

HIST_FRAC = 0.25
GAMMA_MULT, TAIL_EPS = 2.0, 0.10  # S2, pre-registered
RULES = ["fixed_band", "conf_cutoff", "crc_decision", "crc_user", "crc_user_group", "ltt_user",
         "crc_user_matchband", "crc_user_tail", "sgr", "chow_isotonic", "conformal_sets", "mondrian_sets"]


def load(name: str):
    dec = pd.read_parquet(f"data/processed/{name}_decisions.parquet")
    users = pd.read_parquet(f"data/processed/{name}_users.parquet")
    if name == "wu_iqbal":
        dec = dec[dec.in_181].copy()
    splits = pd.read_parquet(f"data/splits/{name}_user_splits.parquet")
    return dec.reset_index(drop=True), users, splits


def history_mask(df: pd.DataFrame, frac: float = HIST_FRAC) -> np.ndarray:
    """True for rows in the first `frac` of each user's questionnaire units (by `order`)."""
    rank = df.groupby("user")["order"].rank(method="dense")
    n_units = df.groupby("user")["order"].transform("nunique")
    k = np.floor(frac * n_units).astype(int)
    return (rank <= k).to_numpy()


def conf_cutoff(s_cal, y_cal, min_cov: float = 0.30) -> float:
    conf = np.abs(s_cal - 0.5)
    best_c, best_acc = 0.0, -1.0
    for c in np.unique(conf):
        keep = conf >= c
        if keep.mean() < min_cov:
            break
        acc = ((s_cal[keep] > 0.5) == (y_cal[keep] == 1)).mean()
        if acc > best_acc:
            best_c, best_acc = c, acc
    return best_c


def apply_rules(cal: pd.DataFrame, s_cal: np.ndarray, test: pd.DataFrame, s_test: np.ndarray,
                alpha: float) -> dict:
    beta = 2 * alpha
    cb = cal.label3.isin(["allow", "deny"]).to_numpy()
    cu, cs, cy = cal.user.to_numpy()[cb], s_cal[cb], cal.y.to_numpy()[cb]
    acts = {"fixed_band": crc.fixed_band(s_test)}
    c = conf_cutoff(cs, cy)
    a = np.where(s_test > 0.5, "allow", "deny").astype(object)
    a[np.abs(s_test - 0.5) < c] = "ask"
    acts["conf_cutoff"] = a
    th = {}
    for level in ("decision", "user"):
        th[level] = crc.Thresholds(crc.fdr_threshold(cu, cs, cy, beta, level),
                                   crc.fpr_threshold(cu, cs, cy, alpha, level))
    acts["crc_decision"] = crc.decide(s_test, th["decision"])
    acts["crc_user"] = crc.decide(s_test, th["user"])
    # group-conditional
    gcal = cal.group.to_numpy()[cb]
    ga = np.full(len(test), "ask", dtype=object)
    for g in pd.unique(test.group):
        m, mt = gcal == g, test.group.to_numpy() == g
        tg = crc.Thresholds(crc.fdr_threshold(cu[m], cs[m], cy[m], beta, "user"),
                            crc.fpr_threshold(cu[m], cs[m], cy[m], alpha, "user"))
        ga[mt] = crc.decide(s_test[mt], tg)
    acts["crc_user_group"] = ga
    acts["ltt_user"] = crc.decide(s_test, crc.Thresholds(th["user"].tau_lo,
                                                          crc.ltt_fpr_threshold(cu, cs, cy, alpha, 0.1)))
    # matched comparison: beta = the fixed band's own per-user false-deny rate on CAL users
    band_cal = crc.fixed_band(cs)
    allow_c = cy == 1
    beta_band = float(pd.Series((band_cal == "deny")[allow_c]).groupby(cu[allow_c]).mean().mean())
    acts["crc_user_matchband"] = crc.decide(s_test, crc.Thresholds(
        crc.fdr_threshold(cu, cs, cy, beta_band, "user"), th["user"].tau_hi))
    tau_tail = crc.tail_fpr_threshold(cu, cs, cy, GAMMA_MULT * alpha, TAIL_EPS)
    acts["crc_user_tail"] = crc.decide(s_test, crc.Thresholds(th["user"].tau_lo,
                                                               max(th["user"].tau_hi, tau_tail)))
    acts["sgr"] = baselines.sgr(cs, cy, s_test, alpha, 0.1)
    acts["chow_isotonic"] = baselines.chow_isotonic(cs, cy, s_test, alpha, beta)
    acts["conformal_sets"] = baselines.conformal_sets(cs, cy, s_test, alpha)
    acts["mondrian_sets"] = baselines.mondrian_sets(cs, cy, s_test, alpha, beta)
    # E1: hindsight oracle fitted on the TEST users' own labels (not a deployable rule)
    tb = test.label3.isin(["allow", "deny"]).to_numpy()
    acts["_oracle_test"] = crc.decide(s_test, crc.oracle_thresholds(
        test.user.to_numpy()[tb], s_test[tb], test.y.to_numpy()[tb], alpha, beta))
    extra = {"tau_hi_user": th["user"].tau_hi, "tau_hi_tail": tau_tail, "tau_lo_user": th["user"].tau_lo,
             "tau_hi_decision": th["decision"].tau_hi, "conf_c": c, "beta_band": beta_band}
    # S1 diagnostic: covariance between a user's #denials k_u and their false-allow rate L_u at the
    # NAIVE threshold, on calibration users (knowable before deployment) and on test users.
    # Theory: R_user = R_dec - Cov(k, L) / E[k]; Cov < 0 -> naive leaks, Cov > 0 -> naive over-asks.
    for tag, (uu, ss, yy) in {"cal": (cu, cs, cy),
                              "test": (test.user.to_numpy()[test.label3.isin(["allow", "deny"]).to_numpy()],
                                       s_test[test.label3.isin(["allow", "deny"]).to_numpy()],
                                       test.y.to_numpy()[test.label3.isin(["allow", "deny"]).to_numpy()])}.items():
        d = yy == 0
        if d.sum() == 0:
            continue
        per = pd.DataFrame({"u": uu[d], "hit": (ss[d] > th["decision"].tau_hi).astype(float)}).groupby("u").hit
        k, L = per.size().to_numpy(float), per.mean().to_numpy()
        extra[f"cov_kL_{tag}"] = float(np.cov(k, L, bias=True)[0, 1]) if len(k) > 1 else np.nan
        extra[f"mean_k_{tag}"] = float(k.mean())
        extra[f"R_user_naive_{tag}"] = float(L.mean())
        extra[f"R_dec_naive_{tag}"] = float((k * L).sum() / k.sum())
    return acts, extra


def run(name: str, make_scorer: Callable, scorer_name: str, alphas=(0.05, 0.10, 0.15),
        seeds=range(5), folds=range(5), verbose=True, extra_rules: Callable | None = None,
        per_user: bool = False, hist_mask: np.ndarray | None = None, target_mask: np.ndarray | None = None):
    """extra_rules(cal, s_cal, test, s_test, alpha) -> list of dicts with keys rule, act, gamma, optional
    eval_group (array over test rows; per-group metrics are then computed by it instead of the item
    group) and any parameters to record. Used for sweeps (S2, S3) without touching RULES.
    per_user=True (S7) also returns per-user counts for every standard rule (see per_user_counts):
    -> (results, per_user_table).
    hist_mask / target_mask (T10): override which rows are revealed history (for EVERY user, so the
    scorer trains under the same reveal rule it is evaluated with) and restrict evaluation targets
    (e.g. a common target set across history lengths). Arrays over load(name)'s rows."""
    dec, users, splits = load(name)
    hist = history_mask(dec) if hist_mask is None else np.asarray(hist_mask, bool)
    assert len(hist) == len(dec)
    dec = dec.assign(is_hist=hist)  # passed to scorers as `is_hist`
    tmask = ~hist if target_mask is None else np.asarray(target_mask, bool)
    assert not (tmask & hist).any(), "a target row is also history"
    rows, pu = [], []
    for seed in seeds:
        for fold in folds:
            t0 = time.time()
            sp = splits[(splits.seed == seed) & (splits.fold == fold)].set_index("user").role
            role = dec.user.map(sp).to_numpy()
            assert not pd.isna(role).any(), "user without a role"
            tr = role == "train"
            ev = ~tr
            fit_rows = tr | (ev & hist)
            tgt = ev & ~hist & tmask
            # leakage guards
            assert not (fit_rows & tgt).any()
            assert set(dec.user[role == "cal"]).isdisjoint(set(dec.user[role == "test"]))
            scorer = make_scorer()
            scorer.fit(dec[fit_rows], users)
            s = np.clip(np.asarray(scorer.predict(dec[tgt]), float), 0, 1)
            tdf = dec[tgt].reset_index(drop=True)
            rt = role[tgt]
            cal, test = tdf[rt == "cal"], tdf[rt == "test"]
            s_cal, s_test = s[rt == "cal"], s[rt == "test"]
            for alpha in alphas:
                acts, extra = apply_rules(cal, s_cal, test, s_test, alpha)
                for rule, act in acts.items():
                    r = dict(dataset=name, scorer=scorer_name, seed=seed, fold=fold, alpha=alpha, rule=rule)
                    r.update(extra)
                    r.update(evaluate(test, act, gamma=GAMMA_MULT * alpha))
                    rows.append(r)
                    if per_user:
                        pu.append(per_user_counts(test, act).assign(
                            dataset=name, scorer=scorer_name, seed=seed, fold=fold, alpha=alpha, rule=rule))
                if extra_rules is not None:
                    for e in extra_rules(cal, s_cal, test, s_test, alpha):
                        e = dict(e)
                        act, gamma = e.pop("act"), e.pop("gamma")
                        eg = e.pop("eval_group", None)  # optional: per-group metrics by this grouping
                        en = e.pop("eps_noise", None)   # optional (S10): noisy answers to Ask prompts
                        r = dict(dataset=name, scorer=scorer_name, seed=seed, fold=fold, alpha=alpha,
                                 gamma=gamma, eps_noise=en, **e)
                        r.update(evaluate(test if eg is None else test.assign(group=eg), act, gamma=gamma,
                                          eps_noise=en))
                        rows.append(r)
                        if per_user and "rule" in e:
                            pu.append(per_user_counts(test, act).assign(
                                dataset=name, scorer=scorer_name, seed=seed, fold=fold, alpha=alpha, rule=e["rule"]))
            # threshold-free scorer quality on test targets (binary rows)
            b = test.label3.isin(["allow", "deny"]).to_numpy()
            rows.append(dict(dataset=name, scorer=scorer_name, seed=seed, fold=fold, alpha=np.nan,
                             rule="_quality", auroc=_auroc(test.y.to_numpy()[b], s_test[b]),
                             acc05=float(((s_test[b] > 0.5) == (test.y.to_numpy()[b] == 1)).mean())))
            if verbose:
                print(f"  {name} {scorer_name} seed={seed} fold={fold} ({time.time() - t0:.1f}s)")
    if per_user:
        return pd.DataFrame(rows), pd.concat(pu, ignore_index=True)
    return pd.DataFrame(rows)


def per_user_counts(test: pd.DataFrame, act) -> pd.DataFrame:
    """One row per test user: k_deny, fa (auto-allowed denials), k_allow, fd (auto-denied allows),
    n_bin (binary rows), ask_bin (asks on binary rows), ask_deny / ask_allow (asks by true label).
    Every per-user rate can be rebuilt from these."""
    act = np.asarray(act, dtype=object)
    lab = test.label3.to_numpy()
    deny, allow = lab == "deny", lab == "allow"
    d = pd.DataFrame({"user": test.user.to_numpy(), "k_deny": deny, "fa": deny & (act == "allow"),
                      "k_allow": allow, "fd": allow & (act == "deny"), "n_bin": deny | allow,
                      "ask_bin": (deny | allow) & (act == "ask"),
                      "ask_deny": deny & (act == "ask"), "ask_allow": allow & (act == "ask")})
    return d.groupby("user", sort=False).sum().astype(np.int32).reset_index()


def _auroc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else math.nan


def summarize(res: pd.DataFrame, cols=("fpr_user", "fpr_pooled", "ask_rate", "fdr_user", "acc_ncfcg")) -> pd.DataFrame:
    r = res[res.rule != "_quality"]
    g = r.groupby(["dataset", "scorer", "alpha", "rule"])
    out = g[list(cols)].mean()
    out["fpr_user>alpha"] = g.apply(lambda d: float((d.fpr_user > d.alpha).mean()))
    return out.round(4)
