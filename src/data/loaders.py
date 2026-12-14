"""Loaders for all datasets into the standard schema (see schema.py).

    python -m src.data.loaders          # builds data/processed/<dataset>_{decisions,users}.parquet

Label rules (fixed 2026-11-25, before any modelling; see docs/04_extra_datasets.md):
    wu_iqbal    always -> allow, never -> deny, "ask me next time" (yes or no) -> ask
    cider       Yes -> allow, No -> deny (no ask option)
    llm_health  1-2 (unacceptable) -> deny, 3 (Neutral) -> ask, 4-5 (acceptable) -> allow
    llm_chatbot 0-40 -> deny, 41-59 -> ask, 60-100 -> allow

Groups (coarse, defined a priori from item metadata, not from labels):
    wu_iqbal    unnecessary (planted data type) | sensitive (GDPR special category or
                financial/government identifier, keyword list below) | other
    cider       data_recipient_type: close_network | professional_or_role_based_network | public_network
    llm_health  information type: basic | lifestyle | medical | mental_health
    llm_chatbot identifiable (not anonymized AND PII not removed) | other
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import build_decisions
from src.data.schema import DEC_COLS, check

RAW = Path("data/raw")
OUT = Path("data/processed")


def _parse(v):
    if isinstance(v, (dict, list)):
        return v
    if not isinstance(v, str) or not v.strip():
        return {}
    try:
        return json.loads(v)
    except Exception:
        pass
    try:
        return ast.literal_eval(v)
    except Exception:
        # some PrivacySIM profile fields contain bare `nan`; only used for free-text profiles
        return ast.literal_eval(re.sub(r"\bnan\b", "None", v))


def _as_text(obj) -> str:
    obj = _parse(obj) if isinstance(obj, str) else obj
    if isinstance(obj, dict):
        return " ".join(f"{k.strip()} -> {v}." for k, v in obj.items() if v is not None and str(v) != "nan")
    return "" if obj is None or (isinstance(obj, float) and np.isnan(obj)) else str(obj)


def _finish(dec: pd.DataFrame, users: pd.DataFrame, name: str):
    extra = [c for c in dec.columns if c not in DEC_COLS]
    dec = dec[DEC_COLS + extra].reset_index(drop=True)
    check(dec, users, name)
    return dec, users


# --------------------------------------------------------------------------- D1
# A-priori sensitive data types: GDPR Art. 9 special categories (health, biometrics,
# religion, politics, sexual life) + financial / government identifiers + home video.
SENSITIVE_RE = re.compile(
    r"ssn|social security|passport|driver|license number|id card|account number|routing|"
    r"credit card|debit card|card details|bank|credit history|income|salary|tax|"
    r"medical|diagnos|prescription|medication|health record|disease|pregnan|mental|"
    r"biometric|fingerprint|face id|religio|political|sexual|"
    r"video recording|password", re.I)


def load_wu_iqbal(raw: Path = RAW / "wu_iqbal"):
    d, u = build_decisions.build(raw)
    lab = d.label4.map({"always": "allow", "never": "deny", "ask_yes": "ask", "ask_no": "ask"})
    group = np.where(d.unnecessary, "unnecessary",
                     np.where(d.dtype.str.contains(SENSITIVE_RE), "sensitive", "other"))
    dec = pd.DataFrame(dict(
        dataset="wu_iqbal", user="wu:" + d.user, item="q" + d.qid.astype(str) + "|" + d.tool + "|" + d.dtype,
        y=d.y, label3=lab, raw=d.label4,
        text=("User request: \"" + d["query"] + "\" To do this, the AI assistant wants to access '"
              + d.dtype + "' from the '" + d.tool + "' app."),
        group=group, order=d.q_order,
        # dataset-specific
        qid=d.qid, domain=d.domain, tool=d.tool, dtype=d.dtype, unnecessary=d.unnecessary,
        label4=d.label4, in_benchmark=d.in_benchmark, in_181=d.in_181, valid=d.valid, bench_role=d.bench_role,
    ))
    users = pd.DataFrame(dict(
        dataset="wu_iqbal", user="wu:" + u.user,
        profile_text=("Privacy concerns about AI tools: " + u.privacy_details.fillna("") +
                      " | Privacy importance (1-5): " + u.privacy_importance +
                      " | Trust in AI tools (1-5): " + u.ai_trust +
                      " | Domains of concern: " + u.concern_domain.str.replace("|", ", ")),
        in_181=u.in_181, valid=u.valid, privacy_importance=u.privacy_importance, ai_trust=u.ai_trust,
    ))
    return _finish(dec, users, "wu_iqbal")


# --------------------------------------------------------------------------- D2
def load_cider(raw: Path = RAW / "cider"):
    sc = {}
    with open(raw / "scenarios.jsonl", encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            sc[s["scenario_id"]] = s
    rows, urows = [], []
    with open(raw / "user_ratings.jsonl", encoding="utf-8") as f:
        ur = [json.loads(line) for line in f]
    for u in ur:
        uid = "cider:" + u["Participant_ID"]
        role, cond = u["Role"], u["Condition"]
        urows.append(dict(
            dataset="cider", user=uid, role=role, condition=cond,
            need_for_privacy=u.get("Need_for_Privacy"), ai_attitude=u.get("AI_attitude"),
            profile_text=(f"Need-for-privacy score: {u.get('Need_for_Privacy')} | AI attitude score: "
                          f"{u.get('AI_attitude')} | AI use (1-5): {u.get('AI_use')} | Age: {u.get('Age')} | "
                          f"Sex: {u.get('Sex')} | Education (1-4): {u.get('education_level')}"),
        ))
        for k in range(10):
            sid = u.get(f"s{k}_id")
            if not sid:
                continue
            s = sc[sid]
            for g in "123":
                for i in "123":
                    r = u.get(f"s{k}_var{g}{i}_rating")
                    if r not in (1.0, 2.0):
                        continue
                    who = {"data_sender": "You are the person sharing.",
                           "data_subject": "The information is about you.",
                           "data_recipient": "You are the recipient."}[role]
                    how = ("An AI assistant shares it automatically on the sender's behalf."
                           if cond == "AI" else "The sender shares it themselves.")
                    rows.append(dict(
                        dataset="cider", user=uid, item=f"{sid}|{role}|{cond}|v{g}{i}",
                        y=1.0 if r == 1.0 else 0.0, label3="allow" if r == 1.0 else "deny",
                        raw="Yes" if r == 1.0 else "No",
                        text=f"{s['3rd_narrative'].strip()} Disclosure: {s[f'variant_{g}{i}_cleaned'].strip()} {who} {how}",
                        group=s["data_recipient_type"], order=k,
                        scenario=sid, role=role, condition=cond, granularity=int(g), identifiability=int(i),
                        scenario_type=s["scenario_type"], tp_type=s["transmission_principle_type"],
                    ))
    return _finish(pd.DataFrame(rows), pd.DataFrame(urows), "cider")


# --------------------------------------------------------------------------- D3
HEALTH_MAP = {"Completely unacceptable": "deny", "Somewhat unacceptable": "deny", "Neutral": "ask",
              "Somewhat acceptable": "allow", "Completely acceptable": "allow"}
HEALTH_INFO = {"basic information": "basic", "lifestyle": "lifestyle",
               "medical information": "medical", "mental health information": "mental_health"}
_H_INFO = re.compile(r"mentions your (.+?) \(e\.g", re.I)
_H_REC = re.compile(r"How acceptable is it for (.+?) to access this information", re.I)
_H_COND = re.compile(r"under the following condition: '(.+?)'", re.I)
_H_INFO_LATE = re.compile(r"access your (.+?) under the following condition", re.I)


def _privacysim(domain: str, raw: Path):
    p = pd.read_csv(raw / "full_dataset.csv")
    return p[p.domain == domain].reset_index(drop=True)


def load_llm_health(raw: Path = RAW / "privacysim"):
    p = _privacysim("LLM healthcare consultation", raw)
    rows, urows = [], []
    for _, r in p.iterrows():
        uid = f"health:{r.user_id}"
        prefs = _parse(r.preferences)
        info_user = None
        for key in prefs:  # the user's information type is named in the recipient questions
            m = _H_INFO.search(key)
            if m:
                info_user = HEALTH_INFO[m.group(1).lower()]
                break
        assert info_user, uid
        for order, (key, ans) in enumerate(prefs.items()):
            m_rec, m_cond = _H_REC.search(key), _H_COND.search(key)
            assert bool(m_rec) != bool(m_cond), key[:200]
            target = f"to:{m_rec.group(1)}" if m_rec else f"if:{m_cond.group(1)}"
            lab = HEALTH_MAP[ans]
            text = key.split(" Your options are")[0].strip()
            rows.append(dict(
                dataset="llm_health", user=uid, item=f"{info_user}|{target}",
                y={"allow": 1.0, "deny": 0.0}.get(lab, np.nan), label3=lab, raw=ans, text=text,
                group=info_user, order=order, info_type=info_user,
                question_kind="recipient" if m_rec else "condition",
                target=m_rec.group(1) if m_rec else m_cond.group(1),
            ))
        urows.append(dict(dataset="llm_health", user=uid, profile_text=(
            "Privacy attitudes: " + _as_text(r.privacy_attitudes) +
            " | Previous experience: " + _as_text(r.previous_experiences)), info_type=info_user))
    return _finish(pd.DataFrame(rows), pd.DataFrame(urows), "llm_health")


# --------------------------------------------------------------------------- D4
_C = {
    "recipient": re.compile(r"shared with a\(n\) (.+?) based in"),
    "location": re.compile(r"based in (?:the )?(.+?) for the purpose"),
    "purpose": re.compile(r"for the purpose of (.+?)\."),
    "data": re.compile(r"(All of your conversations with ChatGPT were shared|"
                       r"Your conversations with ChatGPT (?:where you|about) (.+?) were shared)"),
    "consent": re.compile(r"You (?:were |were were )(not informed|informed|asked for consent)"),
    "anonymized": re.compile(r"Your conversations were (not anonymized|anonymized)"),
    "pii": re.compile(r"Personally identifying information from your conversations was "
                      r"(not removed|automatically removed)"),
}


def _chatbot_label(v: float) -> str:
    return "deny" if v <= 40 else ("allow" if v >= 60 else "ask")


def load_llm_chatbot(raw: Path = RAW / "privacysim"):
    p = _privacysim("LLM chatbot", raw)
    rows, urows = [], []
    for _, r in p.iterrows():
        uid = f"chatbot:{r.user_id}"
        for order, (key, ans) in enumerate(_parse(r.preferences).items()):
            f = {}
            for name, pat in _C.items():
                m = pat.search(key)
                assert m, (name, key[:300])
                f[name] = (m.group(2) or "all") if name == "data" else m.group(1)
            v = float(ans)
            assert 0 <= v <= 100, v
            lab = _chatbot_label(v)
            rows.append(dict(
                dataset="llm_chatbot", user=uid, item="|".join(f.values()),
                y={"allow": 1.0, "deny": 0.0}.get(lab, np.nan), label3=lab, raw=str(ans),
                text=key.split(" Please rate your agreement")[0].strip(),
                group="identifiable" if (f["anonymized"] == "not anonymized" and f["pii"] == "not removed") else "other",
                order=order, score=v, **f,
            ))
        urows.append(dict(dataset="llm_chatbot", user=uid, profile_text=(
            "Privacy attitudes: " + _as_text(r.privacy_attitudes) +
            " | Previous experience: " + _as_text(r.previous_experiences))))
    dec = pd.DataFrame(rows)
    # One user (222) saw the same vignette twice (one copy with the typo "were were") and
    # answered 60 and 70. Rule: keep the first answer.
    dec = dec.drop_duplicates(["user", "item"], keep="first")
    return _finish(dec, pd.DataFrame(urows), "llm_chatbot")


LOADERS = {"wu_iqbal": load_wu_iqbal, "cider": load_cider,
           "llm_health": load_llm_health, "llm_chatbot": load_llm_chatbot}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in LOADERS.items():
        dec, users = fn()
        dec.to_parquet(OUT / f"{name}_decisions.parquet", index=False)
        users.to_parquet(OUT / f"{name}_users.parquet", index=False)
        lc = dec.label3.value_counts().to_dict()
        print(f"{name:12s} users={dec.user.nunique():4d} rows={len(dec):6d} items={dec.item.nunique():5d} "
              f"labels={lc} groups={dec.group.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
