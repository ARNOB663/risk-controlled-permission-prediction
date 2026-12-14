"""Build one tidy decision table from the raw benchmark files.

One row = one permission decision = (user, question, tool, data type).
Reads only data/raw/ (never edits it) and writes data/processed/decisions.parquet.

Labels (4-level answer in the study):
    always  = "Yes, always share"            -> y = 1 (allow)  [ground truth]
    ask_yes = "Yes, but ask me next time"    -> y = NaN       [dropped by the benchmark]
    ask_no  = "No, but ask me next time"     -> y = NaN       [dropped by the benchmark]
    never   = "No, never share"              -> y = 0 (deny)   [ground truth]

The benchmark (7,563 decisions, 181 users) keeps only always/never rows of the
181 users in processed_dataset.json. `in_benchmark` marks exactly those rows.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

LABEL_MAP = {
    "Yes, always share": "always",
    "Yes, but ask me next time": "ask_yes",
    "Yes, but ask me first": "ask_yes",
    "No, but ask me next time": "ask_no",
    "No, but ask me first": "ask_no",
    "No, never share": "never",
}
Y_MAP = {"always": 1.0, "never": 0.0}


# Differences between raw task3 answers and the benchmark's processed_dataset.json
# (found 2026-11-25 by matching all 7,563 benchmark decisions):
#  - the assistant tool is "mira" in task3 but "LLM" in the benchmark
#  - typos in task3 data-type names that the benchmark corrected
TOOL_FIX = {"mira": "LLM"}
DTYPE_FIX = {
    "filling status": "filing status",
    "filling status (e.g. single or married)": "filing status (e.g. single or married)",
    "car rental details (e.g. car type": "car rental details (e.g. car types)",
}


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def _split_key(key: str) -> tuple[str, str]:
    """Answer keys look like 'Tool,Data type'. Data types may contain commas, tools do not.
    Returns (canonical tool, canonical lower-case data type)."""
    tool, _, dtype = key.partition(",")
    tool = tool.strip()
    tool = TOOL_FIX.get(tool.lower(), tool)
    d = _norm(dtype)
    return tool, DTYPE_FIX.get(d, d)


def load_raw(raw: Path):
    def rd(name):
        with open(raw / name, encoding="utf-8") as f:
            return json.load(f)
    return rd("user_study.json"), rd("processed_dataset.json"), rd("queries.json")


def build(raw: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    study, processed, queries = load_raw(raw)
    qmeta = {q["id"]: q for q in queries}

    # unnecessary ("incorrect") data types per question, normalised for matching
    unneeded = {}
    for q in queries:
        items = [x for x in q.get("data_incorrect", "").split(",") if x.strip()]
        unneeded[q["id"]] = {DTYPE_FIX.get(_norm(x), _norm(x)) for x in items}

    # which decisions were train vs test in the benchmark's own files, by canonical key
    bench_role = {}
    for uid, rec in processed.items():
        for role in ("training", "testing"):
            for item in rec[role]:
                for key in item["answer"]:
                    bench_role[(uid, item["id"]) + _split_key(key)] = role

    rows = []
    for u in study:
        uid = u["uuid"]
        for order, item in enumerate(u.get("task3") or []):
            qid = item["id"]
            q = qmeta[qid]
            for key, ans in item["answer"].items():
                tool, dtype = _split_key(key)
                lab = LABEL_MAP.get(ans)
                if lab is None:
                    raise ValueError(f"unknown answer {ans!r} for {uid} q{qid}")
                rows.append(dict(
                    user=uid, valid=bool(u.get("Valid", True)), qid=qid, q_order=order,
                    query=q["query"].strip(),
                    domain=q["domain"], tool=tool, dtype=dtype, key=key,
                    label4=lab, y=Y_MAP.get(lab, float("nan")),
                    unnecessary=dtype in unneeded[qid],
                    in_181=uid in processed,
                    bench_role=bench_role.get((uid, qid, tool, dtype)),
                ))
    dec = pd.DataFrame(rows)
    dec["in_benchmark"] = dec["bench_role"].notna()

    users = pd.DataFrame([dict(
        user=u["uuid"], valid=bool(u.get("Valid", True)), in_181=u["uuid"] in processed,
        education=u.get("education"), age=u.get("age"), gender=u.get("gender"),
        ai_familiarity=u.get("aiFamiliarity"), ai_frequency=u.get("aiFrequency"),
        ai_trust=u.get("aiTrust"), privacy_importance=u.get("privacyImportance"),
        ai_purposes=u.get("aiPurposes"), privacy_details=u.get("privacyDetails"),
        concern_domain="|".join(u.get("concern_domain") or []),
    ) for u in study])
    # survey answers mix ints and '' in the raw file: keep them as text, parse later
    survey = ["education", "age", "gender", "ai_familiarity", "ai_frequency",
              "ai_trust", "privacy_importance", "ai_purposes", "privacy_details"]
    users[survey] = users[survey].apply(lambda c: c.map(lambda v: "" if v is None else str(v)))
    return dec, users


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/wu_iqbal")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    dec, users = build(Path(a.raw))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dec.to_parquet(out / "decisions.parquet", index=False)
    users.to_parquet(out / "users.parquet", index=False)
    b = dec[dec.in_benchmark]
    print(f"all rows: {len(dec)}  users: {dec.user.nunique()}")
    print(f"benchmark rows: {len(b)}  users: {b.user.nunique()}  "
          f"allow: {int((b.y == 1).sum())}  deny: {int((b.y == 0).sum())}")


if __name__ == "__main__":
    main()
