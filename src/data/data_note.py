"""Descriptive statistics for the data note (docs/03_data_note.md).
Reads data/processed/*.parquet, writes results/data_note/stats.json and prints a summary."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results/data_note")


def q(s, ps=(0, 10, 25, 50, 75, 90, 100)):
    return {f"p{p}": float(np.percentile(s, p)) for p in ps}


def main():
    dec = pd.read_parquet("data/processed/decisions.parquet")
    users = pd.read_parquet("data/processed/users.parquet")
    b = dec[dec.in_benchmark].copy()
    S = {}

    # --- sizes
    S["all_rows"] = len(dec)
    S["bench_rows"] = len(b)
    S["label4_all_181"] = dec[dec.in_181].label4.value_counts().to_dict()
    S["label4_all_203"] = dec.label4.value_counts().to_dict()

    # --- per user (benchmark)
    pu = b.groupby("user").agg(n=("y", "size"), deny=("y", lambda s: int((s == 0).sum())),
                               nq=("qid", "nunique"))
    pu["deny_rate"] = pu.deny / pu.n
    S["per_user_decisions"] = q(pu.n)
    S["per_user_questions"] = q(pu.nq)
    S["per_user_denies"] = q(pu.deny)
    S["per_user_deny_rate"] = q(pu.deny_rate)
    S["users_zero_deny"] = int((pu.deny == 0).sum())
    S["users_deny_lt3"] = int((pu.deny < 3).sum())
    S["users_all_deny"] = int((pu.deny == pu.n).sum())
    S["decisions_per_question_mean"] = float(len(b) / b.groupby(["user", "qid"]).ngroups)

    # --- domains
    dom = b.groupby("domain").agg(decisions=("y", "size"), deny_rate=("y", lambda s: float((s == 0).mean())),
                                  users=("user", "nunique"), questions=("qid", "nunique"))
    dom["users_with_deny"] = b[b.y == 0].groupby("domain").user.nunique()
    S["domains"] = dom.reset_index().to_dict(orient="records")

    # --- unnecessary data types
    un = b.groupby("unnecessary").agg(decisions=("y", "size"), deny_rate=("y", lambda s: float((s == 0).mean())))
    S["unnecessary"] = un.reset_index().to_dict(orient="records")
    S["unnecessary_label4_181"] = dec[dec.in_181 & dec.unnecessary].label4.value_counts().to_dict()

    # --- tools / data types
    S["n_tools_bench"] = int(b.tool.nunique())
    S["n_dtypes_bench"] = int(b.dtype.nunique())
    S["n_questions_bench"] = int(b.qid.nunique())
    dt = b.groupby("dtype").agg(n=("y", "size"), deny_rate=("y", lambda s: float((s == 0).mean())))
    S["top_deny_dtypes_n>=50"] = dt[dt.n >= 50].sort_values("deny_rate", ascending=False).head(10).reset_index().to_dict(orient="records")

    # --- "ask me" answers (dropped by the benchmark)
    a = dec[dec.in_181]
    pa = a.groupby("user").label4.apply(lambda s: float(s.isin(["ask_yes", "ask_no"]).mean()))
    S["ask_share_per_user_181"] = q(pa)
    S["users_any_ask_181"] = int((pa > 0).sum())

    # --- benchmark's own train/test files
    S["bench_role_counts"] = b.bench_role.value_counts().to_dict()
    rq = b.groupby(["user", "qid"]).bench_role.nunique()
    S["questions_with_mixed_roles"] = int((rq > 1).sum())

    # --- privacy statements (cold-start prior)
    u181 = users[users.in_181]
    pdl = u181.privacy_details.fillna("").str.strip()
    S["privacy_details_nonempty_181"] = int((pdl.str.len() > 0).sum())
    S["privacy_details_words_181"] = q(pdl.str.split().str.len().fillna(0))
    S["privacy_details_examples"] = pdl[pdl.str.len() > 40].head(5).tolist()

    # --- CRC feasibility
    n_train_users = 181 * 4 / 5
    S["crc_min_alpha"] = {f"cal_frac={f}": round(1 / (int(n_train_users * f) + 1), 4) for f in (0.3, 0.4, 0.5)}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stats.json").write_text(json.dumps(S, indent=2, default=str), encoding="utf-8")
    pu.to_csv(OUT / "per_user.csv")
    dom.to_csv(OUT / "per_domain.csv")
    print(json.dumps(S, indent=1, default=str))


if __name__ == "__main__":
    main()
