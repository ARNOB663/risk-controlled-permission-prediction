"""Same descriptive profile for every dataset (T2). Writes results/data_note/all_datasets.json.

For D1 the binary analysis uses the published benchmark rows (in_benchmark); the ask
share uses the 181 benchmark users' full answers.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = ["wu_iqbal", "cider", "llm_health", "llm_chatbot"]
OUT = Path("results/data_note")


def qs(s):
    return {f"p{p}": round(float(np.percentile(s, p)), 3) for p in (0, 10, 50, 90, 100)}


def loo_acc(b: pd.DataFrame, key: str) -> float:
    """Leave-one-out accuracy of predicting y by the mean of the other rows sharing `key`."""
    g = b.groupby(key).y
    s, n = g.transform("sum"), g.transform("size")
    m = n > 1
    pred = ((s[m] - b.y[m]) / (n[m] - 1)) >= 0.5
    return round(float((pred == (b.y[m] == 1)).mean()), 4)


def profile(name: str) -> dict:
    dec = pd.read_parquet(f"data/processed/{name}_decisions.parquet")
    full = dec[dec.in_181] if name == "wu_iqbal" else dec
    b = dec[dec.in_benchmark] if name == "wu_iqbal" else dec[dec.label3 != "ask"]
    b = b.copy()
    P = {"users": int(full.user.nunique()), "decisions_all": len(full), "decisions_binary": len(b),
         "items": int(full.item.nunique()),
         "label_share": full.label3.value_counts(normalize=True).round(4).to_dict()}
    pu = b.groupby("user").agg(n=("y", "size"), deny=("y", lambda s: int((s == 0).sum())))
    pu["allow"] = pu.n - pu.deny
    P["binary_per_user"] = qs(pu.n)
    P["denies_per_user"] = qs(pu.deny)
    P["deny_rate_per_user"] = qs(pu.deny / pu.n)
    P["users_with_binary"] = int(len(pu))
    P["users_zero_deny"] = int((pu.deny == 0).sum())
    P["users_all_deny"] = int((pu.allow == 0).sum())
    P["users_with_deny"] = int((pu.deny > 0).sum())
    P["ask_share_per_user"] = qs(full.groupby("user").label3.apply(lambda s: (s == "ask").mean()))
    P["users_per_item_mean"] = round(float(full.groupby("item").user.nunique().mean()), 2)
    # how predictable: item-based vs user-based leave-one-out (binary rows)
    P["loo_acc_item_mean"] = loo_acc(b, "item")
    P["loo_acc_user_mean"] = loo_acc(b, "user")
    P["majority_acc"] = round(float(max(b.y.mean(), 1 - b.y.mean())), 4)
    # groups
    grp = {}
    for g, gb in b.groupby("group"):
        gu = gb.groupby("user").y.apply(lambda s: int((s == 0).sum()))
        grp[g] = {"decisions": len(gb), "deny_rate": round(float((gb.y == 0).mean()), 4),
                  "users": int(gu.size), "users_with_deny": int((gu > 0).sum())}
    P["groups"] = grp
    # CRC feasibility: calibration units = users with >=1 deny; 5 folds -> 80% train; cal share 30% / 50%
    for frac in (0.3, 0.5):
        n = int(P["users_with_deny"] * 0.8 * frac)
        P[f"min_alpha_cal{int(frac*100)}"] = round(1 / (n + 1), 4)
        P[f"min_alpha_cal{int(frac*100)}_by_group"] = {
            g: round(1 / (int(v["users_with_deny"] * 0.8 * frac) + 1), 4) for g, v in grp.items()}
    return P


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    allp = {n: profile(n) for n in DATASETS}
    (OUT / "all_datasets.json").write_text(json.dumps(allp, indent=2), encoding="utf-8")
    print(json.dumps(allp, indent=1))


if __name__ == "__main__":
    main()
