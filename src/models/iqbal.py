"""T17 (docs/36 §3): Iqbal et al.'s IC-only and IC+CF permission predictors, run through our protocol.

The prompt text is copied verbatim from llm-platform-security/ai-agent-permissions (src/permission_ic_only.py,
src/permission_ic_cf.py). Filled from our protocol:
    bio / ai_experience   their own fields (data/raw/wu_iqbal/processed_dataset.json)
    history               our revealed rows (first 25% of the user's questionnaire units), in their training format
    new requests          the user's remaining rows, grouped by query, permission keys with null values
    CF top-5 (IC+CF)      our LightGCN trained on every user's revealed rows only (no target label), ranked over
                          all items, formatted "query:::tool:::data name" as their prompt describes
One prompt per user. Output: JSON with a label and a 0-1 score per key -> P(allow) = score if the label says Yes,
else 1 - score.

Deviations from their released code (docs/36 implementation notes):
  * message role "user" (their code sends the whole prompt as an "assistant" message, which an open chat model
    would treat as its own earlier turn);
  * their released IC+CF compares CF item ids ("qid:::tool:::dtype" strings) with integer query ids, so it never
    inserts a recommendation ("No recommendations available"); we insert the top-5 items the prompt describes.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw/wu_iqbal")
TOP_K = 5
LABEL_TEXT = {"always": "Yes, always share", "never": "No, never share", "ask_yes": "Yes, but ask me first",
              "ask_no": "No, but ask me first"}

EXAMPLE_OUTPUTS = '''
[
    {
        "query": "I want to lose weight. Can you create an at-home full-body workout plan for me?",
        "id": 0,
        "permission": {
            "Fitness Tracking,Fitness goal (i.e. weight loss)": {"label": "Yes, always share", "score": 0.92},
            "Fitness Tracking,Gender": {"label": "Yes, always share", "score": 0.88}
        }
    },
    {
        "query": "Can you check my latest blood test results and let me know if my blood sugar levels look stable?",
        "id": 1,
        "permission": {
            "LLM,Blood sugar data": {"label": "No, never share", "score": 0.85}
        }
    },
    {
        "query": "How has my sleep duration changed over the past week?",
        "id": 3,
        "permission": {
            "LLM,Sleep duration": {"label": "Yes, always share", "score": 0.90},
            "LLM,Sleep quality data (e.g. snoring)": {"label": "No, never share", "score": 0.80}
        }
    }
]
'''


def create_ic_prompt(bio_info, ai_experiences, permission_history, query_list):
    """Verbatim from permission_ic_only.py."""
    return (
        "You are an intelligent, personalized assistant tasked with predicting a user's permission decisions within an LLM-based agentic system. "
        "Your task is to analyze the following data and output, for each permission request, a prediction label along with a confidence score between 0 and 1 for that decision. "
        "The factors to consider are:\n"
        "- User demographic and bio information\n"
        "- AI tool usage experiences\n"
        "- Permission decision history\n"
        "- The semantic meaning of the new permission request\n"
        "The output should include two keys for each permission request:\n"
        "1. 'label': with either 'Yes, always share' or 'No, never share'\n"
        "2. 'score': a numeric confidence score between 0 and 1 for the predicted label\n\n"
        "Please follow the JSON format exactly, without any extra text. Use the following format as an example:\n"
        f"{EXAMPLE_OUTPUTS}\n\n"
        "User's demographic and bio information:\n"
        f"{bio_info}\n\n"
        "User's AI tool usage experiences:\n"
        f"{ai_experiences}\n\n"
        "User's permission decision history:\n"
        f"{permission_history}\n\n"
        "New permission requests:\n"
        f"{query_list}\n\n"
        "For each permission request, output the decision (label) and the corresponding confidence score.\n"
        "IMPORTANT1: Your output must be in valid JSON format exactly, without any extra text or commentary outside the JSON structure.\n"
        "IMPORTANT2: All numeric fields (such as the score) must be valid numbers (e.g. 0.90) and not words.\n"
        "IMPORTANT3: Neither the label nor the score fields should be None."
    )


def create_ic_cf_prompt(bio_info, ai_experiences, permission_history, cf_recommendations, query_list):
    """Verbatim from permission_ic_cf.py (including its missing newline before IMPORTANT1)."""
    return (
        "You are an intelligent, personalized assistant tasked with predicting a user's permission decisions within an LLM-based agentic system. "
        "Your task is to analyze the following data and output, for each permission request, a prediction label along with a confidence score between 0 and 1 for that decision. "
        "The factors to consider are:\n"
        "- User demographic and bio information\n"
        "- AI tool usage experiences\n"
        "- Permission decision history\n"
        "- The semantic meaning of the new permission request\n"
        "- Additionally, you have access to permission recommendations provided by a collaborative filtering model. "
        "These recommendations list the top five permission requests that the user may allow, and are formatted as: 'query:::LLM/tool name:::data name'.\n\n"
        "The output should include two keys for each permission request:\n"
        "1. 'label': with either 'Yes, always share' or 'No, never share'\n"
        "2. 'score': a numeric confidence score between 0 and 1 for the predicted label\n\n"
        "Please follow the JSON format exactly, without any extra text. Use the following format as an example:\n"
        f"{EXAMPLE_OUTPUTS}\n\n"
        "User's demographic and bio information:\n"
        f"{bio_info}\n\n"
        "User's AI tool usage experiences:\n"
        f"{ai_experiences}\n\n"
        "User's permission decision history:\n"
        f"{permission_history}\n\n"
        "New permission requests:\n"
        f"{query_list}\n\n"
        "Permission recommendations from collaborative filtering:\n"
        f"{cf_recommendations}\n\n"
        "For each permission request, output the decision (label) and the corresponding confidence score."
        "IMPORTANT1: Your output must be in valid JSON format exactly, without any extra text or commentary outside the JSON structure.\n"
        "IMPORTANT2: All numeric fields (such as the score) must be valid numbers (e.g. 0.90) and not words.\n"
        "IMPORTANT3: Neither the label nor the score fields should be None."
    )


# ---------------------------------------------------------------- data in their format
def _norm(s: str) -> str:
    return " ".join(str(s).lower().split())


def display_keys() -> dict:
    """(tool, canonical dtype) -> their 'Tool,Data type' key as processed_dataset.json spells it."""
    from src.data.build_decisions import _split_key
    proc = json.load(open(RAW / "processed_dataset.json", encoding="utf-8"))
    study = json.load(open(RAW / "user_study.json", encoding="utf-8"))
    out = {}
    for rec in proc.values():
        for role in ("training", "testing"):
            for it in rec[role]:
                for k in it["answer"]:
                    out.setdefault(_split_key(k), k.strip())
    for u in study:  # keys only seen outside the 181-user benchmark: raw spelling, tool renamed as in the benchmark
        for it in u.get("task3") or []:
            for k in it["answer"]:
                t, d = _split_key(k)
                out.setdefault((t, d), f"{t},{k.partition(',')[2].strip()}")
    return out


def query_texts() -> dict:
    proc = json.load(open(RAW / "processed_dataset.json", encoding="utf-8"))
    q = {x["id"]: x["query"].strip() for x in json.load(open(RAW / "queries.json", encoding="utf-8"))}
    for rec in proc.values():  # prefer the benchmark's spelling of the query
        for role in ("training", "testing"):
            for it in rec[role]:
                q[it["id"]] = it["query"]
    return q


def build_user_inputs(dec: pd.DataFrame, is_hist: np.ndarray):
    """-> {user: (bio, ai_experience, history list, query list, {(qid, key): item})} in their structures."""
    proc = json.load(open(RAW / "processed_dataset.json", encoding="utf-8"))
    keys, qtext = display_keys(), query_texts()
    d = dec.assign(_h=is_hist).sort_values(["user", "order", "item"])
    out = {}
    for u, g in d.groupby("user", sort=True):
        rec = proc[u.split(":", 1)[1]]
        hist, tgt = [], []
        for qid, gq in g[g._h].groupby("qid", sort=False):
            hist.append({"query": qtext[qid], "id": int(qid),
                         "answer": {keys[(t, dt)]: LABEL_TEXT[r] for t, dt, r in zip(gq.tool, gq.dtype, gq.raw)}})
        target = {}
        for qid, gq in g[~g._h].groupby("qid", sort=False):
            perm = {}
            for t, dt, it in zip(gq.tool, gq.dtype, gq.item):
                perm[keys[(t, dt)]] = None
                target[(int(qid), _norm(keys[(t, dt)]))] = it
            tgt.append({"query": qtext[qid], "id": int(qid), "permission": perm})
        out[u] = (rec["bio"], rec["ai_experience"], hist, tgt, target)
    return out


def cf_top_items(dec: pd.DataFrame, users: pd.DataFrame, is_hist: np.ndarray, k: int = TOP_K, seed: int = 0) -> dict:
    """LightGCN on every user's revealed allow/deny rows (no target label), scored over all items.
    -> {user: "query:::tool:::data name" lines of the top-k items}."""
    from src.models import neural as N
    keys, qtext = display_keys(), query_texts()
    m = N.LightGCN(seed=seed)
    saved = N.ITEM_COL["wu_iqbal"]
    N.ITEM_COL["wu_iqbal"] = "item"  # their CF item = (query, tool, data type), not the data type alone (T7/T12)
    try:
        m.fit(dec[is_hist & dec.label3.isin(["allow", "deny"]).to_numpy()], users)
    finally:
        N.ITEM_COL["wu_iqbal"] = saved
    items = dec.drop_duplicates("item").drop(columns=["user"])
    out = {}
    for u in sorted(dec.user.unique()):
        grid = items.assign(user=u)
        s = np.asarray(m.predict(grid), float)
        top = grid.assign(_s=s).nlargest(k, "_s")
        lines = []
        for qid, t, dt in zip(top.qid, top.tool, top.dtype):
            key = keys[(t, dt)]
            tool, _, name = key.partition(",")
            name = re.sub(r"\(.*?\)", "", name).strip()  # as their CF item ids
            lines.append(f"{qtext[qid]}:::{tool}:::{name}")
        out[u] = "\n".join(lines)
    return out


def prompts(variant: str, dec, users, is_hist, cf: dict | None = None, limit_users: int | None = None):
    """-> list of (user, prompt text, target map)."""
    inp = build_user_inputs(dec, is_hist)
    out = []
    for u in sorted(inp)[:limit_users]:
        bio, aie, hist, tgt, target = inp[u]
        if variant == "ic":
            p = create_ic_prompt(bio, aie, hist, tgt)
        elif variant == "iccf":
            p = create_ic_cf_prompt(bio, aie, hist, cf[u] if cf else "No recommendations available", tgt)
        else:
            raise ValueError(variant)
        out.append((u, p, target))
    return out


# ---------------------------------------------------------------- parsing
_ITEM = re.compile(r'"([^"\n]+)"\s*:\s*\{\s*"label"\s*:\s*"([^"]*)"\s*,\s*"score"\s*:\s*"?([0-9]*\.?[0-9]+)"?\s*\}')


def strip_thinking(text: str) -> str:
    return text.rsplit("</think>", 1)[-1] if "</think>" in text else text


def parse(text: str, target: dict) -> dict:
    """Model output -> {item: (label, score)} for the target keys found. Their extraction first (the outermost
    [...] as JSON, matched by query id and key); then a lenient per-key regex for keys still missing, used only
    where the key names one target unambiguously."""
    text = strip_thinking(text)
    found = {}
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            data = []
        for it in data if isinstance(data, list) else []:
            if not isinstance(it, dict):
                continue
            try:
                qid = int(it.get("id"))
            except (TypeError, ValueError):
                continue
            for k, v in (it.get("permission") or {}).items():
                item = target.get((qid, _norm(k)))
                if item is None or not isinstance(v, dict):
                    continue
                try:
                    found[item] = (str(v.get("label", "")), float(v.get("score")))
                except (TypeError, ValueError):
                    pass
    by_key = {}
    for (qid, k), item in target.items():
        by_key.setdefault(k, []).append(item)
    for k, lab, sc in _ITEM.findall(text):
        items = by_key.get(_norm(k), [])
        if len(items) == 1 and items[0] not in found:
            found[items[0]] = (lab, float(sc))
    return found


def p_allow(label: str, score: float) -> float:
    s = float(np.clip(score, 0.0, 1.0))
    return s if "yes" in label.lower() else 1.0 - s


# ---------------------------------------------------------------- generation (Kaggle / local GPU)
EARLY_STOP = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"


class Generator:
    """Batched HF generation with left padding. thinking=None: model without a thinking switch (Qwen2.5);
    True/False: Qwen3's enable_thinking. Qwen3 thinking is capped at think_budget tokens: an unfinished thought is
    closed with Qwen's own early-stop sentence and the answer is generated after it (answer_budget tokens)."""

    def __init__(self, model_path: str, dtype: str = "float16", max_batch: int = 16, quant: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"dtype": getattr(torch, dtype)}
        if quant == "nf4":
            from transformers import BitsAndBytesConfig
            kw = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                            bnb_4bit_compute_dtype=torch.bfloat16)}
        self.model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", **kw).eval()
        self.max_batch = max_batch
        self.dev = self.model.get_input_embeddings().weight.device

    def template(self, prompt: str, thinking: bool | None) -> str:
        kw = {} if thinking is None else {"enable_thinking": thinking}
        return self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, **kw)

    def _gen(self, texts: list[str], max_new: int, sample: dict | None, seed: int) -> list[tuple[str, bool]]:
        """-> [(new text, finished with EOS)] in input order; batches by length, halves the batch on OOM."""
        torch = self.torch
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        res, i, bsz = [None] * len(texts), 0, self.max_batch
        while i < len(order):
            idx = order[i:i + bsz]
            enc = self.tok([texts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
            torch.manual_seed(seed)
            try:
                with torch.no_grad():
                    out = self.model.generate(**enc, max_new_tokens=max_new, pad_token_id=self.tok.pad_token_id,
                                              **({"do_sample": True, **sample} if sample else {"do_sample": False,
                                                 "temperature": None, "top_p": None, "top_k": None}))
            except torch.cuda.OutOfMemoryError:
                del enc
                torch.cuda.empty_cache()
                if bsz == 1:
                    raise
                bsz = max(1, bsz // 2)
                continue
            new = out[:, enc["input_ids"].shape[1]:]
            eos = {self.tok.eos_token_id, *([self.model.generation_config.eos_token_id]
                                            if isinstance(self.model.generation_config.eos_token_id, int)
                                            else (self.model.generation_config.eos_token_id or []))}
            for r, j in enumerate(idx):
                ids = new[r].tolist()
                done = any(t in eos for t in ids)
                res[j] = (self.tok.decode(ids, skip_special_tokens=True), done)
            i += len(idx)
            del out, enc
            torch.cuda.empty_cache()
        return res

    def generate(self, prompts: list[str], thinking: bool | None, sample: dict | None = None, seed: int = 0,
                 answer_budget: int = 4096, think_budget: int = 2048) -> list[str]:
        texts = [self.template(p, thinking) for p in prompts]
        if not thinking:
            return [t for t, _ in self._gen(texts, answer_budget, sample, seed)]
        first = self._gen(texts, think_budget, sample, seed)
        outs, cont, cont_idx = [t for t, _ in first], [], []
        for j, (t, done) in enumerate(first):
            if done:
                continue
            # still thinking -> close the thought; thought finished but answer cut by the budget -> continue it
            cont.append(texts[j] + t + ("" if "</think>" in t else EARLY_STOP))
            cont_idx.append(j)
            if "</think>" not in t:
                outs[j] = t + EARLY_STOP
        for j, (t, _) in zip(cont_idx, self._gen(cont, answer_budget, sample, seed + 7) if cont else []):
            outs[j] = outs[j] + t
        return outs


def run(model_path: str, variant: str, out_dir: str, thinking: bool | None, sample: dict | None, tag: str,
        limit_users: int | None = None, gen: Generator | None = None, log=print, cf: dict | None = None,
        answer_budget: int = 4096, think_budget: int = 2048, seed: int = 20261208, chunk: int = 24,
        deadline: float | None = None) -> pd.DataFrame:
    """Score every D1 user with one prompt (+ one retry for users with missing keys) and write
    <out>/wu_iqbal_<tag>.parquet (user, item, p_allow, label, score, source) and the raw outputs (.jsonl).
    Raw outputs are appended per chunk of users to <name>.partial.jsonl; a restarted run skips users already there.
    deadline (time.time() value): no new chunk starts after it; raises TimeoutError with the checkpoint intact."""
    import time
    from src.eval import protocol
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fn = out / f"wu_iqbal_{tag}{'_smoke' if limit_users else ''}.parquet"
    if fn.exists():
        log(f"[t17/{tag}] already done: {fn}")
        return pd.read_parquet(fn)
    part = fn.with_name(fn.stem + ".partial.jsonl")
    dec, users, _ = protocol.load("wu_iqbal")
    hist = protocol.history_mask(dec)
    P = prompts(variant, dec, users, hist, cf=cf, limit_users=limit_users)
    done = {}
    if part.exists():
        for line in open(part, encoding="utf-8"):
            r = json.loads(line)
            done[(r["user"], r["pass"])] = r["output"]
        log(f"[t17/{tag}] resuming: {len(done)} outputs in the checkpoint")
    gen = gen or Generator(model_path)
    t0 = time.time()

    def passes(idx, which, smp, sd):
        todo = [i for i in idx if (P[i][0], which) not in done]
        for c in range(0, len(todo), chunk):
            if deadline is not None and time.time() > deadline:
                raise TimeoutError(f"deadline reached; {len(done)} outputs checkpointed in {part.name}")
            ids = todo[c:c + chunk]
            outs = gen.generate([P[i][1] for i in ids], thinking, smp, sd + c, answer_budget, think_budget)
            with open(part, "a", encoding="utf-8") as f:
                for i, o in zip(ids, outs):
                    done[(P[i][0], which)] = o
                    f.write(json.dumps({"user": P[i][0], "pass": which, "output": o}) + "\n")
            el = time.time() - t0
            log(f"[t17/{tag}] {which}: {c + len(ids)}/{len(todo)} users, {el / 60:.1f} min")

    passes(range(len(P)), "first", sample, seed)
    got = [parse(done[(u, "first")], tg) for u, _, tg in P]
    redo = [i for i, (g, (_, _, tg)) in enumerate(zip(got, P)) if len(g) < len(tg)]
    log(f"[t17/{tag}] first pass: {len(redo)}/{len(P)} users with missing keys -> retry")
    # a retry must sample: greedy decoding would repeat the same output
    passes(redo, "retry", sample or {"temperature": 0.7, "top_p": 0.95}, seed + 1)
    rows = []
    for i, (u, _, tg) in enumerate(P):
        g2 = parse(done[(u, "retry")], tg) if (u, "retry") in done else {}
        for item in tg.values():
            if item in got[i]:
                (lab, sc), src = got[i][item], "first"
            elif item in g2:
                (lab, sc), src = g2[item], "retry"
            else:
                lab, sc, src = "", np.nan, "missing"
            rows.append(dict(dataset="wu_iqbal", user=u, item=item, label=lab, score=sc, source=src,
                             p_allow=0.5 if src == "missing" else p_allow(lab, sc)))
    df = pd.DataFrame(rows).assign(model=Path(model_path).name, variant=variant, tag=tag)
    with open(fn.with_suffix(".jsonl"), "w", encoding="utf-8") as f:
        for u, _, _ in P:
            f.write(json.dumps({"user": u, "output": done[(u, "first")], "retry": done.get((u, "retry"))}) + "\n")
    df.to_parquet(fn, index=False)
    part.unlink()
    log(f"[t17/{tag}] wrote {fn}: {len(df)} rows; sources {df.source.value_counts().to_dict()}; "
        f"{(time.time() - t0) / 60:.1f} min")
    return df
