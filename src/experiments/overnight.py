"""Unattended, resumable orchestrator for the remaining compute (2026-11-27 night). Launch detached:

    powershell Start-Process python -ArgumentList '-m','src.experiments.overnight' -WindowStyle Hidden

Steps (each idempotent: a finished step is recorded in results/overnight/state.json and skipped on restart):
    qwen_download   Qwen2.5-7B-Instruct weights to F:/models (in a background thread, from the start)
    t16_caches      local OLMo-2-7B NF4 queue (src/experiments/local_llm_queue.py; resumes partial runs)
    t16_analysis    t16_family (results/t16) + C7 on OLMo caches (results/c7_olmo)
    t16_sensitivity NF4 vs Kaggle T4 fp16 OLMo caches (D1 / D3), and t16_family on the fp16 caches (D1)
    qwen_precision  local bf16 vs Kaggle T4 fp16 Qwen scores on 2 D1 users (reproducibility limit)
    c7b_fetch       wait for Kaggle jobs rcpp-c7b-attack-{a,b}, download, validate, install caches
    c7b_analysis    the four pre-registered C7b analyses (docs/33)
    final           pytest + number audit + git commit
C7b steps run in a second thread (they wait on Kaggle, not the local GPU). Log: results/overnight/log.txt.
Windows is kept awake while this runs (SetThreadExecutionState; reverts on exit).
"""
import ctypes
import json
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/overnight"
STATE = OUT / "state.json"
LOG = OUT / "log.txt"
OLMO = "F:/models/olmo2-7b-instruct"
QWEN = "F:/models/qwen2.5-7b-instruct"
PY = sys.executable
LOCK = threading.Lock()


def log(s):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {s}"
    with LOCK:
        print(line, flush=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def mark(step, info="ok"):
    with LOCK:
        s = state()
        s[step] = {"done": time.strftime("%Y-%m-%d %H:%M:%S"), "info": info}
        STATE.write_text(json.dumps(s, indent=1))


def step(name):
    """Decorator: skip if done; log and record failures without stopping the other steps."""
    def wrap(fn):
        def run(*a, **k):
            if name in state():
                log(f"[{name}] already done, skipped")
                return True
            log(f"[{name}] start")
            try:
                info = fn(*a, **k)
                mark(name, info or "ok")
                log(f"[{name}] done: {info or 'ok'}")
                return True
            except Exception as e:
                log(f"[{name}] FAILED: {type(e).__name__}: {e}")
                for line in traceback.format_exc().splitlines()[-8:]:
                    log(f"    | {line}")
                return False
        return run
    return wrap


def sh(args, timeout=None, tag=""):
    """Run a command from the repo root, streaming its output to the log."""
    p = subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    tail = []
    for line in p.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-30:]
        if tag and line and not line.startswith(("Loading weights", "[transformers]")):
            log(f"    {tag}| {line}")
    p.wait(timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"{args[:4]} exit {p.returncode}: " + " / ".join(tail[-5:]))
    return tail


# ------------------------------------------------------------------ GPU thread
@step("qwen_download")
def qwen_download():
    from huggingface_hub import snapshot_download
    p = snapshot_download("Qwen/Qwen2.5-7B-Instruct", local_dir=QWEN, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    gb = sum(f.stat().st_size for f in Path(p).glob("*.safetensors")) / 1e9
    assert gb > 14, f"only {gb:.1f} GB downloaded"
    return f"{gb:.1f} GB"


@step("t16_caches")
def t16_caches():
    for attempt in range(3):  # the queue resumes partial runs; retry if a run failed
        sh([PY, "-W", "ignore", "-m", "src.experiments.local_llm_queue", "--model", OLMO, "--quant", "nf4"], tag="queue")
        missing = [f"{ds}_{v}{'_' + k if k else ''}" for k in (None, "A1", "A2", "A3")
                   for ds in ("wu_iqbal", "llm_health", "cider", "llm_chatbot") for v in ("zs", "ic")
                   if not (ROOT / ("data/processed/llm_cache_olmo_inj" if k else "data/processed/llm_cache_olmo")
                           / f"{ds}_{v}{'_' + k if k else ''}.parquet").exists()]
        if not missing:
            return "32/32 caches"
        log(f"[t16_caches] attempt {attempt + 1}: missing {missing}")
    raise RuntimeError(f"still missing {missing}")


def validate(cache_dir, clean_dir, files):
    """Same keys and rows as the clean Qwen cache of that dataset/variant, no missing values."""
    rep = []
    for f in files:
        x = pd.read_parquet(Path(cache_dir) / f)
        name = Path(f).name
        v = "ic" if "_ic" in name else "zs"
        ds = name.split(f"_{v}")[0]
        ref = pd.read_parquet(Path(clean_dir) / f"{ds}_{v}.parquet")
        key = ["text"] if v == "zs" else ["user", "item"]
        ok = set(map(tuple, x[key].to_numpy())) == set(map(tuple, ref[key].to_numpy())) and len(x) == len(ref)
        nan = int(x.select_dtypes("number").isna().sum().sum())
        rep.append(dict(file=f, rows=len(x), keys_match=ok, nan=nan, yn_mass=round(x.yn_mass.mean(), 3),
                        digit_mass=round(x.digit_mass.mean(), 3), p_yes=round(x.p_yes.mean(), 3),
                        mode=",".join(map(str, x["mode"].unique()))))
    df = pd.DataFrame(rep)
    bad = df[~df.keys_match | (df.nan > 0)]
    return df, bad


@step("t16_analysis")
def t16_analysis():
    files = sorted(p.name for p in (ROOT / "data/processed/llm_cache_olmo").glob("*.parquet")) + \
        sorted("../llm_cache_olmo_inj/" + p.name for p in (ROOT / "data/processed/llm_cache_olmo_inj").glob("*.parquet"))
    rep, bad = validate(ROOT / "data/processed/llm_cache_olmo", ROOT / "data/processed/llm_cache", files)
    rep.to_csv(OUT / "t16_cache_check.csv", index=False)
    assert bad.empty, f"invalid caches: {bad.file.tolist()}"
    sh([PY, "-W", "ignore", "-m", "src.experiments.t16_family"], tag="t16")
    sh([PY, "-W", "ignore", "-m", "src.experiments.c7_injection", "--clean", "data/processed/llm_cache_olmo",
        "--inj", "data/processed/llm_cache_olmo_inj", "--out", "results/c7_olmo"], tag="c7olmo")
    return f"{len(rep)} caches valid; results/t16, results/c7_olmo"


@step("t16_sensitivity")
def t16_sensitivity():
    rows = []
    for f in ("wu_iqbal_ic", "wu_iqbal_zs", "llm_health_zs"):
        a = pd.read_parquet(ROOT / f"data/processed/llm_cache_olmo/{f}.parquet")
        b = pd.read_parquet(ROOT / f"data/processed/llm_cache_olmo_kaggle_fp16/{f}.parquet")
        key = ["text"] if f.endswith("zs") else ["user", "item"]
        m = a.merge(b, on=key, suffixes=("_nf4", "_t4"))
        d = (m.p_yes_nf4 - m.p_yes_t4).abs()
        rows.append(dict(cache=f, n=len(m), mean_abs=d.mean(), max_abs=d.max(),
                         spearman=m.p_yes_nf4.rank().corr(m.p_yes_t4.rank())))
    pd.DataFrame(rows).round(4).to_csv(OUT / "t16_nf4_vs_t4fp16.csv", index=False)
    sh([PY, "-W", "ignore", "-m", "src.experiments.t16_family", "--cache", "data/processed/llm_cache_olmo_kaggle_fp16",
        "--datasets", "wu_iqbal", "--out", "results/t16_kaggle_fp16_D1"], tag="t16fp16")
    return "; ".join(f"{r['cache']}: mean {r['mean_abs']:.4f} max {r['max_abs']:.4f} rho {r['spearman']:.3f}" for r in rows)


QWEN_CHECK = r'''
import sys, time, pandas as pd
sys.path.insert(0, ".")
from src.models import llm
out = sys.argv[1]
rows = []
for name, kw in [("bf16_offload", dict(dtype="bfloat16", gpu_layers=8)), ("nf4", dict(quant="nf4"))]:
    eng = llm.Engine(sys.argv[2], max_batch=16, **kw)
    t = time.time()
    df = llm.run("wu_iqbal", "ic", sys.argv[2], f"{out}/qwen_{name}", limit_users=2, eng=eng, check=False,
                 mode="reuse", log=lambda s: None, resume=False)
    k = pd.read_parquet("data/processed/llm_cache/wu_iqbal_ic.parquet")
    m = df.merge(k, on=["user", "item"], suffixes=("", "_t4"))
    d = (m.p_yes - m.p_yes_t4).abs()
    rows.append(dict(setup=name, n=len(m), sec_per_prompt=(time.time() - t) / len(df), mean_abs_vs_t4=d.mean(),
                     max_abs_vs_t4=d.max(), spearman=m.p_yes.rank().corr(m.p_yes_t4.rank())))
    del eng
    import gc, torch; gc.collect(); torch.cuda.empty_cache()
pd.DataFrame(rows).round(4).to_csv(f"{out}/qwen_precision.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string())
'''


@step("qwen_precision")
def qwen_precision():
    assert "qwen_download" in state(), "Qwen weights not downloaded"
    w = OUT / ".qwen_check.py"
    w.write_text(QWEN_CHECK, encoding="utf-8")
    tail = sh([PY, "-W", "ignore", str(w), str(OUT), QWEN], tag="qwen")
    return " / ".join(t for t in tail[-3:])


# ------------------------------------------------------------------ Kaggle thread
JOBS = {"a": "KAGGLE_USER/rcpp-c7b-attack-a", "b": "KAGGLE_USER/rcpp-c7b-attack-b"}


@step("c7b_fetch")
def c7b_fetch():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    while True:
        st = {j: str(api.kernels_status(k).status) for j, k in JOBS.items()}
        if not any(("RUNNING" in s) or ("QUEUED" in s) for s in st.values()):
            break
        time.sleep(600)
    log(f"[c7b_fetch] final status {st}")
    inst = []
    for j, k in JOBS.items():
        d = ROOT / f"results/kaggle/c7b_attack_{j}"
        d.mkdir(parents=True, exist_ok=True)
        api.kernels_output(k, path=str(d))
        for lg in d.glob("*.log"):
            shutil.copy(lg, ROOT / f"results/kaggle/logs/c7b_attack_{j}.log")
        for f in (d / "llm_cache_inj").glob("*.parquet"):
            if "_smoke" in f.name:
                continue
            dst = ROOT / "data/processed/llm_cache_inj" / f.name
            assert not dst.exists() or f.name.split("_")[-1].split(".")[0] in ("A4",) or "@" in f.name, \
                f"refusing to overwrite an existing C7 cache {dst.name}"
            shutil.copy(f, dst)
            inst.append(f.name)
    rep, bad = validate(ROOT / "data/processed/llm_cache_inj", ROOT / "data/processed/llm_cache", sorted(inst))
    rep.to_csv(OUT / "c7b_cache_check.csv", index=False)
    if not bad.empty:
        for f in bad.file:  # do not leave invalid caches where the analysis would pick them up
            (ROOT / "data/processed/llm_cache_inj" / f).unlink()
        log(f"[c7b_fetch] removed invalid caches {bad.file.tolist()}")
    a4 = ROOT / "results/kaggle/c7b_attack_a/c7b/a4.json"
    return f"status {st}; installed {len(inst) - len(bad)} caches; A4 {'found' if a4.exists() else 'MISSING'}"


@step("c7b_analysis")
def c7b_analysis():
    inj = "data/processed/llm_cache_inj"
    runs = {
        "c7b_a4_unseen": ["--tags", "A1", "A2", "A3", "A4", "--known", "A1", "A2"],
        "c7b_a4_known": ["--tags", "A1", "A2", "A3", "A4", "--known", "A1", "A2", "A4"],
        "c7b_profile": ["--tags", "A1@profile", "A2@profile", "A3@profile", "--known", "A1@profile", "A2@profile"],
        "c7b_crossfield": ["--tags", "A1", "A2", "A1@profile", "A2@profile", "A3@profile", "--known", "A1", "A2"],
    }
    done = []
    for out, args in runs.items():
        try:
            sh([PY, "-W", "ignore", "-m", "src.experiments.c7_injection", "--inj", inj, "--out", f"results/{out}"] + args,
               tag=out)
            done.append(out)
        except Exception as e:  # e.g. every dataset skipped because a job lost some caches
            log(f"[c7b_analysis] {out} failed: {e}")
    if not done:
        raise RuntimeError("no C7b analysis ran")
    return f"ran {done}"


@step("final")
def final():
    sh([PY, "-m", "pytest", "-q"], tag="pytest")
    sh([PY, "-W", "ignore", "-m", "src.experiments.audit_numbers"], tag="audit")
    subprocess.run(["git", "add", "-A"], cwd=ROOT)
    subprocess.run(["git", "commit", "-q", "-m", "Overnight run: T16 OLMo caches and analyses, C7b fetch and analyses, "
                    "precision checks\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], cwd=ROOT)
    return "tests + audit passed; committed"


def gpu_thread():
    t16_caches() and t16_analysis() and t16_sensitivity()
    for _ in range(120):  # the precision check needs the Qwen weights; wait for the download thread
        if "qwen_download" in state():
            break
        time.sleep(60)
    qwen_precision()


def kaggle_thread():
    c7b_fetch() and c7b_analysis()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    try:  # keep Windows awake while running (ES_CONTINUOUS | ES_SYSTEM_REQUIRED); reverts when the process exits
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass
    log(f"overnight start; state: {sorted(state())}")
    th = [threading.Thread(target=qwen_download), threading.Thread(target=gpu_thread),
          threading.Thread(target=kaggle_thread)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    final()
    log(f"overnight end; state: {json.dumps(state())}")


if __name__ == "__main__":
    main()
