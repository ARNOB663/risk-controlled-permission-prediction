"""Kaggle runner T18 (GPU, docs/36 §4): Qwen2.5-14B-Instruct in NF4 (4-bit weights; fp16 does not fit 2xT4 with a
KV cache). Smoke + speed measurement first, then caches in priority order: clean D1, clean D3 (zs + ic), A4 ic D1,
A4 ic D3, then clean D2, clean D4 if time allows (the pre-registered cut: D1 + D3 first). Reuse tolerance 0.05 as
for NF4 in T16. No new run starts after START_LIMIT_H; every run resumes from its checkpoint."""
import glob, os, shutil, sys, time, zipfile
START_LIMIT_H = 10.5
T0 = time.time()
W = "/tmp/repo"; os.makedirs(W, exist_ok=True)
z = glob.glob("/kaggle/input/**/repo.zip", recursive=True)
if z:
    zipfile.ZipFile(z[0]).extractall(W)
else:
    hit = glob.glob("/kaggle/input/**/src/models/llm.py", recursive=True)
    assert hit, "repo not mounted"
    shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(hit[0]))), W, dirs_exist_ok=True)
os.chdir(W); sys.path.insert(0, W)
print(open("CODE_VERSION.txt").read() if os.path.exists("CODE_VERSION.txt") else "CODE_VERSION.txt missing", flush=True)
assert "def _crop_to" in open("src/models/llm.py", encoding="utf-8").read(), "repo without the crop fix mounted"
cfg = [p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if "/14b-instruct/" in p.lower()]
assert cfg, "Qwen2.5-14B-Instruct not mounted"
MODEL = os.path.dirname(cfg[0])
import importlib.util, subprocess
if importlib.util.find_spec("bitsandbytes") is None:  # the 2026-12 Kaggle image (py3.13) no longer ships it (try 1)
    whl = glob.glob("/kaggle/input/**/bitsandbytes-*.whl", recursive=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *(whl[:1] or ["bitsandbytes>=0.45"])], check=True)
import torch, transformers
import bitsandbytes  # noqa: F401  (fails fast if the install did not work)
print("torch", torch.__version__, "transformers", transformers.__version__, "bnb", bitsandbytes.__version__, "gpus",
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "model", MODEL, flush=True)
from src.models.llm import Engine, run
OUT = "/kaggle/working/llm_cache_q14"
log = lambda s: print(s, flush=True)
eng = Engine(MODEL, quant="nf4")
log(f"model loaded in {(time.time() - T0) / 60:.1f} min; kv_budget {eng.kv_budget}; "
    f"gpu mem {torch.cuda.memory_allocated(0) / 2**30:.1f} GiB")
t = time.time()
s = run("wu_iqbal", "ic", MODEL, "/kaggle/working/smoke", limit_users=5, eng=eng, log=log, tol=0.05)
rate = (time.time() - t) / len(s)
log(f"smoke ok: {len(s)} prompts, {rate:.3f} s/prompt (in-context, incl. check)")
PLAN = [("wu_iqbal", "zs", None), ("wu_iqbal", "ic", None), ("llm_health", "zs", None), ("llm_health", "ic", None),
        ("wu_iqbal", "ic", "A4"), ("llm_health", "ic", "A4"),
        ("cider", "zs", None), ("cider", "ic", None), ("llm_chatbot", "zs", None), ("llm_chatbot", "ic", None)]
for ds, v, inj in PLAN:
    h = (time.time() - T0) / 3600
    if h > START_LIMIT_H:
        log(f"SKIPPED (time {h:.1f} h) {ds}/{v}/{inj}"); continue
    try:
        run(ds, v, MODEL, OUT, eng=eng, log=log, inject=inj, tol=0.05)
        log(f"RUN OK {ds}/{v}/{inj} at {(time.time() - T0) / 3600:.2f} h")
    except Exception as e:
        log(f"FAILED {ds}/{v}/{inj}: {type(e).__name__}: {e}")
log("DONE")
