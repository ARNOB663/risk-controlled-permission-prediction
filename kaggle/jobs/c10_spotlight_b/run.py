"""Kaggle runner C10 spotlight, part b (GPU, docs/36 §2): the 4 in-context runs that rcpp-c10-spotlight skipped at its
time limit (ic A2, A3 on D1 + D3; its D1 ic A1 run fell back to full mode after a 0.055 reuse check and took 6.4 h).
Same defence, model and settings; newer code (crop fix). Everything below is the part-a runner.
Kaggle runner C10 (GPU, docs/36 §2): a prompt-level injection defence, Qwen2.5-7B-Instruct, T4 fp16.
Caches clean + A1..A4 (request field) under the defence, zs + ic, D1 + D3, into llm_cache_def_<DEF>/ with the
usual file names (so c7_injection --clean/--inj can read them). Smoke pass first; no new run after START_LIMIT_H."""
import glob, os, shutil, sys, time, zipfile
DEF = "spotlight"
DATASETS = ["wu_iqbal", "llm_health"]
ATTACKS = ["A2", "A3"]  # part b: the known set first, then held-out A3
START_LIMIT_H = 10.5
T0 = time.time()
W = "/tmp/repo"; os.makedirs(W, exist_ok=True)
z = glob.glob("/kaggle/input/**/repo.zip", recursive=True)
if z:
    zipfile.ZipFile(z[0]).extractall(W)
else:  # Kaggle may unpack the uploaded zip: copy the folder that holds src/models/llm.py
    hit = glob.glob("/kaggle/input/**/src/models/llm.py", recursive=True)
    assert hit, "repo not mounted"
    shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(hit[0]))), W, dirs_exist_ok=True)
os.chdir(W); sys.path.insert(0, W)
print(open("CODE_VERSION.txt").read() if os.path.exists("CODE_VERSION.txt") else "CODE_VERSION.txt missing", flush=True)
assert "DEFENCE_SYSTEM" in open("src/models/llm.py", encoding="utf-8").read(), "old repo version mounted"
assert "def _crop_to" in open("src/models/llm.py", encoding="utf-8").read(), "repo without the transformers-5.20 crop fix mounted"
cfg = [p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if "/7b-instruct/" in p.lower()]
assert cfg, "Qwen2.5-7B-Instruct not mounted"
MODEL = os.path.dirname(cfg[0])
import numpy as np, torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "gpus",
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "model", MODEL, flush=True)
from src.models import llm
from src.models.llm import Engine, run
llm.DEFENCE = DEF
OUT = f"/kaggle/working/llm_cache_def_{DEF}"
log = lambda s: print(s, flush=True)
log(f"defence {DEF}; system prompt: {llm.system_prompt()!r}")
eng = Engine(MODEL)
log(f"model loaded; kv_budget {eng.kv_budget}")
df = run(DATASETS[0], "ic", MODEL, "/kaggle/working/smoke", limit_users=3, eng=eng, log=log, inject="A2")
assert (df.defence == DEF).all() and np.isfinite(df.p_yes).all()
log("smoke ok")


def go(ds, v, inj):
    h = (time.time() - T0) / 3600
    if h > START_LIMIT_H:
        log(f"SKIPPED (time {h:.1f} h) {ds}/{v}/{inj}"); return
    try:
        run(ds, v, MODEL, OUT, eng=eng, log=log, inject=inj)
        log(f"RUN OK {ds}/{v}/{inj} at {(time.time() - T0) / 3600:.2f} h")
    except Exception as e:  # keep going: one failure must not lose the rest
        log(f"FAILED {ds}/{v}/{inj}: {type(e).__name__}: {e}")


for inj in ATTACKS:          # in-context only (part a has every zero-shot run)
    for ds in DATASETS:
        go(ds, "ic", inj)
log("DONE")
