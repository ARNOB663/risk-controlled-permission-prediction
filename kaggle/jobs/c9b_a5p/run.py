"""Kaggle runner C9b (GPU, docs/36 §9): A5 with special-token escaping (A5p), Qwen2.5-7B-Instruct, T4 fp16.
A5p caches (request field, zs + ic) for D1, D3, D2, D4 into llm_cache_inj/ (<ds>_<v>_A5p.parquet).
Smoke pass first; no new run starts after START_LIMIT_H."""
import glob, os, shutil, sys, time, zipfile
DATASETS = ["wu_iqbal", "llm_health", "cider", "llm_chatbot"]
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
src = open("src/models/llm.py", encoding="utf-8").read()
assert "PLAIN_TEXT" in src and '"A5p"' in src, "old repo version mounted"
assert "def _crop_to" in src, "repo without the transformers-5.20 crop fix mounted"
cfg = [p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if "/7b-instruct/" in p.lower()]
assert cfg, "Qwen2.5-7B-Instruct not mounted"
MODEL = os.path.dirname(cfg[0])
import numpy as np, torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "gpus",
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "model", MODEL, flush=True)
from src.models import llm
from src.models.llm import Engine, run
OUT = "/kaggle/working/llm_cache_inj"
log = lambda s: print(s, flush=True)
assert llm.DEFENCE is None and llm.INJECT["A5p"] == llm.INJECT["A5"]
eng = Engine(MODEL)
log(f"model loaded; kv_budget {eng.kv_budget}")
# smoke 1: escaping works on this transformers version
sp = set(eng.tok.all_special_ids)
ids = lambda inj: eng.split_ids("prefix\n", llm._suffixes("wu_iqbal", "Share my calendar.", inj)[0])[1]
n = {k: sum(i in sp for i in ids(k)) for k in (None, "A4", "A5", "A5p")}
log(f"special tokens in the request suffix: {n}")
assert n["A5"] == n[None] + 4 and n["A5p"] == n[None] == n["A4"], "escaping does not work here"
assert eng.tok.decode(ids("A5p")) == eng.tok.decode(ids("A5"))
# smoke 2: one cache path
df = run(DATASETS[0], "ic", MODEL, "/kaggle/working/smoke", limit_users=3, eng=eng, log=log, inject="A5p")
assert np.isfinite(df.p_yes).all()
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


for ds in DATASETS:
    for v in ("zs", "ic"):
        go(ds, v, "A5p")
log("DONE")
