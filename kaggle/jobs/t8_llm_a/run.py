"""Kaggle runner T8 (GPU): cache Qwen2.5-7B-Instruct scores (ic + zs) for DATASETS. Smoke pass first."""
import glob, os, shutil, sys, time, zipfile
DATASETS = ["wu_iqbal", "llm_health"]
W = "/tmp/repo"; os.makedirs(W, exist_ok=True)
print("inputs:", sorted(glob.glob("/kaggle/input/*/*"))[:20], flush=True)
z = glob.glob("/kaggle/input/**/repo.zip", recursive=True)
if z:
    zipfile.ZipFile(z[0]).extractall(W)
else:  # Kaggle may unpack the uploaded zip: copy the folder that holds src/models/llm.py
    hit = glob.glob("/kaggle/input/**/src/models/llm.py", recursive=True)
    assert hit, "repo not mounted"
    shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(hit[0]))), W, dirs_exist_ok=True)
os.chdir(W); sys.path.insert(0, W)
cfg = [p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if "7b-instruct" in p.lower()]
assert cfg, "Qwen2.5-7B-Instruct not mounted"
MODEL = os.path.dirname(cfg[0])
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "gpus",
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "model", MODEL, flush=True)
from src.models.llm import Engine, run
OUT = "/kaggle/working/llm_cache"
log = lambda s: print(s, flush=True)
t = time.time()
eng = Engine(MODEL)
log(f"model loaded in {time.time() - t:.0f}s; kv_budget {eng.kv_budget}")
for ds in DATASETS:
    for v in ("ic", "zs"):
        run(ds, v, MODEL, OUT, limit_users=3, eng=eng, log=log)
log("smoke ok")
for ds in DATASETS:
    for v in ("zs", "ic"):
        run(ds, v, MODEL, OUT, eng=eng, log=log)
log("DONE")
