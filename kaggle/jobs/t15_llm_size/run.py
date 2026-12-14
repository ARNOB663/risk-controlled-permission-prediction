"""Kaggle runner T15 (GPU): model-size ablation. Cache Qwen2.5-{0.5,1.5,3}B-Instruct scores (ic + zs) for all
four datasets (7B is in T8). Smallest model first so partial results survive a timeout. Smoke pass per size."""
import gc, glob, os, shutil, sys, time, zipfile
DATASETS = ["wu_iqbal", "llm_health", "llm_chatbot", "cider"]
SIZES = ["0.5b", "1.5b", "3b"]
W = "/tmp/repo"; os.makedirs(W, exist_ok=True)
z = glob.glob("/kaggle/input/**/repo.zip", recursive=True)
if z:
    zipfile.ZipFile(z[0]).extractall(W)
else:  # Kaggle may unpack the uploaded zip: copy the folder that holds src/models/llm.py
    hit = glob.glob("/kaggle/input/**/src/models/llm.py", recursive=True)
    assert hit, "repo not mounted"
    shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(hit[0]))), W, dirs_exist_ok=True)
os.chdir(W); sys.path.insert(0, W)
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "gpus",
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
from src.models.llm import Engine, run
log = lambda s: print(s, flush=True)
for size in SIZES:
    cfg = [p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if f"/{size}-instruct/" in p.lower()]
    if not cfg:
        log(f"SKIP {size}: not mounted"); continue
    MODEL, OUT = os.path.dirname(cfg[0]), f"/kaggle/working/llm_cache_{size}"
    t = time.time()
    eng = Engine(MODEL)
    log(f"== {size}: {MODEL} loaded in {time.time() - t:.0f}s; kv_budget {eng.kv_budget}")
    for v in ("ic", "zs"):
        run(DATASETS[0], v, MODEL, OUT, limit_users=3, eng=eng, log=log)
    log(f"smoke ok {size}")
    for ds in DATASETS:
        for v in ("zs", "ic"):
            try:
                run(ds, v, MODEL, OUT, eng=eng, log=log)
            except Exception as e:  # keep going: one failure must not lose the other datasets
                log(f"FAILED {size} {ds}/{v}: {type(e).__name__}: {e}")
    del eng; gc.collect(); torch.cuda.empty_cache()
    log(f"DONE {size}")
log("DONE")
