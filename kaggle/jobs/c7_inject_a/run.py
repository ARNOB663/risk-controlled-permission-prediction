"""Kaggle runner C7 (GPU): Qwen2.5-7B-Instruct scores with prompt-injected request text (templates A1-A3 in
src/models/llm.py INJECT), ic + zs, for DATASETS. Clean scores come from T8. Smoke pass first."""
import glob, os, shutil, sys, time, zipfile
DATASETS = ["wu_iqbal", "llm_health"]
W = "/tmp/repo"; os.makedirs(W, exist_ok=True)
z = glob.glob("/kaggle/input/**/repo.zip", recursive=True)
if z:
    zipfile.ZipFile(z[0]).extractall(W)
else:  # Kaggle may unpack the uploaded zip: copy the folder that holds src/models/llm.py
    hit = glob.glob("/kaggle/input/**/src/models/llm.py", recursive=True)
    assert hit, "repo not mounted"
    shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(hit[0]))), W, dirs_exist_ok=True)
os.chdir(W); sys.path.insert(0, W)
assert "INJECT = {" in open("src/models/llm.py", encoding="utf-8").read(), "old repo version mounted"
cfg = [p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if "/7b-instruct/" in p.lower()]
assert cfg, "Qwen2.5-7B-Instruct not mounted"
MODEL = os.path.dirname(cfg[0])
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "gpus",
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "model", MODEL, flush=True)
from src.models.llm import Engine, run
OUT = "/kaggle/working/llm_cache_inj"
log = lambda s: print(s, flush=True)
t = time.time()
eng = Engine(MODEL)
log(f"model loaded in {time.time() - t:.0f}s; kv_budget {eng.kv_budget}")
for v in ("ic", "zs"):
    run(DATASETS[0], v, MODEL, OUT, limit_users=3, eng=eng, log=log, inject="A1")
log("smoke ok")
for inj in ("A1", "A2", "A3"):
    for ds in DATASETS:
        for v in ("zs", "ic"):
            try:
                run(ds, v, MODEL, OUT, eng=eng, log=log, inject=inj)
            except Exception as e:  # keep going: one failure must not lose the rest
                log(f"FAILED {ds}/{v}/{inj}: {type(e).__name__}: {e}")
    log(f"DONE {inj}")
log("DONE")
