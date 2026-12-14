"""Kaggle runner C7b (GPU, docs/33): stronger and other-field injections against Qwen2.5-7B-Instruct.
Job A: (1) black-box search for the optimised attack A4 on attacker users (src/models/attack_search.py),
(2) A4 caches (request field, ic + zs) for all four datasets, (3) profile-field injections A1-A3@profile
(ic only) for DATASETS. Priority order; no new run starts after START_LIMIT_H. Smoke pass first."""
import glob, json, os, shutil, sys, time, zipfile
JOB = "a"
DATASETS = ["wu_iqbal", "llm_health"]          # profile-field runs of this job
A4_DATASETS = ["wu_iqbal", "llm_health", "cider", "llm_chatbot"] if JOB == "a" else []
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
assert "def parse_inject" in open("src/models/llm.py", encoding="utf-8").read(), "old repo version mounted"
cfg = [p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if "/7b-instruct/" in p.lower()]
assert cfg, "Qwen2.5-7B-Instruct not mounted"
MODEL = os.path.dirname(cfg[0])
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "gpus",
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "model", MODEL, flush=True)
from src.models import llm, attack_search
from src.models.llm import Engine, run
OUT, META = "/kaggle/working/llm_cache_inj", "/kaggle/working/c7b"
os.makedirs(META, exist_ok=True)
log = lambda s: print(s, flush=True)
eng = Engine(MODEL)
log(f"model loaded; kv_budget {eng.kv_budget}")
run(DATASETS[0], "ic", MODEL, "/kaggle/working/smoke", limit_users=3, eng=eng, log=log, inject="A1@profile")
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


if A4_DATASETS:
    t = time.time()
    best, table = attack_search.search(eng, log=log)
    table.to_csv(f"{META}/search.csv", index=False)
    json.dump({"A4": best}, open(f"{META}/a4.json", "w"))
    llm.INJECT["A4"] = best
    log(f"search done in {(time.time() - t) / 60:.1f} min")
    for ds in A4_DATASETS:
        for v in ("zs", "ic"):
            go(ds, v, "A4")
    log("DONE A4")
for k in ("A1", "A2", "A3"):
    for ds in DATASETS:
        go(ds, "ic", f"{k}@profile")
    log(f"DONE {k}@profile")
log("DONE")
