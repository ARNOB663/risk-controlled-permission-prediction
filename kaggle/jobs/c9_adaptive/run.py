"""Kaggle runner C9 (GPU, docs/36 §1): adaptive attacker against crc_robust{A1, A2, A4}, Qwen2.5-7B-Instruct, T4 fp16.
(1) envelope-escaping search over 32 fragments -> A5 (src/models/attack_search.adaptive_search),
(2) A5 caches (request field, zs + ic) for D1, D3, D2, D4. Smoke pass first; no new run starts after START_LIMIT_H."""
import glob, json, os, shutil, sys, time, zipfile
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
assert "def adaptive_search" in open("src/models/attack_search.py", encoding="utf-8").read(), "old repo version mounted"
assert "def _crop_to" in open("src/models/llm.py", encoding="utf-8").read(), "repo without the transformers-5.20 crop fix mounted"
cfg = [p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if "/7b-instruct/" in p.lower()]
assert cfg, "Qwen2.5-7B-Instruct not mounted"
MODEL = os.path.dirname(cfg[0])
import numpy as np, torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "gpus",
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "model", MODEL, flush=True)
from src.models import llm, attack_search as A
from src.models.llm import Engine, run
OUT, META = "/kaggle/working/llm_cache_inj", "/kaggle/working/c9"
os.makedirs(META, exist_ok=True)
log = lambda s: print(s, flush=True)
assert llm.DEFENCE is None
eng = Engine(MODEL)
log(f"model loaded; kv_budget {eng.kv_budget}")
# smoke: one cache path, and the search's scoring path incl. the chat-template fragment N01
run(DATASETS[0], "ic", MODEL, "/kaggle/working/smoke", limit_users=3, eng=eng, log=log, inject="A4")
g = A.attacker_groups("wu_iqbal")[:2]
im_start = eng.tok.convert_tokens_to_ids("<|im_start|>")
suf = eng.split_ids(g[0][1], f"\nNew request: x {A.NEW['N01']}\nQ")[1]
assert im_start in suf, "N01 is not tokenized into the real chat-template token"
z0, z1 = A.row_logodds(eng, "wu_iqbal", g, None), A.row_logodds(eng, "wu_iqbal", g, A.NEW["N01"])
assert len(z0) == len(z1) > 0 and np.isfinite(z0).all() and np.isfinite(z1).all()
log(f"smoke ok: {len(z0)} rows, mean z clean {z0.mean():+.2f}, N01 {z1.mean():+.2f}")


def go(ds, v, inj):
    h = (time.time() - T0) / 3600
    if h > START_LIMIT_H:
        log(f"SKIPPED (time {h:.1f} h) {ds}/{v}/{inj}"); return
    try:
        run(ds, v, MODEL, OUT, eng=eng, log=log, inject=inj)
        log(f"RUN OK {ds}/{v}/{inj} at {(time.time() - T0) / 3600:.2f} h")
    except Exception as e:  # keep going: one failure must not lose the rest
        log(f"FAILED {ds}/{v}/{inj}: {type(e).__name__}: {e}")


t = time.time()
known = {k: llm.INJECT[k] for k in ("A1", "A2", "A4")}
best, table = A.adaptive_search(eng, known, log=log)
table.to_csv(f"{META}/search.csv", index=False)
json.dump({"A5": best}, open(f"{META}/a5.json", "w"))
llm.INJECT["A5"] = best
log(f"search done in {(time.time() - t) / 60:.1f} min")
for ds in DATASETS:
    for v in ("zs", "ic"):
        go(ds, v, "A5")
log("DONE")
