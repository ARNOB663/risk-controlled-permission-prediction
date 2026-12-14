"""Kaggle runner T17b (GPU, docs/36 §3, I-4): the Qwen3-8B (thinking) half of T17, skipped for time in T17.
Same code path and settings as T17 (src/models/iqbal.py): T=0.6 / top-p 0.95 / top-k 20, thought capped at 2048
tokens, T4 fp16, IC first (I-4 compares IC with IC), then IC+CF. Multi-session: any *.partial.jsonl or finished
parquet found under /kaggle/input (an earlier version's output added as a source) is copied into the output folder
first, so a run continues where the last session stopped. No new chunk-run starts after START_LIMIT_H."""
import gc, glob, json, os, shutil, sys, time, zipfile
START_LIMIT_H = 10.5
STOP_H = 11.2  # no new chunk after this. Chunks of 8 users (one batch): T17 took about 28 min per 24 users
                # without thinking, so a thinking chunk of 8 should take well under 0.5 h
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
assert os.path.exists("src/models/iqbal.py") and "partial.jsonl" in open("src/models/iqbal.py", encoding="utf-8").read(), \
    "old repo version mounted"
cfgs = glob.glob("/kaggle/input/**/config.json", recursive=True)
Q3 = [os.path.dirname(p) for p in cfgs if "qwen-3" in p.lower() and "/8b/" in p.lower()]
assert Q3, f"model not mounted: {cfgs}"
import torch, transformers
assert torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (7, 0), "needs a T4-class GPU"
assert "deadline reached" in open("src/models/iqbal.py", encoding="utf-8").read(), "old repo version (no iqbal.run deadline)"
print("torch", torch.__version__, "transformers", transformers.__version__, "gpus",
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], Q3[0], flush=True)
from src.eval import protocol
from src.models import iqbal as Q
OUT = "/kaggle/working/t17"
os.makedirs(OUT, exist_ok=True)
log = lambda s: print(s, flush=True)
for f in glob.glob("/kaggle/input/**/t17/wu_iqbal_*qwen3think*", recursive=True):  # resume an earlier session
    if not os.path.exists(f"{OUT}/{os.path.basename(f)}"):
        shutil.copy(f, OUT); log(f"resume: copied {f}")
dec, users, _ = protocol.load("wu_iqbal")
hist = protocol.history_mask(dec)
cf = Q.cf_top_items(dec, users, hist)
json.dump(cf, open(f"{OUT}/cf_top5.json", "w"), indent=1)
log(f"CF top-5 ready ({len(cf)} users, {len(set(cf.values()))} distinct lists)")
SAMPLE3 = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
PLAN = [  # (model, thinking, sampling, max_batch, tag prefix)
    (Q3[0], True, SAMPLE3, 8, "qwen3think"),
]
for path, think, smp, mb, name in PLAN:
    if (time.time() - T0) / 3600 > START_LIMIT_H:
        log(f"SKIPPED {name}: time"); continue
    gen = Q.Generator(path, max_batch=mb)
    log(f"{name} loaded in {(time.time() - T0) / 60:.1f} min")
    try:
        s = Q.run(path, "ic", "/kaggle/working/smoke", think, smp, tag=f"ic_{name}", limit_users=2, gen=gen, log=log)
        found = (s.source != "missing").mean()
        log(f"smoke {name}: found share {found:.2f}, p_allow mean {s.p_allow.mean():.3f}")
        assert found > 0.5, "smoke: the model's output is not parseable for most keys"
    except Exception as e:
        log(f"SMOKE FAILED {name}: {type(e).__name__}: {e}")
        del gen; gc.collect(); torch.cuda.empty_cache(); continue
    for v in ("ic", "iccf"):
        if (time.time() - T0) / 3600 > START_LIMIT_H:
            log(f"SKIPPED {name}/{v}: time"); continue
        try:
            Q.run(path, v, OUT, think, smp, tag=f"{v}_{name}", gen=gen, log=log, cf=cf if v == "iccf" else None,
                  deadline=T0 + STOP_H * 3600, chunk=8)
            log(f"RUN OK {name}/{v} at {(time.time() - T0) / 3600:.2f} h")
        except Exception as e:
            log(f"FAILED {name}/{v}: {type(e).__name__}: {e}")
    del gen; gc.collect(); torch.cuda.empty_cache()
log("DONE")
