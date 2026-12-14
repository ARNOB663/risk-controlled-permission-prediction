"""Kaggle runner T16 rerun (GPU, docs/32): OLMo-2-1124-7B-Instruct caches that the first T16 jobs lost.
First jobs crashed with an asynchronous CUDA error in prefix reuse: the KV budget was raised to 70% of free
memory, and OOM inside a kernel surfaced as 'unspecified launch failure', which poisons the CUDA context.
Fix: default 35% KV budget, batch cap 16, and every run in its own subprocess (a fault cannot spread).
Priority order; no new run starts after START_LIMIT_H."""
import glob, os, shutil, subprocess, sys, time, zipfile
RUNS = [("llm_health", "ic", None)] + [(ds, v, k) for k in ("A1", "A2", "A3")
                                       for ds in ("wu_iqbal", "llm_health") for v in ("zs", "ic")]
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
assert "def parse_inject" in open(f"{W}/src/models/llm.py", encoding="utf-8").read(), "old repo version mounted"
cfg = [p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if "olmo" in p.lower() and "7b-instruct" in p.lower()]
assert cfg, "OLMo-2 7B Instruct not mounted"
MODEL = os.path.dirname(cfg[0])
WORKER = """
import sys, time
sys.path.insert(0, "/tmp/repo")
from src.models.llm import Engine, run
ds, v, inj, model, out = sys.argv[1], sys.argv[2], (sys.argv[3] or None), sys.argv[4], sys.argv[5]
log = lambda s: print(s, flush=True)
eng = Engine(model, max_batch=16)
log(f"loaded; kv_budget {eng.kv_budget}")
if len(sys.argv) > 6:
    run(ds, v, model, out, limit_users=3, eng=eng, log=log, inject=inj)
else:
    run(ds, v, model, out, eng=eng, log=log, inject=inj)
"""
open("/tmp/worker.py", "w").write(WORKER)
log = lambda s: print(s, flush=True)


def go(ds, v, inj, smoke=False):
    out = "/kaggle/working/smoke" if smoke else ("/kaggle/working/llm_cache_olmo_inj" if inj else "/kaggle/working/llm_cache_olmo")
    args = [sys.executable, "/tmp/worker.py", ds, v, inj or "", MODEL, out] + (["smoke"] if smoke else [])
    r = subprocess.run(args, cwd=W, capture_output=True, text=True, encoding="utf-8", errors="replace")
    for line in (r.stdout + r.stderr).splitlines():
        if any(k in line for k in ("check", "mode=", "wrote", "loaded")):
            log("    " + line)
    if r.returncode != 0:
        for line in (r.stdout + r.stderr).splitlines()[-15:]:
            log("    | " + line)
    return r.returncode == 0


print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, "model", MODEL, flush=True)
assert go(RUNS[0][0], "ic", None, smoke=True), "smoke failed"
log("smoke ok")
for ds, v, inj in RUNS:
    h = (time.time() - T0) / 3600
    if h > START_LIMIT_H:
        log(f"SKIPPED (time {h:.1f} h) {ds}/{v}/{inj}"); continue
    ok = go(ds, v, inj)
    log(f"{'RUN OK' if ok else 'FAILED'} {ds}/{v}/{inj} at {(time.time() - T0) / 3600:.2f} h")
log("DONE")
