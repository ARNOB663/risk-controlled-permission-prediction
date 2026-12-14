"""Kaggle runner T18b (GPU, docs/36 §4 / §8): Qwen2.5-14B-Instruct NF4, the part T18 did not reach.
T18 finished D1 clean only (3.3 s/prompt). Plan: clean D3 zs + ic (S-1, S-2). A4 ic D3 (S-3) runs in parallel
as T18c (kaggle/jobs/t18c_qwen14b_a4), because both together (about 15 h) do not fit one 12 h session.
Time handling (T18 lesson): a smoke pass on D3 measures s/prompt and logs the predicted time of each run. No run
is skipped: llm.run(deadline=...) checkpoints and stops cleanly at HARD_H, and a follow-up session resumes from
the checkpoint (add this job's output as a source; *.partial.parquet files under /kaggle/input are copied in).
Fails fast if the GPU is not T4-class (compute capability >= 7.0): NF4 here computes in bfloat16.
Same model, settings and reuse tolerance 0.05 as T18."""
import glob, os, shutil, sys, time, zipfile
HARD_H = 11.3  # Kaggle stops a session at 12 h; no new group starts after this (a group takes minutes)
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
_src = open("src/models/llm.py", encoding="utf-8").read()
assert "def _crop_to" in _src and "deadline reached" in _src, "old repo version mounted (needs the crop fix and llm.run deadline)"
cfg = [p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if "/14b-instruct/" in p.lower()]
assert cfg, "Qwen2.5-14B-Instruct not mounted"
MODEL = os.path.dirname(cfg[0])
import importlib.util, subprocess
if importlib.util.find_spec("bitsandbytes") is None:  # the 2026-12 Kaggle image (py3.13) no longer ships it (try 1)
    whl = glob.glob("/kaggle/input/**/bitsandbytes-*.whl", recursive=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *(whl[:1] or ["bitsandbytes>=0.45"])], check=True)
import torch, transformers
assert torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (7, 0), f"needs a T4-class GPU, got {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU'}"
import bitsandbytes  # noqa: F401  (fails fast if the install did not work)
print("torch", torch.__version__, "transformers", transformers.__version__, "bnb", bitsandbytes.__version__, "gpus",
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "model", MODEL, flush=True)
from src.models.llm import Engine, run
OUT = "/kaggle/working/llm_cache_q14"
log = lambda s: print(s, flush=True)
os.makedirs(OUT, exist_ok=True)
CKPT = "rcpp-t18b-ckpt"  # a private dataset holding an earlier session's checkpoint (needed across accounts)
for f in glob.glob("/kaggle/input/**/*.parquet", recursive=True):  # resume an earlier session
    if (f"/{os.path.basename(OUT)}/" in f or CKPT in f) and not os.path.exists(f"{OUT}/{os.path.basename(f)}"):
        shutil.copy(f, OUT); log(f"resume: copied {f}")
eng = Engine(MODEL, quant="nf4")
log(f"model loaded in {(time.time() - T0) / 60:.1f} min; kv_budget {eng.kv_budget}; "
    f"gpu mem {torch.cuda.memory_allocated(0) / 2**30:.1f} GiB")
from src.models import llm
from src.eval import protocol


def n_prompts(ds, v, inj):
    dec, users, _ = protocol.load(ds)
    return sum(len(g[2]) for g in llm.build_groups(ds, v, dec, users, protocol.history_mask(dec), None, inj))


t = time.time()
s = run("llm_health", "ic", MODEL, "/kaggle/working/smoke", limit_users=30, eng=eng, log=log, tol=0.05)
rate = (time.time() - t) / len(s)
log(f"smoke ok: {len(s)} prompts, {rate:.3f} s/prompt (D3 in-context, incl. check)")
PLAN = [("llm_health", "zs", None), ("llm_health", "ic", None)]
for ds, v, inj in PLAN:
    n = n_prompts(ds, v, inj)
    h, pred = (time.time() - T0) / 3600, n * rate * 1.15 / 3600
    log(f"START {ds}/{v}/{inj}: {n} prompts, predicted {pred:.1f} h at {h:.1f} h elapsed"
        + (" (will not finish this session; it checkpoints at the deadline)" if h + pred > HARD_H else ""))
    try:
        run(ds, v, MODEL, OUT, eng=eng, log=log, inject=inj, tol=0.05, deadline=T0 + HARD_H * 3600)
        log(f"RUN OK {ds}/{v}/{inj} at {(time.time() - T0) / 3600:.2f} h")
    except TimeoutError as e:
        log(f"STOPPED AT DEADLINE {ds}/{v}/{inj}: {e} -> resume in a follow-up session"); break
    except Exception as e:
        log(f"FAILED {ds}/{v}/{inj}: {type(e).__name__}: {e}")
log("DONE")
