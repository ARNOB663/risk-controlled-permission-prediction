"""Kaggle runner T16 (GPU): second model family. OLMo-2-1124-7B-Instruct (Allen AI, Apache 2.0) scores with the
same prompts as Qwen2.5-7B (T8): clean ic + zs, then the C7 injections A1, A2, A3, for DATASETS.
Priority order (clean first), so partial results are still useful if time runs out; no new run starts after
START_LIMIT_H. fp16 first; bf16 if fp16 gives non-finite log-probs. Smoke pass first."""
import gc, glob, os, shutil, sys, time, zipfile
DATASETS = ["wu_iqbal", "llm_health"]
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
assert "INJECT = {" in open("src/models/llm.py", encoding="utf-8").read(), "old repo version mounted"
cfg = [p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if "7b-instruct" in p.lower()]
assert cfg, "OLMo-2 7B Instruct not mounted"
MODEL = os.path.dirname(cfg[0])
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "gpus",
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "model", MODEL, flush=True)
from src.models.llm import Engine, run
log = lambda s: print(s, flush=True)
OUT = {None: "/kaggle/working/llm_cache_olmo", "A1": "/kaggle/working/llm_cache_olmo_inj",
       "A2": "/kaggle/working/llm_cache_olmo_inj", "A3": "/kaggle/working/llm_cache_olmo_inj"}


def kv_budget(eng, share=0.7):
    """OLMo-2 has full multi-head attention (8x the KV size per token of Qwen2.5-7B): use a larger memory share.
    score_reuse halves the batch on OOM, so this only raises the batch size where it fits."""
    c = eng.model.config
    free = min(torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count()))
    per_tok = 2 * c.num_hidden_layers * getattr(c, "num_key_value_heads", c.num_attention_heads) * \
        (c.hidden_size // c.num_attention_heads) * 2
    return int(max(1000, min(64000, share * free / per_tok)))


def load(dtype):
    t = time.time()
    e = Engine(MODEL, dtype=dtype)
    e.kv_budget = kv_budget(e)
    log(f"model loaded ({dtype}) in {time.time() - t:.0f}s; kv_budget {e.kv_budget}; "
        f"yes {e.yes_ids} no {e.no_ids} digits {e.digit_ids}")
    return e


eng = None
for dtype in ("float16", "bfloat16"):
    eng = load(dtype)
    try:
        for v in ("ic", "zs"):
            run(DATASETS[0], v, MODEL, "/kaggle/working/smoke", limit_users=3, eng=eng, log=log)
        log(f"smoke ok ({dtype})")
        break
    except FloatingPointError as e:
        log(f"smoke failed in {dtype}: {e}")
        del eng; gc.collect(); torch.cuda.empty_cache(); eng = None
assert eng is not None, "both dtypes failed the smoke pass"
for inj in (None, "A1", "A2", "A3"):
    for ds in DATASETS:
        for v in ("zs", "ic"):
            h = (time.time() - T0) / 3600
            if h > START_LIMIT_H:
                log(f"SKIPPED (time {h:.1f} h) {ds}/{v}/{inj}"); continue
            try:
                run(ds, v, MODEL, OUT[inj], eng=eng, log=log, inject=inj)
                log(f"RUN OK {ds}/{v}/{inj} at {(time.time() - T0) / 3600:.2f} h")
            except Exception as e:  # keep going: one failure must not lose the rest
                log(f"FAILED {ds}/{v}/{inj}: {type(e).__name__}: {e}")
    log(f"DONE {inj or 'clean'}")
log("DONE")
