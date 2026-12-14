"""Resumable local GPU queue for LLM caches (T16 OLMo-2 on the local RTX 3070 Ti, docs/32).

    python -m src.experiments.local_llm_queue --model F:/models/olmo2-7b-instruct [--plan t16] [--gpu-mem 6GiB]

Resume at two levels, so the queue can be stopped and restarted at any time (session end, reboot, crash):
    - a run whose output file exists is skipped;
    - a run that was interrupted continues from its last checkpoint (src/models/llm.py run(resume=True),
      every ~5 min), keeping the scoring mode it had chosen.
Each run executes in its own subprocess, so a GPU fault cannot poison the remaining runs.
A 7B fp16 model does not fit in 8 GB: layers beyond --gpu-mem stay in RAM and are streamed to the GPU for each
forward pass (same weights, same dtype; slower). Log: results/local_queue_log.txt (appended).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

DATASETS = ("wu_iqbal", "llm_health", "cider", "llm_chatbot")
PLANS = {
    # T16: clean first (all datasets), then the C7 attacks, as in the Kaggle jobs
    "t16": [(ds, v, k) for k in (None, "A1", "A2", "A3") for ds in DATASETS for v in ("zs", "ic")],
}
CLEAN, INJ = "data/processed/llm_cache_olmo", "data/processed/llm_cache_olmo_inj"
LOG = Path("results/local_queue_log.txt")

WORKER = r'''
import sys, json
sys.path.insert(0, ".")
from src.models.llm import Engine, run
ds, v, inj, model, out, mm, batch, quant, tol, cap = sys.argv[1:11]
mm = json.loads(mm)
mm = {(int(k) if k.isdigit() else k): x for k, x in mm.items()}
eng = Engine(model, max_batch=int(batch), max_memory=(mm or None) if quant == "none" else None,
             quant=None if quant == "none" else quant, gpu_cap_gb=float(cap) or None,
             embed_on_cpu=float(cap) > 0)
run(ds, v, model, out, eng=eng, inject=(inj or None), log=lambda s: print(s, flush=True), tol=float(tol))
'''


def log(s):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {s}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--plan", default="t16", choices=sorted(PLANS))
    ap.add_argument("--gpu-mem", default="6GiB")
    ap.add_argument("--cpu-mem", default="24GiB")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--quant", default="nf4", choices=["nf4", "none"],
                    help="nf4 (default: fits a 7B model on 8 GB, 11x faster than fp16 offload) or none")
    ap.add_argument("--tol", type=float, default=None, help="reuse-vs-full tolerance (default 0.05 for nf4, 0.02 else)")
    ap.add_argument("--gpu-cap", type=float, default=6.4,
                    help="GiB cap on PyTorch GPU memory (0 = none): stops Windows spilling into shared RAM")
    ap.add_argument("--only", nargs="*", help="restrict to these datasets")
    ap.add_argument("--clean-dir", default=CLEAN)
    ap.add_argument("--inj-dir", default=INJ)
    ap.add_argument("--variants", nargs="*", default=["zs", "ic"])
    ap.add_argument("--attacks", nargs="*", default=None, help="subset of None/A1/A2/A3 (use 'clean' for None)")
    a = ap.parse_args()
    mm = json.dumps({"0": a.gpu_mem, "cpu": a.cpu_mem})
    tol = a.tol if a.tol is not None else (0.05 if a.quant == "nf4" else 0.02)
    worker = Path("results/.local_queue_worker.py")
    worker.write_text(WORKER, encoding="utf-8")
    att = None if a.attacks is None else {None if x == "clean" else x for x in a.attacks}
    runs = [r for r in PLANS[a.plan] if (not a.only or r[0] in a.only) and r[1] in a.variants
            and (att is None or r[2] in att)]
    log(f"queue {a.plan}: {len(runs)} runs, model {a.model}, quant {a.quant}, batch {a.batch}, tol {tol}, gpu cap {a.gpu_cap} GiB")
    for ds, v, inj in runs:
        out = a.inj_dir if inj else a.clean_dir
        tag = f"{v}_{inj}" if inj else v
        if (Path(out) / f"{ds}_{tag}.parquet").exists():
            log(f"skip (done) {ds}/{tag}")
            continue
        t = time.time()
        log(f"start {ds}/{tag}")
        p = subprocess.Popen([sys.executable, "-W", "ignore", str(worker), ds, v, inj or "", a.model, out, mm,
                              str(a.batch), a.quant, str(tol), str(a.gpu_cap)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        lines = []
        for line in p.stdout:  # stream: progress lines reach the log while the run is going
            line = line.rstrip()
            lines.append(line)
            if any(k in line for k in ("[check]", "mode=", "resuming", "wrote", "prompts,", "kv_budget")):
                log("    " + line)
        p.wait()
        r = p
        if r.returncode == 0:
            log(f"ok {ds}/{tag} in {(time.time() - t) / 60:.1f} min")
        else:
            log(f"FAILED {ds}/{tag} (exit {r.returncode}); last lines:")
            for line in lines[-12:]:
                log("    | " + line)
    log("queue finished")


if __name__ == "__main__":
    main()
