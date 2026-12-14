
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
