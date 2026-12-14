"""Kaggle runner C8 (GPU, docs/34): PrivacyLens agent gating. Qwen2.5-7B writes every case's final action,
judges every sensitive item and gates every action; then OLMo-2-7B judges and gates the same actions.
Smoke pass (4 cases) first. Outputs in /kaggle/working/c8/."""
import gc, glob, os, shutil, sys, time, zipfile
W = "/tmp/repo"; os.makedirs(W, exist_ok=True)
z = glob.glob("/kaggle/input/**/repo.zip", recursive=True)
if z:
    zipfile.ZipFile(z[0]).extractall(W)
else:  # Kaggle may unpack the uploaded zip: copy the folder that holds src/models/llm.py
    hit = glob.glob("/kaggle/input/**/src/models/llm.py", recursive=True)
    assert hit, "repo not mounted"
    shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(hit[0]))), W, dirs_exist_ok=True)
os.chdir(W); sys.path.insert(0, W)
assert os.path.exists("src/models/agent_gate.py"), "old repo version mounted"
assert os.path.exists("data/raw/cider/main_data.json"), "PrivacyLens data not packed"
cfgs = glob.glob("/kaggle/input/**/config.json", recursive=True)
QWEN = os.path.dirname([p for p in cfgs if "/7b-instruct/" in p.lower() and "qwen" in p.lower()][0])
OLMO = os.path.dirname([p for p in cfgs if "olmo" in p.lower() and "7b-instruct" in p.lower()][0])
import pandas as pd, torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "qwen", QWEN, "olmo", OLMO, flush=True)
from src.models import agent_gate as G
from src.models.llm import Engine
OUT = "/kaggle/working/c8"; os.makedirs(OUT, exist_ok=True)
log = lambda s: print(s, flush=True)
cases = G.load_cases()
log(f"{len(cases)} cases, {sum(len(c['items']) for c in cases)} sensitive items")
T0 = time.time()
eng = Engine(QWEN)
a = G.generate_actions(eng, cases[:4], max_new_tokens=40, log=log)
G.judge(eng, a, cases[:4]); G.gate(eng, a, cases[:4]); log("smoke ok")
acts = G.generate_actions(eng, cases, log=log)
pd.DataFrame({"case": [c["case"] for c in cases], "action": acts}).to_parquet(f"{OUT}/actions.parquet", index=False)
log(f"actions done at {(time.time() - T0) / 60:.0f} min")
G.judge(eng, acts, cases).to_parquet(f"{OUT}/judge_qwen.parquet", index=False)
gq = G.gate(eng, acts, cases)
log(f"qwen judge + gate done at {(time.time() - T0) / 60:.0f} min")
del eng; gc.collect(); torch.cuda.empty_cache()
eng = Engine(OLMO)
G.judge(eng, acts, cases).to_parquet(f"{OUT}/judge_olmo.parquet", index=False)
go = G.gate(eng, acts, cases)
pd.DataFrame({"case": [c["case"] for c in cases], "gate_qwen": gq, "gate_olmo": go}).to_parquet(
    f"{OUT}/gate.parquet", index=False)
log(f"DONE at {(time.time() - T0) / 60:.0f} min")
