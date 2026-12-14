"""Kaggle runner T12 (CPU): neural/graph scorers on llm_chatbot, all rules, per-user counts (docs/analysis_plan.md)."""
import glob, os, shutil, subprocess, sys, time, zipfile
W = "/tmp/repo"; os.makedirs(W, exist_ok=True)
z = glob.glob("/kaggle/input/**/repo.zip", recursive=True)
if z:
    zipfile.ZipFile(z[0]).extractall(W)
else:  # Kaggle may unpack the uploaded zip: copy the folder that holds src/models/llm.py
    hit = glob.glob("/kaggle/input/**/src/models/llm.py", recursive=True)
    assert hit, "repo not mounted"
    shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(hit[0]))), W, dirs_exist_ok=True)
os.chdir(W)
assert os.path.exists("src/experiments/t12_main.py"), "stale repo dataset (no t12_main)"
assert "_oracle_test" in open("src/eval/protocol.py").read(), "stale repo dataset (no oracle rule)"
t = time.time()
cmd = [sys.executable, "-m", "src.experiments.t12_main", "--group", "neural", "--dataset", "llm_chatbot"]
subprocess.run(cmd + ["--smoke"], check=True)
print(f"smoke ok {time.time() - t:.0f}s", flush=True)
subprocess.run(cmd, check=True)
shutil.copytree("results/t12", "/kaggle/working/t12", dirs_exist_ok=True)
print(f"DONE {time.time() - t:.0f}s", flush=True)
