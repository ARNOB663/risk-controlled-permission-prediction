"""Kaggle runner T7b: neural/graph scorers through the per-user protocol on llm_chatbot."""
import glob, os, shutil, subprocess, sys, zipfile, time
W = "/tmp/repo"; os.makedirs(W, exist_ok=True)
z = glob.glob("/kaggle/input/**/repo.zip", recursive=True)
if z:
    zipfile.ZipFile(z[0]).extractall(W)
else:
    src = [p for p in glob.glob("/kaggle/input/**/src", recursive=True) if os.path.isdir(p)][0]
    shutil.copytree(os.path.dirname(src), W, dirs_exist_ok=True)
os.chdir(W)
t = time.time()
subprocess.run([sys.executable, "-m", "src.experiments.neural_protocol", "--dataset", "llm_chatbot", "--smoke"], check=True)
print(f"smoke ok {time.time()-t:.0f}s", flush=True)
subprocess.run([sys.executable, "-m", "src.experiments.neural_protocol", "--dataset", "llm_chatbot"], check=True)
shutil.copytree("results", "/kaggle/working/results", dirs_exist_ok=True)
print("DONE", flush=True)
