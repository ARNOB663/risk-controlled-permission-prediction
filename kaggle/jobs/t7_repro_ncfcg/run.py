"""Kaggle runner for T7 (rcpp thesis): NCF-CG reproduction on its own protocol."""
import glob, os, shutil, subprocess, sys, zipfile, time
W = "/tmp/repo"
os.makedirs(W, exist_ok=True)
z = glob.glob("/kaggle/input/**/repo.zip", recursive=True)
if z:
    zipfile.ZipFile(z[0]).extractall(W)
else:  # Kaggle may have auto-extracted the zip
    src = [p for p in glob.glob("/kaggle/input/**/src", recursive=True) if os.path.isdir(p)][0]
    shutil.copytree(os.path.dirname(src), W, dirs_exist_ok=True)
os.chdir(W)
print("files:", sorted(os.listdir(W)), flush=True)
t = time.time()
subprocess.run([sys.executable, "-m", "src.experiments.repro_ncfcg", "--smoke"], check=True)  # fail fast
print(f"smoke ok in {time.time()-t:.0f}s", flush=True)
for stop in ["loss", "acc"]:
    t = time.time()
    subprocess.run([sys.executable, "-m", "src.experiments.repro_ncfcg", "--stop_on", stop], check=True)
    print(f"full run stop_on={stop} done in {time.time()-t:.0f}s", flush=True)
shutil.copytree("results", "/kaggle/working/results", dirs_exist_ok=True)
print("DONE", flush=True)
