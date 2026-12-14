"""Package code + processed data into a zip for the private Kaggle dataset `<owner>/rcpp-thesis-repo`.

    python kaggle/pack.py <out_dir> [owner]     # writes <out_dir>/repo.zip + dataset-metadata.json
    cd <out_dir> && kaggle datasets create -p . --dir-mode skip            # first time
    cd <out_dir> && kaggle datasets version -p . -m "msg" --dir-mode skip  # updates
Then push a job:  cd kaggle/jobs/<job> && kaggle kernels push -p .
Fetch results:    kaggle kernels output <owner>/<job-slug> -p results/kaggle/<job>
(Run kaggle CLI from inside the folder: on Windows it mangles absolute paths.)
owner defaults to KAGGLE_USER; for the second account use KAGGLE_USER with
KAGGLE_CONFIG_DIR=~/.kaggle/KAGGLE_USER.

The zip contains CODE_VERSION.txt (git commit, pack time, uncommitted src/tests files) so every Kaggle
result can be traced to the exact code it ran. Jobs print it into their log.
"""
import datetime, glob, json, os, subprocess, sys, zipfile

out = sys.argv[1]
owner = sys.argv[2] if len(sys.argv) > 2 else "KAGGLE_USER"


def git(*a):
    try:
        return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.rstrip()
    except Exception:
        return "unknown"


dirty = [l for l in git("status", "--porcelain", "--", "src", "tests").splitlines() if l.strip()]
version = (f"commit {git('rev-parse', 'HEAD')}\npacked {datetime.datetime.now().isoformat(timespec='seconds')}\n"
           f"uncommitted src/tests files: {len(dirty)}\n" + "".join(f"  {l}\n" for l in dirty))
os.makedirs(out, exist_ok=True)
with zipfile.ZipFile(os.path.join(out, "repo.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for pat in ["src/**/*.py", "tests/*.py", "data/processed/*.parquet", "data/splits/*.parquet",
                "data/raw/cider/main_data.json",  # PrivacyLens cases (C8)
                "data/raw/wu_iqbal/*.json"]:  # Iqbal et al. profiles, queries, study (T17)
        for f in glob.glob(pat, recursive=True):
            z.write(f, f.replace("\\", "/"))
    z.writestr("CODE_VERSION.txt", version)
json.dump({"title": "rcpp-thesis-repo", "id": f"{owner}/rcpp-thesis-repo",
           "licenses": [{"name": "other"}]}, open(os.path.join(out, "dataset-metadata.json"), "w"))
print("packed", os.path.getsize(os.path.join(out, "repo.zip")) // 1024, "KB for", owner)
print(version, end="")
