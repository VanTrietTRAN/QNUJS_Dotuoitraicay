# %% [markdown]
# DG37 · Notebook 9 (stage G): training on ordinary splits, a light network, a second seed

100 training runs:
- **G1** (50): the five configurations of Experiment 1, trained on ordinary random splits
- **G2** (10): ResNet18 with 24 classes, trained on ordinary random splits
- **G3** (20): MobileNetV2 with 24 classes, with and without related images in training
- **G4** (20): ResNet18 with 24 classes and another seed, with and without related images

**Settings on the right:** Accelerator **GPU T4 x2**, Internet **On**.

**Add Input, all four items as in notebook 7:**
1. `dg37-stage1`, or the notebook `dg37-3-data-stage1` (under *Your Work*)
2. `sriramr/fruits-fresh-and-rotten-for-classification`
3. `swoyam2609/fresh-and-stale-classification`
4. `muhriddinmuxiddinov/fruits-and-vegetables-dataset`
5. Only when continuing an earlier session: the output of this same notebook 9

Press **Save Version → Save & Run All (Commit)**. The last line `NOTEBOOK 9 DONE` means that everything is there. If it prints `INCOMPLETE`, follow the instructions in that line: finished runs are saved, and the next session only does the missing ones.

The analysis plan was locked before the run: `1_data/PLAN_STAGE_G.md`.
# %%
PLAN_HASH = "@@PLAN@@"   # hash of the plan locked before the run, do not change
PACKAGE_HASH = "bd1ea6036a60c50c"    # hash of the data package of notebook 3
N_HOURS = 11.3                  # all runs must be finished before this hour (a Kaggle session lasts at most 12 hours)
# %% file dg37_training.py
# %% file dg37_stage1_analysis.py
# %% file dg37_stage1_training.py
# %% file dg37_stage_cd.py
# %% file dg37_stage_G.py
# %% file split_cd.b64
# %%
import base64, hashlib, json, lzma, os, shutil, subprocess, sys, time
from pathlib import Path

T0 = time.time()
MODE = os.environ.get("DG37_MODE", "complete")
INP, WORK = Path(os.environ.get("DG37_INP", "/kaggle/input")), Path(os.environ.get("DG37_OUT", "/kaggle/working"))
DATASET = {"sriramr": "sriramr/fruits-fresh-and-rotten-for-classification", "swoyam2609": "swoyam2609/fresh-and-stale-classification", "muhriddin": "muhriddinmuxiddinov/fruits-and-vegetables-dataset"}
SLUG = {v.split("/")[1] for v in DATASET.values()}


def find(name, is_file, after=8):
    """All folders (or files) with this name in the Input section, without searching inside the image datasets."""
    output = []
    for d, rest, file in os.walk(INP):
        if name in (file if is_file else rest):
            output.append(Path(d) / name)
        rest[:] = [] if len(Path(d).relative_to(INP).parts) >= after else [x for x in rest if x not in SLUG]
    return output


missing, ORIG = [], {}
for b, dd in DATASET.items():
    p = find(dd.split("/")[1], False)
    if p:
        ORIG[b] = str(p[0])
    else:
        missing.append(dd)
f = [p.parent for p in find("summary_stage1.json", True) if (p.parent / "images.csv").is_file()]
if not f:
    missing.append("dg37-stage1 or the notebook dg37-3-data-stage1 (under Your Work)")
if missing:                       # report everything at once, to avoid repeated runs
    raise FileNotFoundError("NOT ATTACHED: " + "; ".join(missing) + ". Press Add Input, add what is missing and run again.")
DATA = f[0]
package = json.loads((DATA / "summary_stage1.json").read_text(encoding="utf-8"))["package_hash"]
if package != os.environ.get("DG37_PACKAGE_HASH", PACKAGE_HASH):
    raise ValueError(f"the attached dg37-stage1 has hash {package}, expected {PACKAGE_HASH}. Attach the dataset that was used for notebook 4.")
try:
    N_GPU = sum(x.startswith("GPU ") for x in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines())
except FileNotFoundError:
    N_GPU = 0
if not N_GPU and not os.environ.get("DG37_PLACE_CPU"):
    raise RuntimeError("The GPU is off. Go to Settings → Accelerator → GPU T4 x2 and run again.")
TMP = Path(os.environ.get("DG37_TMP") or max(("/kaggle/temp", "/tmp"), key=lambda p: shutil.disk_usage(p).free if os.path.isdir(p) else -1)) / "dg37_stage_G"
TMP.mkdir(parents=True, exist_ok=True)
if shutil.disk_usage(TMP).free < 20 * 2**30 and MODE == "complete":
    raise OSError("About 20 GB of temporary disk are needed.")

# the splits are carried inside the notebook and checked by hash
import numpy as np
sys.path.insert(0, os.getcwd())
import dg37_stage_G as gg
v = json.loads(Path("split_cd.b64").read_text(encoding="utf-8"))
raw = base64.b64decode(v["data"])
assert hashlib.sha256(raw).hexdigest() == v["sha256"], "The split data are damaged, import the notebook again."
S = np.frombuffer(lzma.decompress(raw), np.uint8).reshape(10, -1)      # 1 training 1, 2 training 2, 3 both, 4 test, 0 not used
np.savez(TMP / "split_cd.npz", **{f"{k:02d}__{t}": np.flatnonzero(S[k] & m if m < 4 else S[k] == 4).astype(np.int32) for k in range(10) for t, m in (("1", 1), ("2", 2), ("test", 4))})
SPLIT = Path(os.environ.get("DG37_SPLIT", TMP / "split_cd.npz"))
if MODE == "complete":
    import pandas as pd
    assert hashlib.sha256("".join(pd.read_csv(DATA / "images.csv", dtype=str).sha256).encode()).hexdigest() == v["image_list_hash"], "The image list differs from the one used for the splits."

RESULTS_DIR = WORK / "dg37_stage_G_results"
(RESULTS_DIR / MODE).mkdir(parents=True, exist_ok=True)
for old in find("dg37_stage_G_results", False):      # reuse the runs finished in the previous session
    for d in sorted(x.parent for x in (old / MODE).glob("*/metrics.json")):
        if not (RESULTS_DIR / MODE / d.name / "metrics.json").is_file():
            shutil.copytree(d, RESULTS_DIR / MODE / d.name, dirs_exist_ok=True)
N_PAIRS = int(os.environ.get("DG37_N_PAIRS", gg.N_PAIRS))
BALANCED = len(gg.ds_run(N_PAIRS))
CH = {"mode": MODE, "package_hash": package, "split_hash": v["split_hash"], "plan_hash": PLAN_HASH, "source_hash": gg.cd.file_hash("dg37_stage_G.py"), "data": str(DATA), "split": str(SPLIT), "orig_dataset": ORIG, "tmp": str(TMP), "output": str(RESULTS_DIR), "deadline": T0 + N_HOURS * 3600, "n_pairs": N_PAIRS, "n_processes": int(os.environ.get("DG37_PROCESS", 0)) or None}
Path("config_stage_G.json").write_text(json.dumps(CH, ensure_ascii=False), encoding="utf-8")
print("Data package hash:", package, "| split hash:", v["split_hash"], "| plan hash:", PLAN_HASH, "| number of GPUs:", N_GPU)
print("Runs already present:", len(list((RESULTS_DIR / MODE).glob("*/metrics.json"))), "/", BALANCED)


def execute(*jobs):
    """Runs the commands in parallel, one GPU each, and prints the log as it comes."""
    P = []
    for g, x in enumerate(jobs):
        nk = open(TMP / f"log_{g}.txt", "w+", encoding="utf-8")
        mt = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **({"CUDA_VISIBLE_DEVICES": str(g)} if N_GPU else {})}
        P.append((subprocess.Popen([sys.executable, "dg37_stage_G.py", *x, "--config", "config_stage_G.json"], stdout=nk, stderr=subprocess.STDOUT, env=mt), open(nk.name, encoding="utf-8")))
    while True:
        parallel = [p.poll() is None for p, _ in P]
        for g, (_, read) in enumerate(P):
            for line in read.read().splitlines():
                print(f"[{g}] {line}" if len(P) > 1 else line, flush=True)
        if not any(parallel):
            break
        time.sleep(1)
    print(f"— {(time.time() - T0) / 60:.1f} min since the start of the session")
    return [p.returncode for p, _ in P]
# %% [markdown]
## Step 1. Read the images
# %%
if any(execute(["image"])):
    raise RuntimeError("The image reading step failed, see the log just above.")
# %% [markdown]
## Step 2. Run the frozen bodies of the two networks once
Used for the frozen configurations and for those with only the last block opened, as in notebook 4.
# %%
V = [["net", "--net", "DINOv2"], ["net", "--net", "ResNet18"]]
if any(execute(*V) if N_GPU >= 2 else [x for v in V for x in execute(v)]):
    raise RuntimeError("The feature step failed, see the log just above.")
# %% [markdown]
## Step 3. Test every configuration for a few dozen steps and estimate the hours
# %%
if any(execute(["measure"])):
    raise RuntimeError("The test step failed, see the log just above.")
u = json.loads((TMP / MODE / "estimate.json").read_text(encoding="utf-8"))["seconds_per_run"]
rest = [x[2] for x in gg.ds_run(N_PAIRS) if not (RESULTS_DIR / MODE / gg.run_name(*x) / "metrics.json").is_file()]
print(f"Left: {len(rest)} runs, estimated at about {sum(u[ch] for ch in rest) / 3600 / max(N_GPU, 1):.1f} hours.")
# %% [markdown]
## Step 4. Training
# %%
shutil.rmtree(TMP / MODE / "key_name", ignore_errors=True)
ERROR_CODE = execute(*[["execute", "--gpu", str(g)] for g in range(max(N_GPU, 1))])
# %% [markdown]
## Step 5. Packing
# %%
having = len([1 for x in gg.ds_run(N_PAIRS) if (RESULTS_DIR / MODE / gg.run_name(*x) / "metrics.json").is_file()])
shutil.make_archive(str(WORK / "dg37_stage_G"), "zip", RESULTS_DIR / MODE)      # always packs what is finished, even after an error
z = WORK / "dg37_stage_G.zip"
if any(ERROR_CODE):
    raise RuntimeError(f"Some runs failed, only {having}/{BALANCED} runs are finished. Look for the word Error in the log above.")
if having < BALANCED:
    print(f"INCOMPLETE: only {having}/{BALANCED} runs finished. Open the notebook again, Add Input → Your Work → choose this same notebook 9, then Save Version → Save & Run All (Commit) once more.")
else:
    print(f"NOTEBOOK 9 DONE: all {BALANCED} runs after {(time.time() - T0) / 3600:.1f} hours. Go to the Output tab and download dg37_stage_G.zip ({z.stat().st_size / 1e6:.0f} MB).")
