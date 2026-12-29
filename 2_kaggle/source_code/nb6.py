# %% [markdown]
# DG37 · Notebook 6 (stage E): second search for duplicate images

Finds the most similar images and compares them pair by pair: tries all rotations, flips, scales and shifts, then compares the image detail. **No model is trained.**

**Settings on the right:** Accelerator **GPU T4 x2**, Internet **On** (to download DINOv2).

**Add Input, all four items as in notebook 4:**
1. `dg37-stage1` (under *Your Work*)
2. `sriramr/fruits-fresh-and-rotten-for-classification`
3. `swoyam2609/fresh-and-stale-classification`
4. `muhriddinmuxiddinov/fruits-and-vegetables-dataset`

Press **Save Version → Save & Run All (Commit)**. When it is done, the last line prints `NOTEBOOK 6 DONE`. Go to the **Output** tab and download `dg37_stage_E.zip`.

The output contains only image pair numbers and similarity scores, no images. The analysis plan was locked before the run: `1_data/PLAN_STAGE_E.md`.
# %%
PLAN_HASH = "@@PLAN@@"   # hash of the plan locked before the run, do not change
PACKAGE_HASH = "bd1ea6036a60c50c"    # hash of the data package of notebook 3
# %% file dg37_detector.py
# %% file pair_review_list.csv
# %%
import json, os, shutil, subprocess, sys, time
from pathlib import Path

T0 = time.time()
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
f = [p.parent for p in find("summary_stage1.json", True) if (p.parent / "split.npz").is_file()]
if not f:
    missing.append("dg37-stage1 (under Your Work)")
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
TMP = Path(os.environ.get("DG37_TMP") or max(("/kaggle/temp", "/tmp"), key=lambda p: shutil.disk_usage(p).free if os.path.isdir(p) else -1)) / "dg37_stage_E"
TMP.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = WORK / "dg37_stage_E"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
for old in TMP.glob("find_*.npz"):
    old.unlink()
print("Data package hash:", package, "| plan hash:", PLAN_HASH, "| number of GPUs:", N_GPU, "| free temporary disk", shutil.disk_usage(TMP).free // 2**30, "GB")
Path("config_stage_E.json").write_text(json.dumps({"data": str(DATA), "orig_dataset": ORIG, "tmp": str(TMP), "output": str(RESULTS_DIR)}, ensure_ascii=False), encoding="utf-8")


def execute(*jobs):
    """Runs the commands in parallel, one GPU each, and prints the log as it comes."""
    P = []
    for g, v in enumerate(jobs):
        nk = open(TMP / f"log_{g}.txt", "w+", encoding="utf-8")
        mt = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "OPENBLAS_NUM_THREADS": "1" if v[0] in ("image", "pair") else "4", **({"CUDA_VISIBLE_DEVICES": str(g)} if N_GPU else {})}
        P.append((subprocess.Popen([sys.executable, "dg37_detector.py", *v, "--config", "config_stage_E.json"], stdout=nk, stderr=subprocess.STDOUT, env=mt), open(nk.name, encoding="utf-8")))
    while True:
        parallel = [p.poll() is None for p, _ in P]
        for g, (_, read) in enumerate(P):
            for line in read.read().splitlines():
                print(f"[{g}] {line}" if len(P) > 1 else line, flush=True)
        if not any(parallel):
            break
        time.sleep(1)
    if any(p.returncode for p, _ in P):
        raise RuntimeError("Some step failed, see the log just above.")
    print(f"— {(time.time() - T0) / 60:.1f} min since the start of the session")
# %% [markdown]
## Step 1. Read the images
# %%
execute(["image"])
# %% [markdown]
## Step 2. Find the most similar images with DINOv2
# %%
execute(["dino"])
# %% [markdown]
## Step 3. Find the rotation, flip and shift that align two images best
# %%
n = max(N_GPU, 1)
execute(*[["find", "--gpu", str(g), "--n_gpu", str(n)] for g in range(n)])
# %% [markdown]
## Step 4. Compare the detail of every pair
# %%
execute(["pair"])
# %% [markdown]
## Step 5. Packing
# %%
import pandas as pd
sys.path.insert(0, os.getcwd())
import dg37_detector as dt

nd = pd.read_csv(DATA / "images.csv", dtype=str)
x = pd.read_csv(RESULTS_DIR / "compared_pairs.csv.gz")
ng = dt.threshold(x, nd)
tt = {"plan_hash": PLAN_HASH, "package_hash": package, "source_hash": dt.file_hash("dg37_detector.py"), "n_images": len(nd), "n_pairs": len(x), "dropped_out_of_time": int((RESULTS_DIR / "dropped_out_of_time.txt").read_text()), "threshold": ng, "n_gpu": N_GPU, "minute": round((time.time() - T0) / 60, 1)}
(RESULTS_DIR / "summary_stage_E.json").write_text(json.dumps(tt, ensure_ascii=False, indent=1), encoding="utf-8")
shutil.make_archive(str(WORK / "dg37_stage_E"), "zip", RESULTS_DIR)
z = WORK / "dg37_stage_E.zip"
print("Automatically computed threshold:", ng)
print(f"{len(nd):,} images, {len(x):,} pairs compared, of which {int(dt.is_same_image(x, ng['score']).sum()):,} pairs count as the same image.")
print(f"NOTEBOOK 6 DONE after {(time.time() - T0) / 60:.0f} min. Go to the Output tab and download dg37_stage_E.zip ({z.stat().st_size / 1e6:.0f} MB).")
