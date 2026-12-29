# %% [markdown]
# DG37 · Notebook 8 (stage F): check of the duplicate images with SSCD

Uses SSCD, an existing copy detection tool, to check the duplicate links of the paper. **No model is trained.** About 30 to 60 minutes.

**Settings on the right:** Accelerator **GPU T4 x2**, Internet **On** (to download SSCD, 99 MB).

**Add Input, all four items as in notebook 7:**
1. `dg37-stage1`, or the notebook `dg37-3-data-stage1` (under *Your Work*)
2. `sriramr/fruits-fresh-and-rotten-for-classification`
3. `swoyam2609/fresh-and-stale-classification`
4. `muhriddinmuxiddinov/fruits-and-vegetables-dataset`

Press **Save Version → Save & Run All (Commit)**. When it is done, the last line prints `NOTEBOOK 8 DONE`. Go to the **Output** tab and download `dg37_stage_F.zip`.

The output contains image pair numbers, similarities, and 96 small images for an illustration (only from the two datasets with an open licence). The analysis plan was locked before the run: `1_data/PLAN_STAGE_F.md`. Keep the notebook private.
# %%
PLAN_HASH = "@@PLAN@@"   # hash of the plan locked before the run, do not change
PACKAGE_HASH = "bd1ea6036a60c50c"    # hash of the data package of notebook 3
# %% file dg37_detector.py
# %% file dg37_stage_F.py
# %% file stage_f.b64
# %%
import base64, hashlib, json, os, shutil, subprocess, sys, time, urllib.request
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
    missing.append("dg37-stage1 or the notebook dg37-3-data-stage1 (under Your Work)")
if missing:                       # report everything at once, to avoid repeated runs
    raise FileNotFoundError("NOT ATTACHED: " + "; ".join(missing) + ". Press Add Input, add what is missing and run again.")
DATA = f[0]
package = json.loads((DATA / "summary_stage1.json").read_text(encoding="utf-8"))["package_hash"]
if package != os.environ.get("DG37_PACKAGE_HASH", PACKAGE_HASH):
    raise ValueError(f"the attached dg37-stage1 has hash {package}, expected {PACKAGE_HASH}. Attach the dataset that was used for notebook 7.")
try:
    N_GPU = sum(x.startswith("GPU ") for x in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines())
except FileNotFoundError:
    N_GPU = 0
if not N_GPU and not os.environ.get("DG37_PLACE_CPU"):
    raise RuntimeError("The GPU is off. Go to Settings → Accelerator → GPU T4 x2 and run again.")
TMP = Path(os.environ.get("DG37_TMP") or max(("/kaggle/temp", "/tmp"), key=lambda p: shutil.disk_usage(p).free if os.path.isdir(p) else -1)) / "dg37_stage_F"
shutil.rmtree(TMP, ignore_errors=True)
TMP.mkdir(parents=True)
RESULTS_DIR = WORK / "dg37_stage_F"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
v = json.loads(Path("stage_f.b64").read_text(encoding="utf-8"))
raw = base64.b64decode(v["data"])
import pandas as pd
sha = pd.read_csv(DATA / "images.csv", dtype=str).sha256
if hashlib.sha256(raw).hexdigest() != v["sha256"] or hashlib.sha256("".join(sha).encode()).hexdigest() != v["image_list_hash"]:
    raise ValueError("The image list does not match. Import notebook 8 again and attach the right dg37-stage1.")
(TMP / "stage_f.npz").write_bytes(raw)
rest = shutil.disk_usage(TMP).free / 2**30
print("Data package hash:", package, "| list hash:", v["package_hash_f"], "| plan hash:", PLAN_HASH, "| number of GPUs:", N_GPU, f"| free temporary disk {rest:.0f} GB")
if rest < float(os.environ.get("DG37_DISK", 17)):
    raise RuntimeError(f"The temporary disk has only {rest:.0f} GB left, 17 GB are needed. Press Run → Restart & clear, then run again.")
# %% [markdown]
## Step 1. Download SSCD
# %%
ADDRESS = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"      # official version of the authors
HAVING = 98791638
if os.environ.get("DG37_SSCD"):
    shutil.copy(os.environ["DG37_SSCD"], TMP / "sscd.pt")
else:
    for repeat in range(4):
        try:
            urllib.request.urlretrieve(ADDRESS, TMP / "sscd.pt")
            if (TMP / "sscd.pt").stat().st_size == HAVING:
                break
            err = f"the downloaded file has {(TMP / 'sscd.pt').stat().st_size} bytes, expected {HAVING}"
        except Exception as e:
            err = str(e)
        print("Download failed, trying again:", err, flush=True)
        time.sleep(10)
    else:
        raise RuntimeError(f"Could not download SSCD ({err}). Turn on Internet in Settings and run again.")
CODE_SSCD = hashlib.sha256((TMP / "sscd.pt").read_bytes()).hexdigest()
print("SSCD available, hash", CODE_SSCD[:16])
import torch
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = torch.jit.load(str(TMP / "sscd.pt"), map_location=dev).eval()      # test at once, to see a failure early
with torch.inference_mode():
    e = m(torch.rand(2, 3, 320, 320, device=dev)).float().cpu()
if e.shape != (2, 512) or not torch.allclose(e.norm(dim=1), torch.ones(2), atol=.02):
    raise RuntimeError(f"SSCD gives an unexpected result: {tuple(e.shape)}. Please check.")
del m
torch.cuda.empty_cache()
print("SSCD runs on", dev, "| torch", torch.__version__)
Path("config_stage_F.json").write_text(json.dumps({"data": str(DATA), "orig_dataset": ORIG, "tmp": str(TMP), "output": str(RESULTS_DIR), "stage_f": str(TMP / "stage_f.npz")}, ensure_ascii=False), encoding="utf-8")


def execute(*jobs):
    """Runs the commands in parallel, one GPU each, and prints the log as it comes."""
    P = []
    for g, x in enumerate(jobs):
        nk = open(TMP / f"log_{g}.txt", "w+", encoding="utf-8")
        mt = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **({"CUDA_VISIBLE_DEVICES": str(g)} if N_GPU else {})}
        P.append((subprocess.Popen([sys.executable, "dg37_stage_F.py", *x, "--config", "config_stage_F.json"], stdout=nk, stderr=subprocess.STDOUT, env=mt), open(nk.name, encoding="utf-8")))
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
## Step 2. Read the images
# %%
execute(["image"])
# %% [markdown]
## Step 3. Compute the SSCD vectors, 24 orientations per image
# %%
n = max(N_GPU, int(os.environ.get("DG37_PROCESS", 1)))
execute(*[["embed", "--gpu", str(g), "--n_gpu", str(n)] for g in range(n)])
(TMP / "rgb.npy").unlink()
# %% [markdown]
## Step 4. Compare all image pairs
# %%
execute(["num", "--n_gpu", str(n)])
# %% [markdown]
## Step 5. Export sample images
# %%
execute(["sample"])
# %% [markdown]
## Step 6. Packing
# %%
sys.path.insert(0, os.getcwd())
import dg37_stage_F as gf

tt = {"plan_hash": PLAN_HASH, "package_hash": package, "package_hash_f": v["package_hash_f"], "source_hash": gf.file_hash("dg37_stage_F.py"), "source_hash_stage_e": gf.file_hash("dg37_detector.py"), "sscd": ADDRESS.split("/")[-1], "sha256_sscd": CODE_SSCD, "edge": gf.EDGE, "n_directions": len(gf.DIRECTION), "n_gpu": N_GPU, "minute": round((time.time() - T0) / 60, 1)}
(RESULTS_DIR / "summary_stage_F.json").write_text(json.dumps(tt, ensure_ascii=False, indent=1), encoding="utf-8")
shutil.make_archive(str(WORK / "dg37_stage_F"), "zip", RESULTS_DIR)
shutil.rmtree(TMP, ignore_errors=True)
z = WORK / "dg37_stage_F.zip"
print(f"NOTEBOOK 8 DONE after {(time.time() - T0) / 60:.0f} min. Go to the Output tab and download dg37_stage_F.zip ({z.stat().st_size / 1e6:.0f} MB).")
