# %% [markdown]
# DG37 · Notebook 4 (stage 1): 190 training runs

- **Part 1**, union A + B + C: 10 split pairs × 2 kinds of training set (leaky, clean) × 5 configurations = 100 runs.
- **Part 2**, dataset A alone: 10 parts × 3 kinds of training set (with copies, other shots, more than 60 seconds away) × 3 configurations = 90 runs.

**Settings on the right:** Accelerator **GPU T4 x2**, Internet **On**.

**Add Input:**
1. The private dataset `dg37-stage1`, made from the file `dg37_stage1_data.zip` of notebook 3
2. The three image datasets as in notebook 3
3. Only when continuing an earlier session: the output of the previous version of this same notebook 4

**Run it twice:** first keep `MODE = "trial"` and press *Run All*. When the line `TRIAL DONE` appears, change it to `MODE = "full"` and press **Save Version → Save & Run All (Commit)**.

Every finished run is saved at once. If the session stops midway, attach the old output (item 3) and run again: finished runs are skipped.
# %%
MODE = "trial"          # "trial" = small test; "full" = official run
N_HOURS = 11              # after this many hours no new run is started (a Kaggle session lasts at most 12 hours)
PLAN_HASH = "@@PLAN@@"   # hash of the analysis plan fixed before the run, do not change
# %% file dg37_training.py
# %% file dg37_stage1_analysis.py
# %% file dg37_stage1_training.py
# %%
import json, os, shutil, subprocess, sys, time
from pathlib import Path

T0 = time.time()
MODE = os.environ.get("DG37_MODE", MODE)
assert MODE in ("trial", "complete"), 'MODE must be "trial" or "full"'
INP = Path(os.environ.get("DG37_INP", "/kaggle/input"))
WORK = Path(os.environ.get("DG37_OUT", "/kaggle/working"))
DATASET = {"sriramr": "sriramr/fruits-fresh-and-rotten-for-classification", "swoyam2609": "swoyam2609/fresh-and-stale-classification",
      "muhriddin": "muhriddinmuxiddinov/fruits-and-vegetables-dataset"}
SLUG = {v.split("/")[1] for v in DATASET.values()}


def find(name, is_file, after=8):
    """All folders (or files) with this name under /kaggle/input, without searching inside the image datasets."""
    output = []
    for d, rest, file in os.walk(INP):
        if name in (file if is_file else rest):
            output.append(Path(d) / name)
        rest[:] = [] if len(Path(d).relative_to(INP).parts) >= after else [x for x in rest if x not in SLUG]
    return output


f = [p.parent for p in find("summary_stage1.json", True) if (p.parent / "split.npz").is_file()]
if len(f) != 1:
    raise FileNotFoundError(f"Exactly one output of notebook 3 must be attached (with the file summary_stage1.json). Found: {f}")
DATA = f[0]
TT = json.loads((DATA / "summary_stage1.json").read_text(encoding="utf-8"))
ORIG = {}
for b, dd in DATASET.items():
    p = find(dd.split("/")[1], False)
    if not p and INP == Path("/kaggle/input"):
        try:
            import kagglehub
            p = [Path(kagglehub.dataset_download(dd))]
        except Exception as e:
            print(f"Could not attach automatically: {dd}: {e}")
    if not p:
        raise FileNotFoundError(f"Dataset not attached: {dd}")
    ORIG[b] = str(p[0])
print("Data package hash:", TT["package_hash"], "| plan hash:", PLAN_HASH, "| mode:", MODE)

try:
    N_GPU = sum(x.startswith("GPU ") for x in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines())
except FileNotFoundError:
    N_GPU = 0
if not N_GPU and not os.environ.get("DG37_PLACE_CPU"):
    raise RuntimeError("The GPU is off. Go to Settings → Accelerator → GPU T4 x2 and run again.")
if os.environ.get("DG37_PLACE_CPU"):
    N_GPU = 0
print("Number of GPUs:", N_GPU)

TMP = Path(os.environ.get("DG37_TMP") or max(("/kaggle/temp", "/tmp"), key=lambda p: shutil.disk_usage(p).free if os.path.isdir(p) else -1)) / "dg37_stage1"
TMP.mkdir(parents=True, exist_ok=True)
inside = shutil.disk_usage(TMP).free / 2**30
print(f"Temporary disk {TMP}: free {inside:.0f} GB")
if MODE == "complete" and inside < 20:
    raise OSError("About 20 GB of temporary disk are needed.")

RESULTS_DIR = WORK / "dg37_stage1_results"
(RESULTS_DIR / MODE).mkdir(parents=True, exist_ok=True)
for old in find("dg37_stage1_results", False):  # reuse the runs of the previous session
    for d in sorted(x.parent for x in (old / MODE).glob("*/metrics.json")):
        if not (RESULTS_DIR / MODE / d.name / "metrics.json").is_file():
            shutil.copytree(d, RESULTS_DIR / MODE / d.name, dirs_exist_ok=True)
CH = {"mode": MODE, "package_hash": TT["package_hash"], "plan_hash": PLAN_HASH, "data": str(DATA), "orig_dataset": ORIG, "tmp": str(TMP), "output": str(RESULTS_DIR), "deadline": T0 + N_HOURS * 3600,
      "n_pairs": 10 if MODE == "complete" else 2, "n_parts_A": 10 if MODE == "complete" else 2}
BALANCED = 10 * CH["n_pairs"] + 9 * CH["n_parts_A"]
print("Runs already present:", len(list((RESULTS_DIR / MODE).glob("*/metrics.json"))), "/", BALANCED)
Path("config_stage1.json").write_text(json.dumps(CH, ensure_ascii=False), encoding="utf-8")


def execute(*jobs):
    """Runs the commands in parallel, one GPU each, and prints the log as it comes."""
    P = []
    for g, v in enumerate(jobs):
        nk = open(TMP / f"log_{g}.txt", "w+", encoding="utf-8")
        mt = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **({"CUDA_VISIBLE_DEVICES": str(g)} if N_GPU else {})}
        P.append((subprocess.Popen([sys.executable, "dg37_stage1_training.py", *v, "--config", "config_stage1.json"], stdout=nk, stderr=subprocess.STDOUT, env=mt), open(nk.name, encoding="utf-8")))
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
    print(f"— {(time.time()-T0)/60:.1f} min since the start of the session")
# %% [markdown]
## Step 1. Decode the images once
# %%
execute(["image"])
# %% [markdown]
## Step 2. Run the frozen bodies of the two networks once
Used for the frozen configurations and for those with only the last block opened, as in notebook 2. ResNet18 trained in full reads the images directly.
# %%
V = [["net", "--net", "DINOv2"], ["net", "--net", "ResNet18"]]
if N_GPU >= 2:
    execute(*V)
else:
    for v in V:
        execute(v)
if MODE == "trial":
    execute(["measure"])  # measures the real speed to estimate the hours
# %% [markdown]
## Step 3. Training
# %%
shutil.rmtree(TMP / MODE / "key_name", ignore_errors=True)
execute(*[["execute", "--gpu", str(g)] for g in range(max(N_GPU, 1))])
# %% [markdown]
## Step 4. Summary
The analysis was fixed before the run, see `PLAN_STAGE_1.md`.
# %%
execute(["neighbour"])
execute(["summary"])
having = len(list((RESULTS_DIR / MODE).glob("*/metrics.json")))
package = TMP / "package"
shutil.rmtree(package, ignore_errors=True)
shutil.copytree(RESULTS_DIR / MODE, package, ignore=shutil.ignore_patterns("*.pt", "*.part"))
shutil.make_archive(str(WORK / f"dg37_results_notebook_4_{MODE}"), "zip", package)
if having < BALANCED:
    print(f"INCOMPLETE: only {having}/{BALANCED} runs. Attach the output of this version as Input and run again.")
elif MODE == "trial":
    u = json.loads((TMP / "trial" / "estimate.json").read_text(encoding="utf-8"))["secs"]
    hour = (u["abc"] + u["A"]) / 3600 / max(N_GPU, 1)
    print(f"Estimate for the official run: about {hour:.1f} hours of training, plus about half an hour of preparation.")
    print('TRIAL DONE (the scores of a trial have no meaning). Change to MODE = "full", then Save Version → Save & Run All (Commit).')
else:
    print(f"NOTEBOOK 4 DONE: all {BALANCED} runs. Download dg37_results_notebook_4_full.zip to 3_results.")
