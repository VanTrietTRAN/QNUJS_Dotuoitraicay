# DG37, stage W - starts one process per GPU on Kaggle and packs the predictions.
import json, os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

import dg37_stage_cd as cd, dg37_stage_W as w
from dg37_stage_W_split import split_hash

T0 = time.time(); HERE, INP, WORK, MODE = Path(__file__).resolve().parent, Path(os.environ.get("DG37_INP", "/kaggle/input")), Path(os.environ.get("DG37_OUT", "/kaggle/working")), os.environ.get("DG37_MODE", "complete")
TMP = Path(os.environ.get("DG37_TMP", "/tmp")) / "stage_W_train"; (TMP / MODE / "key_name").mkdir(parents=True, exist_ok=True); R = WORK / "dg37_stage_W"; DATA = next(Path(d) for d, _, f in os.walk(INP) if "image_W.npy" in f)
[p.unlink() for p in (TMP / MODE / "key_name").iterdir()]
for d, ds, _ in os.walk(INP):                                                    # runs finished in an earlier session
    for x in ds:
        if x.startswith("pair") and "__train" in x and (Path(d) / x / "metrics.json").is_file():
            shutil.copytree(Path(d) / x, R / MODE / x, dirs_exist_ok=True)
S = json.loads((HERE / "summary_W_split.json").read_text()); nd = pd.read_csv(DATA / "images_W.csv", dtype=str); Z = {k: v for k, v in np.load(HERE / "split_W.npz").items() if k != "cluster"}; assert split_hash(nd, Z, pd.read_csv(HERE / "scored_W.csv")) == S["split_hash"], "the splits do not belong to these images"
if not (TMP / MODE / "image.npy").exists():
    shutil.copyfile(DATA / "image_W.npy", TMP / MODE / "image.npy")
n_gpu = max(1, sum(x.startswith("GPU ") for x in subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.splitlines())); N = int(os.environ.get("DG37_PAIRS", 10))
c = {"mode": MODE, "data": str(DATA), "tmp": str(TMP), "output": str(R), "split": str(HERE / "split_W.npz"), "split_hash": S["split_hash"], "plan_hash": cd.file_hash(HERE / "PLAN_STAGE_W.md"), "source_hash": cd.file_hash(HERE / "dg37_stage_W.py"), "deadline": T0 + float(os.environ.get("DG37_HOURS", 8)) * 3600, "n_pairs": N}; Path("config_W.json").write_text(json.dumps(c)); print({k: c[k] for k in ("split_hash", "plan_hash", "source_hash")}, "GPUs", n_gpu, flush=True)
P = [subprocess.Popen([sys.executable, "-u", str(HERE / "dg37_stage_W.py"), "--config", "config_W.json"], env={**os.environ, **({"CUDA_VISIBLE_DEVICES": str(g)} if n_gpu > 1 else {})}) for g in range(n_gpu)]; code = [p.wait() for p in P]
done = [x for x in w.ds_run(N) if (R / MODE / w.run_name(*x) / "metrics.json").is_file()]; shutil.make_archive(str(WORK / "dg37_stage_W"), "zip", R / MODE); shutil.rmtree(R); print(f"exit codes {code}; runs finished {len(done)}/{len(w.ds_run(N))}; {(time.time() - T0) / 3600:.2f} hours", flush=True); print("STAGE W TRAINING", "DONE" if len(done) == len(w.ds_run(N)) and not any(code) else "INCOMPLETE"); sys.exit(1 if any(code) else 0)
