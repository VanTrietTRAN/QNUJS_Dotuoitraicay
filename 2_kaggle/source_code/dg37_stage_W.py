# DG37, stage W - training on the two independent datasets F (FruitNet, 12 classes) and S (Sultana et al., 16 classes). Locked plan: 1_data/PLAN_STAGE_W.md
# 10 splits x 2 datasets x 2 networks x 2 training sets = 80 runs. Networks, recipe, seeds and image store are those of the main experiment (dg37_stage_cd.py, used unchanged).
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

import dg37_stage_cd as cd
import dg37_training as hl
from dg37_stage_W_split import KINDS, class_label

for b in "FS":
    cd.CONFIG[f"r18_{b}"], cd.CONFIG[f"cnx_{b}"] = ("ResNet18", 2 * len(KINDS[b]), True), ("ConvNeXt-Tiny", 2 * len(KINDS[b]), True)
CH = ("cnx_F", "cnx_S", "r18_F", "r18_S")
ds_run = lambda n: [(k, c, t) for k in range(n) for c in CH for t in (1, 2)]           # one split is finished in both datasets before the next one starts
run_name = lambda k, c, t: f"pair{k:02d}__{c}__train{t}"


def one_run(c, store, y, Z, k, ch, t):
    import torch
    d = c["OUT"] / run_name(k, ch, t); d.mkdir(parents=True, exist_ok=True); b = ch[-1]; t0 = time.time(); tr, te = Z[f"{b}__{k:02d}__{t}"].astype(np.int64), Z[f"{b}__{k:02d}__test"].astype(np.int64); dev = store.dev
    m, ls = cd.fit(ch, store, torch.tensor(tr, device=dev), torch.tensor(y[tr], device=dev), 3000 + k); p = cd.predictions(m, store, torch.tensor(te, device=dev)); assert np.isfinite(p).all(); right = float((p.argmax(1) == y[te]).mean()); np.savez_compressed(d / "predictions.npz", predicted=p.argmax(1).astype(np.uint8), p=p.astype(np.float16))
    hl.write_json(d / "metrics.json", {"config": {**{x: c[x] for x in ("split_hash", "plan_hash", "source_hash", "mode")}, "pair": k, "config": ch, "train": t, "net": cd.CONFIG[ch][0], "n_classes": cd.CONFIG[ch][1], "seed": 3000 + k, "epochs": cd.EPOCH, "batch": cd.BATCH}, "n_train_images": len(tr), "history": ls, "test_share_right": round(right, 5), "seconds": round(time.time() - t0, 1), "torch": str(torch.__version__), "device_name": torch.cuda.get_device_name() if dev.type == "cuda" else "CPU"})
    print(f"DONE {d.name} | {(time.time() - t0) / 60:.1f} min | last loss {ls[-1]['train_loss']:.4f}", flush=True)          # the score is not printed, so that nobody is tempted to stop early


def execute(c):
    import torch
    dev = hl.device_name(); torch.backends.cudnn.benchmark = True; nd = pd.read_csv(c["DL"] / "images_W.csv", dtype=str); y, Z, store, slow = class_label(nd), np.load(c["split"]), cd.Store(c, dev), {}
    for k, ch, t in ds_run(c["n_pairs"]):
        if (c["OUT"] / run_name(k, ch, t) / "metrics.json").is_file():
            continue
        if time.time() + 1.2 * slow.get(ch, 600) > c["deadline"]:
            print("The session is about to end, no further run is started.", flush=True); return
        try:
            os.close(os.open(c["TMP"] / "key_name" / run_name(k, ch, t), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        t0 = time.time(); one_run(c, store, y, Z, k, ch, t); slow[ch] = time.time() - t0


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--config", required=True); a = a.parse_args(); execute(hl.read_config(a.config))
