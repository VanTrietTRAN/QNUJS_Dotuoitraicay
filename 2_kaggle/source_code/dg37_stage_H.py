# DG37, stage H - 80 additional training runs. Locked plan: 1_data/PLAN_STAGE_H.md
#   H1  SUPPLIED splits of datasets A and B: 5 random halvings x 2 sets (with / without relatives) and 5 seeds on the training folder as supplied; ResNet18, MobileNetV2; 15 epochs   60 runs
#   H2  Experiment 3, ResNet18 with 24 classes, 45 epochs, with a clean validation set                                                                                          20 runs
# Reuses the new recipe and the image store of stage C+D, and MobileNetV2 of stage G. Those files are not changed.
import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

import dg37_stage_cd as cd
import dg37_stage_G as gg
import dg37_training as hl

NET, DATASET, N_CHANGED, N_PAIRS, LONG = ("ResNet18", "MobileNetV2"), ("A", "B"), 5, 10, 3          # H2 trains for LONG x 15 epochs


def ds_run(n_changed, n_pairs):
    """(part, dataset or split pair, repetition, network, set). H1 is finished before H2; within H1 one halving is finished before the next."""
    return [("H1", b, r, m, t) for r in range(n_changed) for b in DATASET[::-1] for m in NET for t in ("1", "2", "orig")] + [("H2", "EXP3", k, "ResNet18", t) for k in range(n_pairs) for t in ("1", "2")]


run_name = lambda p, b, r, m, t: f"{p}__{b}{r:02d}__{m}__{'orig' if t == 'orig' else 'train' + t}"
run_type = lambda l: (l[0], l[1], l[3], "orig" if l[4] == "orig" else "half")          # runs of the same kind take the same time
epoch = lambda l: cd.EPOCH * (LONG if l[0] == "H2" else 1)


def subset(Z, l):
    """(indices of the training images - possibly repeated for the folder as supplied, indices of the scored images, indices of the validation images or None)."""
    p, b, r, _, t = l
    if p == "H1":
        tr = Z[f"{b}__orig_train_file"] if t == "orig" else Z[f"{b}{r}__{t}"]; return tr.astype(np.int64), np.unique(Z[f"{b}__orig_test_file"]).astype(np.int64), None
    v = Z[f"val__{r:02d}"].astype(np.int64); return np.setdiff1d(Z[f"{r:02d}__{t}"], v).astype(np.int64), Z[f"scored__{r:02d}"].astype(np.int64), v


def label(nd, Z, l):
    """(label of every image, number of classes). H1: only the classes present in the training folder of that dataset, renumbered in the order of the 24 classes. Images outside those classes get -1."""
    n24 = cd.class_label(nd, 24)
    if l[0] == "H2":
        return n24, 24
    cls = np.unique(n24[Z[f"{l[1]}__orig_train_file"]]); changed = np.full(24, -1); changed[cls] = np.arange(len(cls)); return changed[n24], len(cls)


def macro_balanced(y, p, w):
    """Weighted Macro-F1 (%) over the classes present in y."""
    return float(100 * np.mean([2 * w[(y == k) & (p == k)].sum() / max(w[y == k].sum() + w[p == k].sum(), 1e-12) for k in np.unique(y)]))


def fit(net, K, store, tr, y, seed_id, E, after_epoch=None):
    """Copied step by step from dg37_stage_cd.fit, new recipe (the local test checks that both functions give identical results); number of classes, number of epochs and the work after every epoch are parameters. Returns (network, history)."""
    import torch
    dev = store.dev; amp = dev.type == "cuda"; m, head, body = gg.build_net(net, K, seed_id, dev); tally = torch.bincount(y, minlength=K).float(); B = cd.BATCH
    if (tally == 0).any() or len(tally) != K:
        raise RuntimeError("Some class has no training image.")
    loss = torch.nn.CrossEntropyLoss(weight=len(y) / (K * tally)); start = torch.optim.AdamW([{"params": head, "lr": cd.LR_HEAD}, {"params": body, "lr": cd.LR_BODY}], weight_decay=cd.WD); tl = torch.amp.GradScaler("cuda", enabled=amp)
    new = math.ceil(len(y) / B); total_step, warmup = new * E, cd.WARMUP * new; schedule = torch.optim.lr_scheduler.LambdaLR(start, lambda b: (b + 1) / warmup if b < warmup else .5 * (1 + math.cos(math.pi * (b - warmup) / max(total_step - warmup, 1))))
    g = torch.Generator(device=dev).manual_seed(seed_id * 7 + 1); ls = []; m.train()
    for ep in range(1, E + 1):
        t0 = time.time(); th = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed_id * 1000 + ep)).to(dev); total = torch.zeros((), device=dev)
        for a in range(0, len(y), B):
            i = th[a:a + B]
            if len(i) >= 2:                                                 # BatchNorm needs at least 2 images
                start.zero_grad(set_to_none=True)
                with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                    l = loss(m(store.get(tr[i], g)), y[i])
                tl.scale(l).backward(); tl.step(start); tl.update(); total += l.detach() * len(i)
            schedule.step()
        ls.append({"epoch": ep, "train_loss": float(total) / len(y), "secs": round(time.time() - t0, 2)})
        if not math.isfinite(ls[-1]["train_loss"]):
            raise RuntimeError(f"loss is not finite at epoch {ep}")
        if after_epoch:                                                       # predicts only, uses no random numbers, so training is unchanged
            ls[-1].update(after_epoch(ep, m)); m.train()
    return m, ls


def run_config(c, l):
    p, b, r, m, t = l; return {"protocol": "stage_H", "part": p, "dataset": b, "repeat": r, "net": m, "train": t, **{x: c[x] for x in ("package_hash", "split_hash", "split_hash_h", "plan_hash", "source_hash")}, "variant": "full_network", "augment": True, "seed": (5000 if p == "H1" else 3000) + r, "epochs": epoch(l), "batch": cd.BATCH, "head_lr": cd.LR_HEAD, "backbone_lr": cd.LR_BODY, "weight_decay": cd.WD, "weights": "IMAGENET1K_V1"}


def finished(c, l):
    d = c["OUT"] / run_name(*l)
    if not ((d / "metrics.json").is_file() and (d / "predictions.npz").is_file()):
        return False
    if json.loads((d / "metrics.json").read_text(encoding="utf-8"))["config"] != run_config(c, l):
        raise ValueError(f"The stored run has another configuration or other data: {d}. Remove the old results from Input and run again.")
    return True


def one_run(c, l, store, nd, Z):
    import torch
    t0 = time.time(); h = run_config(c, l); dev = store.dev; d = c["OUT"] / run_name(*l); d.mkdir(parents=True, exist_ok=True); tr_, te_, v_ = subset(Z, l); y_, K = label(nd, Z, l); assert y_[tr_].min() >= 0 and y_[te_].min() >= 0; tr, te = torch.tensor(tr_, device=dev), torch.tensor(te_, device=dev); y = torch.tensor(y_, device=dev)[tr]; save = {"image": te_.astype(np.int32)}
    if l[0] == "H1":
        assert l[4] == "orig" or len(np.unique(tr_)) == len(tr_); m, ls = fit(l[3], K, store, tr, y, h["seed"], h["epochs"]); p = cd.predictions(m, store, te); predicted = p.argmax(1).astype(np.uint8); save.update(predicted=predicted, p=p.astype(np.float16)); h_ = {}
    else:
        assert not np.intersect1d(tr_, np.r_[te_, v_]).size; cluster = Z["cluster"][v_]; _, i, n = np.unique(cluster, return_inverse=True, return_counts=True); w = 1 / n[i]; va = torch.tensor(v_, device=dev); D = []

        def after(ep, m):
            D.append(cd.predictions(m, store, te).argmax(1).astype(np.uint8)); return {"val_macro_f1": macro_balanced(y_[v_], cd.predictions(m, store, va).argmax(1), w)}
        m, ls = fit(l[3], K, store, tr, y, h["seed"], h["epochs"], after); f = [x["val_macro_f1"] for x in ls]; good = int(np.argmax(f)); predicted = D[good]; save.update(predicted=predicted, predicted_epoch=np.stack(D), val=np.array(f)); h_ = {"best_epoch": good + 1, "n_val_images": len(v_)}; p = np.zeros(1)
    if not np.isfinite(p).all():
        raise RuntimeError(f"{d.name}: the predictions contain non-finite values.")
    right = float((predicted == y_[te_]).mean()); np.savez_compressed(d / "predictions.npz", **save)
    hl.write_json(d / "metrics.json", {"config": h, "n_classes": K, "n_train_images": len(tr), "n_scored_images": len(te), **h_, "history": ls, "share_right": round(right, 5), "seconds_whole_run": round(time.time() - t0, 1), "torch": str(torch.__version__), "device_name": torch.cuda.get_device_name() if dev.type == "cuda" else "CPU"})
    print(f"DONE {d.name} | {(time.time() - t0) / 60:.1f} min | last loss {ls[-1]['train_loss']:.4f} | correct {100 * right:.1f}%" + (f" | best epoch {h_['best_epoch']}" if h_ else ""), flush=True)


def _blur(c):
    import torch
    dev = hl.device_name(); torch.backends.cudnn.benchmark = dev.type == "cuda"; return pd.read_csv(c["TMP"] / "index_table.csv", dtype=str), dict(np.load(c["split"])), cd.Store(c, dev)


def step_measure(c):
    """Runs a few dozen real steps of every network with the training function itself: shows errors at once and estimates the hours."""
    import torch
    nd, Z, store = _blur(c); pace, dev = {}, store.dev; n = (100 if dev.type == "cuda" else 2) * cd.BATCH; rng = np.random.default_rng(0)
    for m in NET:
        l = ("H1", "B", 0, m, "1"); tr_ = subset(Z, l)[0]; y_, K = label(nd, Z, l); head = np.array([tr_[y_[tr_] == k][0] for k in range(K)]); tr_ = np.r_[head, rng.choice(tr_, max(n - K, 0))]; tr = torch.tensor(tr_, device=dev); _, ls = fit(m, K, store, tr, torch.tensor(y_, device=dev)[tr], 0, 2); pace[m] = len(tr_) / max(ls[1]["secs"], 1e-3)      # the first epoch is a warm-up, only the second is timed
    secs = {}
    for l in ds_run(1, 1):
        tr, te, v = subset(Z, l); secs["|".join(run_type(l))] = epoch(l) * (len(tr) + (0 if v is None else .4 * (len(te) + len(v)))) / pace[l[3]] + 25
    hl.write_json(c["TMP"] / "estimate.json", {"speed": pace, "seconds_per_run": secs}); print("Measured speed (images/s):", {k: round(v) for k, v in pace.items()}); print("Estimated time per run (min):", {k: round(v / 60, 1) for k, v in secs.items()}, flush=True)


def step_run(c):
    nd, Z, store = _blur(c); key_name = c["TMP"] / "key_name"; key_name.mkdir(exist_ok=True); u = json.loads((c["TMP"] / "estimate.json").read_text(encoding="utf-8"))["seconds_per_run"]
    for l in ds_run(c["n_changed"], c["n_pairs"]):
        if finished(c, l):
            continue
        if time.time() + 1.15 * u["|".join(run_type(l))] > c["deadline"]:
            print(f"The session is about to end, not starting run {run_name(*l)}.", flush=True); return
        try:
            os.close(os.open(key_name / run_name(*l), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        one_run(c, l, store, nd, Z)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(); a.add_argument("step", choices=["image", "measure", "execute"]); a.add_argument("--config", required=True); a = a.parse_args(); c = hl.read_config(a.config); hl.build_index = cd.build_index
    {"image": lambda: hl.step_images(c), "measure": lambda: step_measure(c), "execute": lambda: step_run(c)}[a.step]()
