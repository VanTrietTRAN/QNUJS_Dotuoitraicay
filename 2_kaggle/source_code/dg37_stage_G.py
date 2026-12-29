# DG37, stage G - 100 additional training runs. Locked plan: 1_data/PLAN_STAGE_G.md
#   G1  ORDINARY models on the splits of experiment 1: trained on all images outside the test part, 5 old configurations, old recipe      50 runs
#   G2  ORDINARY models on the splits of experiment 3: ResNet18, 24 classes, new recipe                                                  10 runs
#   G3  MobileNetV2, 24 classes, new recipe, both training sets of experiment 3                                                         20 runs
#   G4  ResNet18, 24 classes, new recipe, both training sets of experiment 3, ANOTHER SEED                                              20 runs
# Reuses the functions of stage 1 (G1) and stage C+D (G2-G4) unchanged. Adds only MobileNetV2, and predictions stored at a few intermediate epochs.
import argparse, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

import dg37_stage1_training as g1
import dg37_stage_cd as cd
import dg37_training as hl

CH1 = (("ResNet18", "full_network"), ("DINOv2", "finetune"), ("ResNet18", "finetune"), ("DINOv2", "frozen"), ("ResNet18", "frozen"))
cd.CONFIG["mbv2_24_aug"] = ("MobileNetV2", 24, True)
N_PAIRS, EPOCH_SAVED = 10, (1, 2, 3, 5, 8, 11, 15)


def ds_run(n_pairs):
    """(part, split pair, configuration, training set). An earlier part is finished before the next one starts."""
    K = range(n_pairs); return [("G1", k, "__".join(c), "ordinary") for c in CH1 for k in K] + [("G2", k, "r18_24_aug", "ordinary") for k in K] + [("G3", k, "mbv2_24_aug", b) for k in K for b in (1, 2)] + [("G4", k, "r18_24_aug", b) for k in K for b in (1, 2)]


run_name = lambda p, k, c, b: f"{p}__{k:02d}__{c}__{'ordinary' if b == 'ordinary' else f'train{b}'}"
store_of = lambda l: l[2].split("__")[0] if l[0] == "G1" and not l[2].endswith("full_network") else "image"          # "DINOv2" / "ResNet18": stored features; "image": reads the images directly


def subset(c, l):
    """(positions of the training images, positions of the test images) of one run."""
    p, k, _, b = l; Z = np.load(c["DL"] / "split.npz") if p == "G1" else np.load(c["split"]); te = Z[f"test__{k:02d}" if p == "G1" else f"{k:02d}__test"].astype(np.int64)
    tr = np.setdiff1d(np.arange(c["n_images"]), te) if b == "ordinary" else Z[f"{k:02d}__{b}"].astype(np.int64); assert not np.intersect1d(tr, te).size; return tr, te


def build_net(net, n_classes, seed_id, dev):
    if net != "MobileNetV2":
        return cd.build_net(net, n_classes, seed_id, dev)
    import torch
    import torchvision.models as tv
    random.seed(seed_id); torch.manual_seed(seed_id); m = tv.mobilenet_v2(weights=None if os.environ.get("DG37_WEIGHT_FAKE") else tv.MobileNet_V2_Weights.IMAGENET1K_V1); torch.manual_seed(seed_id)
    m.classifier[1] = head = torch.nn.Linear(m.classifier[1].in_features, n_classes); m = m.to(dev, memory_format=torch.channels_last); d = {id(p) for p in head.parameters()}; return m, [p for p in m.parameters() if id(p) in d], [p for p in m.parameters() if id(p) not in d]


def fit(ch, store, tr, y, seed_id, te):
    """Copied step by step from dg37_stage_cd.fit (the local test checks that both functions give identical results), plus predictions on the test part at the epochs in EPOCH_SAVED. Returns (network, history, {epoch: predicted classes})."""
    import torch
    net, K, aug = cd.CONFIG[ch]; dev = store.dev; amp = dev.type == "cuda"; m, head, body = build_net(net, K, seed_id, dev); tally = torch.bincount(y, minlength=K).float(); E, B = cd.EPOCH, cd.BATCH
    if (tally == 0).any():
        raise RuntimeError("Some class has no training image.")
    loss = torch.nn.CrossEntropyLoss(weight=len(y) / (K * tally)); start = torch.optim.AdamW([{"params": head, "lr": cd.LR_HEAD}, {"params": body, "lr": cd.LR_BODY}], weight_decay=cd.WD); tl = torch.amp.GradScaler("cuda", enabled=amp)
    new, total_step = math.ceil(len(y) / B), math.ceil(len(y) / B) * E; warmup = cd.WARMUP * new; he = (lambda b: (b + 1) / warmup if b < warmup else .5 * (1 + math.cos(math.pi * (b - warmup) / max(total_step - warmup, 1)))) if aug else (lambda b: 1.0); schedule = torch.optim.lr_scheduler.LambdaLR(start, he)
    g = torch.Generator(device=dev).manual_seed(seed_id * 7 + 1) if aug else None; ls, median = [], {}; m.train()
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
        if ep in EPOCH_SAVED and ep < E:                                      # predicting uses no random numbers, so training is unchanged
            median[ep] = cd.predictions(m, store, te).argmax(1).astype(np.uint8); m.train()
    return m, ls, median


def run_config(c, l):
    p, k, ch, b = l; common = {"protocol": "stage_G", "part": p, "pair": k, "train": b, "config": ch, **{x: c[x] for x in ("package_hash", "split_hash", "plan_hash", "source_hash")}, "head_lr": cd.LR_HEAD, "backbone_lr": cd.LR_BODY, "weight_decay": cd.WD, "weights": "IMAGENET1K_V1", "epoch_chosen_by": "epoch last"}
    if p == "G1":
        return {**common, "net": ch.split("__")[0], "variant": ch.split("__")[1], "n_classes": 2, "augment": False, "seed": 1000 + k, "epochs": g1.EPOCH, "batch": g1.BATCH, "dino_ref": hl.DINO_REF}
    net, K, aug = cd.CONFIG[ch]; return {**common, "net": net, "variant": "full_network", "n_classes": K, "augment": aug, "seed": (4000 if p == "G4" else 3000) + k, "epochs": cd.EPOCH, "batch": cd.BATCH, "epoch_saved": list(EPOCH_SAVED)}


def finished(c, l):
    d = c["OUT"] / run_name(*l)
    if not ((d / "metrics.json").is_file() and (d / "predictions.npz").is_file()):
        return False
    if json.loads((d / "metrics.json").read_text(encoding="utf-8"))["config"] != run_config(c, l):
        raise ValueError(f"The stored run has another configuration or other data: {d}. Remove the old results from Input and run again.")
    return True


class ScoreStore(g1.ScoreStore):
    """Image store of stage 1, sharing GPU memory with the store of stage C+D."""

    def __init__(s, k):
        s.name, s.x, s.dev, s.mean_rgb, s.std_rgb = "score", k.x, k.dev, k.mean_rgb, k.std_rgb


def open_store(c, name, dev):
    import torch
    if dev.type == "cuda":
        torch.cuda.empty_cache(); torch.backends.cudnn.benchmark = True
    return (hl.make_net("ResNet18"), cd.Store(c, dev)) if name == "image" else (hl.make_net(name), hl.ImageStore(c, name, dev))


def one_run(c, l, orig, store, nd):
    import torch
    p, k, ch, b = l; t0 = time.time(); h = run_config(c, l); dev = store.dev; d = c["OUT"] / run_name(*l); d.mkdir(parents=True, exist_ok=True); tr_, te_ = subset(c, l); tr, te = torch.tensor(tr_, device=dev), torch.tensor(te_, device=dev); true = cd.class_label(nd, h["n_classes"]); y = torch.tensor(true, device=dev)[tr]
    if p == "G1":
        variant = h["variant"]; wo = ScoreStore(store) if variant == "full_network" else store; tuned, head, body = g1.build_model(orig, variant, h["seed"], dev); ls = g1.fit(tuned, head, body, wo, variant, tr, y, h["seed"]); x = hl.predictions(tuned, wo, variant, te); predicted = (x > .5).astype(np.uint8); save = {"predicted": predicted, "p": x.astype(np.float32)}
    else:
        tuned, ls, median = fit(ch, store, tr, y, h["seed"], te); x = cd.predictions(tuned, store, te); predicted = x.argmax(1).astype(np.uint8); save = {"predicted": predicted, "p": x.astype(np.float16), **{f"predicted_ep{e:02d}": v for e, v in median.items()}}
    if not np.isfinite(x).all():
        raise RuntimeError(f"{d.name}: the predictions contain non-finite values.")
    right = float((predicted == true[te_]).mean()); np.savez_compressed(d / "predictions.npz", **save)
    hl.write_json(d / "metrics.json", {"config": h, "n_train_images": len(tr), "n_test_images": len(te), "history": ls, "test_share_right": round(right, 5), "seconds_whole_run": round(time.time() - t0, 1), "torch": str(torch.__version__), "device_name": torch.cuda.get_device_name() if dev.type == "cuda" else "CPU"})
    print(f"DONE {d.name} | {(time.time() - t0) / 60:.1f} min | last loss {ls[-1]['train_loss']:.4f} | correct {100 * right:.1f}% of the test images", flush=True)


def _nd(c):
    nd = pd.read_csv(c["TMP"] / "index_table.csv", dtype=str); c["n_images"] = len(nd); return nd


def step_measure(c):
    """Runs a few dozen steps of every configuration: shows errors at once and estimates the hours. Uses the existing speed functions of stage 1 and stage C+D."""
    import torch
    dev = hl.device_name(); nd = _nd(c); pace, n = {}, {}; old, cd.build_net = cd.build_net, build_that_net
    for name in ("DINOv2", "ResNet18", "image"):
        orig = store = None; orig, store = open_store(c, name, dev)
        for l in {x[2]: x for x in ds_run(1) if store_of(x) == name}.values():
            tr = torch.tensor(subset(c, l)[0], device=dev); h = run_config(c, l); y = torch.tensor(cd.class_label(nd, h["n_classes"]), device=dev)[tr]; b = 100 if dev.type == "cuda" else 2; n[l[2]] = len(tr)
            pace[l[2]] = g1.fit(*g1.build_model(orig, h["variant"], 0, dev), ScoreStore(store) if name == "image" else store, h["variant"], tr, y, 0, b) if l[0] == "G1" else cd.fit(l[2], store, tr, y, 0, b)
    cd.build_net = old; secs = {t: n[t] * cd.EPOCH / v + 40 for t, v in pace.items()}; hl.write_json(c["TMP"] / "estimate.json", {"speed": pace, "seconds_per_run": secs})
    print("Measured speed (images/s):", {t: round(v) for t, v in pace.items()}); print("Estimated time per run (min):", {t: round(v / 60, 1) for t, v in secs.items()}, flush=True)


_root_build_net = cd.build_net


def build_that_net(net, n_classes, seed_id, dev):
    """Makes cd.fit (used only for measuring the speed) aware of MobileNetV2, without circular calls."""
    if net != "MobileNetV2":
        return _root_build_net(net, n_classes, seed_id, dev)
    return build_net(net, n_classes, seed_id, dev)


def step_run(c, gpu):
    dev = hl.device_name(); nd = _nd(c); key_name = c["TMP"] / "key_name"; key_name.mkdir(exist_ok=True); u = json.loads((c["TMP"] / "estimate.json").read_text(encoding="utf-8"))["seconds_per_run"]; form = orig = store = None
    for name in (("image", "DINOv2", "ResNet18") if gpu % 2 == 0 else ("DINOv2", "ResNet18", "image")):      # GPU 0 does the networks trained in full first, GPU 1 does the light part and then helps
        for l in [x for x in ds_run(c["n_pairs"]) if store_of(x) == name]:
            if finished(c, l):
                continue
            if time.time() + 1.15 * u[l[2]] > c["deadline"]:
                print(f"The session is about to end, not starting run {run_name(*l)}.", flush=True); return
            try:
                os.close(os.open(key_name / run_name(*l), os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
            if form != name:
                orig = store = None; orig, store = open_store(c, name, dev); form = name
            one_run(c, l, orig, store, nd)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(); a.add_argument("step", choices=["image", "net", "measure", "execute"]); a.add_argument("--config", required=True); a.add_argument("--net", choices=hl.NET); a.add_argument("--gpu", type=int, default=0); a = a.parse_args(); c = hl.read_config(a.config); hl.build_index = cd.build_index
    {"image": lambda: hl.step_images(c), "net": lambda: hl.step_net(c, a.net), "measure": lambda: step_measure(c), "execute": lambda: step_run(c, a.gpu)}[a.step]()
