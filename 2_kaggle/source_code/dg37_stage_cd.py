# DG37, stage C+D - 80 training runs: 10 split pairs x 2 training sets x 4 configurations. All networks are trained in full.
#   r18_2_plain  ResNet18, 2 classes, NO augmentation, constant learning rate (same as the configuration "full network" of stage 1: link to the earlier experiment)
#   r18_2_aug    ResNet18, 2 classes, with augmentation and learning rate schedule
#   r18_24_aug   ResNet18, 24 classes (12 kinds of produce x fresh/rotten), with augmentation and learning rate schedule
#   cnx_24_aug   ConvNeXt-Tiny, 24 classes, with augmentation and learning rate schedule
# Every step changes one thing only. Locked plan: 1_data/PLAN_STAGE_CD.md. Reuses the image reading of dg37_training.py. Always keeps the model of the last epoch.
import argparse, hashlib, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

import dg37_training as hl

CONFIG = {"cnx_24_aug": ("ConvNeXt-Tiny", 24, True), "r18_24_aug": ("ResNet18", 24, True), "r18_2_aug": ("ResNet18", 2, True), "r18_2_plain": ("ResNet18", 2, False)}      # sorted from heavy to light
N_PAIRS, SIDE = 10, (1, 2)
EPOCH, BATCH, LR_HEAD, LR_BODY, WD, WARMUP = int(os.environ.get("DG37_EPOCH", 15)), int(os.environ.get("DG37_LO", 32)), 1e-3, 1e-4, 1e-4, 1          # the environment variable is only for local tests
CUT, RATIO, ORIG, SAMPLE = (.5, 1.0), (3 / 4, 4 / 3), 30.0, .2          # augmentation: keeps 50-100% of the area, aspect ratio, rotation up to 30 degrees, brightness/contrast/saturation +-20%; horizontal flip 50%
PRODUCE12 = ("Apple", "Banana", "BellPepper", "BitterGourd", "Carrot", "Cucumber", "Mango", "Okra", "Orange", "Potato", "Strawberry", "Tomato")


def file_hash(p):
    return hashlib.sha256(Path(p).read_text(encoding="utf-8").rstrip().encode()).hexdigest()[:16]


def class_label(nd, n_classes):
    """2 classes: fresh 0, rotten 1. 24 classes: 2 x index of the kind + (0 fresh, 1 rotten)."""
    h = (nd.label == "Rotten").astype(int).values
    return h if n_classes == 2 else 2 * nd.category.map({t: i for i, t in enumerate(PRODUCE12)}).astype(int).values + h


def ds_run(n_pairs):
    """Finishes one split pair before the next: if the session stops midway, the first pairs are complete."""
    return [(k, c, b) for k in range(n_pairs) for c in CONFIG for b in SIDE]


run_name = lambda k, c, b: f"pair{k:02d}__{c}__train{b}"


def build_index(c):
    nd = pd.read_csv(c["DL"] / "images.csv", dtype=str); return nd[["sha256", "dataset", "file", "category", "label"]], pd.DataFrame({"way": [], "subset": []})


class Store:
    """224 x 224 images moved directly to the GPU; augmentation is also done on the GPU."""

    def __init__(s, c, dev):
        import torch
        X = np.load(c["TMP"] / "image.npy", mmap_mode="r"); s.dev = dev; s.x = torch.empty(X.shape, dtype=torch.uint8, device=dev)
        for a in range(0, len(X), 1024):
            s.x[a:a + 1024] = torch.from_numpy(np.array(X[a:a + 1024])).to(dev)
        s.mean_rgb, s.std_rgb = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))

    def get(s, i, g=None):
        """g = random generator switches the augmentation on."""
        import torch
        x = s.x[i].permute(0, 3, 1, 2).float().div(255)
        if g is not None:
            x = augment(x, g)
        return ((x - s.mean_rgb) / s.std_rgb).contiguous(memory_format=torch.channels_last)


def augment(x, g):
    import torch
    n, dev = len(x), x.device; u = lambda a, b, k=n: torch.rand(k, device=dev, generator=g) * (b - a) + a
    dt, tl = u(*CUT), torch.exp(u(math.log(RATIO[0]), math.log(RATIO[1]))); w, h = (torch.sqrt(dt * tl)).clamp(max=1), (torch.sqrt(dt / tl)).clamp(max=1); cx, cy = u(-1, 1) * (1 - w), u(-1, 1) * (1 - h); r = u(-ORIG, ORIG) * math.pi / 180; flip = torch.where(torch.rand(n, device=dev, generator=g) < .5, -1.0, 1.0)
    c, s = torch.cos(r), torch.sin(r); M = torch.stack([torch.stack([c * w * flip, -s * h, cx], 1), torch.stack([s * w * flip, c * h, cy], 1)], 1)
    x = torch.nn.functional.grid_sample(x, torch.nn.functional.affine_grid(M, x.shape, align_corners=False), mode="bilinear", padding_mode="reflection", align_corners=False)
    v = lambda: u(1 - SAMPLE, 1 + SAMPLE).view(-1, 1, 1, 1); x = (x * v()).clamp(0, 1); gray = lambda z: (z * torch.tensor([.299, .587, .114], device=dev).view(1, 3, 1, 1)).sum(1, keepdim=True)
    dev_ = gray(x).mean((2, 3), keepdim=True); x = (dev_ + (x - dev_) * v()).clamp(0, 1); y = gray(x); return (y + (x - y) * v()).clamp(0, 1)


def build_net(net, n_classes, seed_id, dev):
    import torch
    from torch import nn
    import torchvision.models as tv
    fake = bool(os.environ.get("DG37_WEIGHT_FAKE")); random.seed(seed_id); torch.manual_seed(seed_id)          # fake weights: only for tests on a machine that cannot download the weights
    if net == "ResNet18":
        m = tv.resnet18(weights=None if fake else tv.ResNet18_Weights.IMAGENET1K_V1); torch.manual_seed(seed_id); m.fc = head = nn.Linear(m.fc.in_features, n_classes)
    else:
        m = tv.convnext_tiny(weights=None if fake else tv.ConvNeXt_Tiny_Weights.IMAGENET1K_V1); torch.manual_seed(seed_id); m.classifier[2] = head = nn.Linear(m.classifier[2].in_features, n_classes)
    m = m.to(dev, memory_format=torch.channels_last); d = {id(p) for p in head.parameters()}; return m, [p for p in m.parameters() if id(p) in d], [p for p in m.parameters() if id(p) not in d]


def fit(ch, store, tr, y, seed_id, n_steps=None):
    """Trains for EPOCH epochs, or only n_steps steps to measure the speed. Returns (network, history) or images per second."""
    import torch
    net, K, aug = CONFIG[ch]; dev = store.dev; amp = dev.type == "cuda"; m, head, body = build_net(net, K, seed_id, dev); tally = torch.bincount(y, minlength=K).float()
    if (tally == 0).any():
        raise RuntimeError("Some class has no training image.")
    loss = torch.nn.CrossEntropyLoss(weight=len(y) / (K * tally)); start = torch.optim.AdamW([{"params": head, "lr": LR_HEAD}, {"params": body, "lr": LR_BODY}], weight_decay=WD); tl = torch.amp.GradScaler("cuda", enabled=amp)
    new, total_step = math.ceil(len(y) / BATCH), math.ceil(len(y) / BATCH) * EPOCH; warmup = WARMUP * new; he = (lambda b: (b + 1) / warmup if b < warmup else .5 * (1 + math.cos(math.pi * (b - warmup) / max(total_step - warmup, 1)))) if aug else (lambda b: 1.0); schedule = torch.optim.lr_scheduler.LambdaLR(start, he)
    g = torch.Generator(device=dev).manual_seed(seed_id * 7 + 1) if aug else None; ls = []; m.train(); hour, tally_b = None, 0

    def step(i):
        start.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            l = loss(m(store.get(tr[i], g)), y[i])
        tl.scale(l).backward(); tl.step(start); tl.update(); return l.detach()
    if n_steps:
        dataset = 10 if amp else 1                                              # the first few steps are a warm-up and are not timed
        for b in range(n_steps + dataset):
            if b == dataset:
                torch.cuda.synchronize() if amp else None; hour = time.time()
            l = step(torch.randint(len(y), (BATCH,), device=dev))
        torch.cuda.synchronize() if amp else None
        if not math.isfinite(float(l)):
            raise RuntimeError(f"{ch}: loss is not finite while measuring the speed.")
        return n_steps * BATCH / (time.time() - hour)
    for ep in range(1, EPOCH + 1):
        t0 = time.time(); th = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed_id * 1000 + ep)).to(dev); total = torch.zeros((), device=dev)
        for a in range(0, len(y), BATCH):
            i = th[a:a + BATCH]
            if len(i) >= 2:                                                 # BatchNorm needs at least 2 images
                total += step(i) * len(i)
            schedule.step()
        ls.append({"epoch": ep, "train_loss": float(total) / len(y), "secs": round(time.time() - t0, 2)})
        if not math.isfinite(ls[-1]["train_loss"]):
            raise RuntimeError(f"loss is not finite at epoch {ep}")
    return m, ls


def predictions(m, store, pos, lo=256):
    import torch
    m.eval(); output = []
    with torch.no_grad():
        for a in range(0, len(pos), lo):
            with torch.autocast(store.dev.type, dtype=torch.float16, enabled=store.dev.type == "cuda"):
                z = m(store.get(pos[a:a + lo]))
            output.append(z.float().softmax(1).cpu())
    return torch.cat(output).numpy()


def run_config(c, k, ch, b):
    net, K, aug = CONFIG[ch]
    return {"protocol": "stage_cd", "package_hash": c["package_hash"], "split_hash": c["split_hash"], "plan_hash": c["plan_hash"], "source_hash": c["source_hash"], "mode": c["mode"], "pair": k, "train": b, "config": ch, "net": net, "n_classes": K, "augment": aug, "seed": 3000 + k, "epochs": EPOCH, "batch": BATCH, "head_lr": LR_HEAD, "backbone_lr": LR_BODY, "weight_decay": WD, "weights": "IMAGENET1K_V1", "epoch_chosen_by": "epoch last"}


def one_run(c, store, nd, Z, k, ch, b):
    import torch
    d = c["OUT"] / run_name(k, ch, b); d.mkdir(parents=True, exist_ok=True); h = run_config(c, k, ch, b); t0 = time.time(); dev = store.dev; label = torch.tensor(class_label(nd, h["n_classes"]), device=dev); tr = torch.tensor(Z[f"{k:02d}__{b}"].astype(np.int64), device=dev); te = Z[f"{k:02d}__test"].astype(np.int64)
    m, ls = fit(ch, store, tr, label[tr], h["seed"]); p = predictions(m, store, torch.tensor(te, device=dev))
    if not np.isfinite(p).all():
        raise RuntimeError(f"{d.name}: the predictions contain non-finite values.")
    right = float((p.argmax(1) == class_label(nd, h["n_classes"])[te]).mean()); np.savez_compressed(d / "predictions.npz", predicted=p.argmax(1).astype(np.uint8), p=p.astype(np.float16))
    hl.write_json(d / "metrics.json", {"config": h, "n_train_images": len(tr), "history": ls, "test_share_right": round(right, 5), "seconds_whole_run": round(time.time() - t0, 1), "torch": str(torch.__version__), "device_name": torch.cuda.get_device_name() if dev.type == "cuda" else "CPU"})
    print(f"DONE {d.name} | {(time.time() - t0) / 60:.1f} min | last loss {ls[-1]['train_loss']:.4f} | correct {100 * right:.1f}% of the test images", flush=True)


def _blur(c):
    import torch
    dev = hl.device_name(); torch.backends.cudnn.benchmark = True; return dev, pd.read_csv(c["TMP"] / "index_table.csv", dtype=str), np.load(c["split"]), Store(c, dev)


def finished(c, k, ch, b):
    d = c["OUT"] / run_name(k, ch, b)
    if not ((d / "metrics.json").is_file() and (d / "predictions.npz").is_file()):
        return False
    if json.loads((d / "metrics.json").read_text(encoding="utf-8"))["config"] != run_config(c, k, ch, b):
        raise ValueError(f"The stored run has another configuration or other data: {d}. Remove the old results from Input and run again.")
    return True


def step_measure(c, gpu):
    """Runs a few dozen steps of every configuration: shows errors at once and estimates the hours."""
    import torch
    dev, nd, Z, store = _blur(c); pace = {}
    for ch in CONFIG:
        tr = torch.tensor(Z["00__1"].astype(np.int64), device=dev); y = torch.tensor(class_label(nd, CONFIG[ch][1]), device=dev)[tr]; pace[ch] = fit(ch, store, tr, y, 0, 100 if dev.type == "cuda" else 2)
    n = np.mean([len(Z[f"{k:02d}__{b}"]) for k in range(N_PAIRS) for b in SIDE]); secs = {ch: n * EPOCH / v + 25 for ch, v in pace.items()}; hl.write_json(c["TMP"] / "estimate.json", {"speed": pace, "seconds_per_run": secs})
    print("Measured speed (images/s):", {k: round(v) for k, v in pace.items()}); print("Estimated time per run (min):", {k: round(float(v) / 60, 1) for k, v in secs.items()}, flush=True)


def step_run(c, gpu):
    dev, nd, Z, store = _blur(c); key_name = c["TMP"] / "key_name"; key_name.mkdir(exist_ok=True); g = json.loads((c["TMP"] / "estimate.json").read_text(encoding="utf-8"))["seconds_per_run"]
    for k, ch, b in ds_run(c["n_pairs"]):
        if finished(c, k, ch, b):
            continue
        if time.time() + 1.15 * g[ch] > c["deadline"]:
            print(f"The session is about to end, not starting run {run_name(k, ch, b)}.", flush=True); return
        try:
            os.close(os.open(key_name / run_name(k, ch, b), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        one_run(c, store, nd, Z, k, ch, b)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(); a.add_argument("step", choices=["image", "measure", "execute"]); a.add_argument("--config", required=True); a.add_argument("--gpu", type=int, default=0); a = a.parse_args(); c = hl.read_config(a.config); hl.build_index = build_index
    {"image": lambda: hl.step_images(c), "measure": lambda: step_measure(c, a.gpu), "execute": lambda: step_run(c, a.gpu)}[a.step]()
