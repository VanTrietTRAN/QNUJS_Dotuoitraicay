# DG37, stage 1 - training. Reuses the image reading and the network bodies of dg37_training.py (notebook 2), adds ResNet18 trained in full.
# Differs from notebook 2: no validation set, always keeps the model of the last epoch; one seed per split pair; stores the probabilities of every image.
import argparse, hashlib, json, math, os, random, sys, time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import dg37_training as hl
from dg37_stage1_analysis import SIDE_A, SIDE_ABC, CH5, PARENT

EPOCH = int(os.environ.get("DG37_EPOCH", 15))                     # the environment variable is only for local tests; on Kaggle it is always 15
N_TRIAL = int(os.environ.get("DG37_N_TRIAL", 256))
BATCH, LR_HEAD, LR_BODY, WD = 32, 1e-3, 1e-4, 1e-4                 # same as in notebook 2


def run_list(c):
    """Order of the runs: all of pair 0, then pair 1..., so that the first pairs are complete if the session stops midway."""
    a = [("abc", k, b, *x.split()) for k in range(c["n_pairs"]) for x in CH5 for b in SIDE_ABC]
    return a + [("A", k, b, *x.split()) for k in range(c["n_parts_A"]) for x in PARENT for b in SIDE_A]


def run_name(n, k, b, net, variant):
    return f"{n}__{k:02d}__{b}__{net}__{variant}"


def build_index(c):
    nd = pd.read_csv(c["DL"] / "images.csv", dtype=str); Z = np.load(c["DL"] / "split.npz"); scored = pd.read_csv(c["DL"] / "scored.csv", keep_default_na=False)
    tr = {k: Z[k] for k in Z.files if not k.startswith("test__")}; tr = {k: v for k, v in tr.items() if int(k.split("__")[1]) < c["n_pairs" if k.startswith("abc") else "n_parts_A"]}
    scored = scored[np.where(scored.group == "abc", scored.pair < c["n_pairs"], scored.pair < c["n_parts_A"])]
    if c["mode"] == "trial":                                         # trial: a few hundred images, still with every type of run
        trial = pd.Series([hashlib.sha256(s.encode()).hexdigest() for s in nd.sha256]).rank().values
        tr = {k: np.sort(v[np.argsort(trial[v])[:N_TRIAL]]) for k, v in tr.items()}; scored = scored.assign(_t=trial[scored.pos]).sort_values("_t").groupby(["group", "pair", "level"]).head(60).sort_index()
    right = np.unique(np.concatenate([*tr.values(), scored.pos.values])) if c["mode"] == "trial" else np.arange(len(nd))
    joined = np.full(len(nd), -1); joined[right] = np.arange(len(right))
    np.savez_compressed(c["TMP"] / "train.npz", **{k: joined[v] for k, v in tr.items()}); np.save(c["OUT"] / "image_order.npy", right.astype(np.int32)); scored.to_csv(c["TMP"] / "scored.csv", index=False)
    needed = nd.iloc[right][["sha256", "dataset", "file", "category", "label"]].reset_index(drop=True)
    return needed, pd.DataFrame({"way": [], "subset": []})


class ScoreStore:
    """224x224 images moved directly to the GPU, for the network trained in full."""

    def __init__(s, c, dev):
        import torch
        X = np.load(c["TMP"] / "image.npy", mmap_mode="r"); s.name, s.dev = "score", dev
        s.x = torch.empty(X.shape, dtype=torch.uint8, device=dev)
        for a in range(0, len(X), 1024):
            s.x[a:a + 1024] = torch.from_numpy(np.array(X[a:a + 1024])).to(dev)
        s.mean_rgb, s.std_rgb = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))

    def get(s, variant, i):
        import torch
        return ((s.x[i].permute(0, 3, 1, 2).float().div(255) - s.mean_rgb) / s.std_rgb).contiguous(memory_format=torch.channels_last)


def build_model(net_root, variant, seed_id, dev):
    if variant != "full_network":
        return hl.build_model(net_root, variant, seed_id, dev)
    import copy, torch
    from torch import nn
    random.seed(seed_id); torch.manual_seed(seed_id)
    head = nn.Linear(net_root[3], 2).to(dev); body = copy.deepcopy(net_root[0]).to(dev, memory_format=torch.channels_last).requires_grad_(True)
    return nn.Sequential(body, head), head, body


def ok_mode(tuned, head, variant):
    """full_network: BatchNorm is updated as usual. The other two: as in notebook 2, only the head is in train mode, BatchNorm unchanged."""
    if variant == "full_network":
        tuned.train()
    else:
        tuned.eval(); head.train()


def fit(tuned, head, body, store, variant, tr, y, seed_id, n_steps=None):
    """Trains for EPOCH epochs (or n_steps steps, to measure the speed). Returns the history."""
    import torch
    dev = store.dev; amp = dev.type == "cuda"; tally = torch.bincount(y, minlength=2).float()
    loss = torch.nn.CrossEntropyLoss(weight=len(y) / (2 * tally)); group = [{"params": head.parameters(), "lr": LR_HEAD}]
    if body is not None:
        group.append({"params": list(body.parameters()), "lr": LR_BODY})
    optimizer = torch.optim.AdamW(group, weight_decay=WD); tl = torch.amp.GradScaler("cuda", enabled=amp); ls = []; ok_mode(tuned, head, variant)
    if n_steps:
        hour = None
        for b in range(n_steps + 10):                                 # the first 10 steps are a warm-up and are not timed
            if b == 10:
                torch.cuda.synchronize() if amp else None; hour = time.time()
            i = torch.randint(len(y), (BATCH,), device=dev); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                l = loss(tuned(store.get(variant, tr[i])), y[i])
            tl.scale(l).backward(); tl.step(optimizer); tl.update()
        torch.cuda.synchronize() if amp else None
        return n_steps * BATCH / (time.time() - hour)
    for ep in range(1, EPOCH + 1):
        t0 = time.time(); th = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed_id * 1000 + ep)).to(dev); total = torch.zeros((), device=dev)
        for a in range(0, len(y), BATCH):
            i = th[a:a + BATCH]
            if variant == "full_network" and len(i) < 2:                    # BatchNorm needs at least 2 images
                continue
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                l = loss(tuned(store.get(variant, tr[i])), y[i])
            tl.scale(l).backward(); tl.step(optimizer); tl.update(); total += l.detach() * len(i)
        ls.append({"epoch": ep, "train_loss": float(total) / len(y), "secs": round(time.time() - t0, 3)})
        if not math.isfinite(ls[-1]["train_loss"]):
            raise RuntimeError(f"loss is not finite at epoch {ep}")
    return ls


def one_run(c, store, net_root, run, T, label):
    import torch
    n, k, b, net, variant = run; dev = store.dev; seed_id = (1000 if n == "abc" else 2000) + k
    ch = {"protocol": "stage1", "package_hash": c["package_hash"], "plan_hash": c["plan_hash"], "mode": c["mode"], "group": n, "pair": k, "side": b, "net": net, "variant": variant, "seed": seed_id, "epochs": EPOCH, "batch": BATCH, "head_lr": LR_HEAD, "backbone_lr": LR_BODY, "weight_decay": WD,
          "epoch_chosen_by": "epoch last", "dino_ref": hl.DINO_REF, "resnet_weights": "IMAGENET1K_V1"}
    d = c["OUT"] / run_name(*run); d.mkdir(parents=True, exist_ok=True)
    if (d / "metrics.json").is_file():
        old = json.loads((d / "metrics.json").read_text(encoding="utf-8"))["config"]
        if old != ch or not (d / "predictions.npy").is_file():
            raise ValueError(f"The stored run has another configuration or other data: {d}. Delete this folder to run it again.")
        return
    t0 = time.time(); tr = torch.tensor(T[f"{n}__{k:02d}__{b}"], device=dev); y = label[tr]
    tuned, head, body = build_model(net_root, variant, seed_id, dev); ls = fit(tuned, head, body, store, variant, tr, y, seed_id)
    p = hl.predictions(tuned, store, variant, torch.arange(len(label), device=dev))
    if not np.isfinite(p).all():
        raise RuntimeError(f"{d.name}: the predictions contain non-finite values.")
    np.save(d / "predictions.npy", p.astype(np.float32)); torch.save({"config": ch, "weights": {a: (v.half() if v.is_floating_point() else v).cpu() for a, v in tuned.state_dict().items()}}, d / "model.pt")
    hl.write_json(d / "metrics.json", {"config": ch, "n_train_images": len(y), "history": ls, "seconds_whole_run": round(time.time() - t0, 1), "torch": str(torch.__version__), "device_name": torch.cuda.get_device_name() if dev.type == "cuda" else "CPU"})
    print(f"DONE {d.name} | {(time.time()-t0)/60:.1f} min | last loss {ls[-1]['train_loss']:.4f}", flush=True)


def _store(c, name, dev):
    import torch
    if dev.type == "cuda":
        torch.cuda.empty_cache(); torch.backends.cudnn.benchmark = True      # the image size is fixed, so let the library pick the fastest algorithm
    return (hl.make_net("ResNet18"), ScoreStore(c, dev)) if name == "score" else (hl.make_net(name), hl.ImageStore(c, name, dev))


def step_measure(c):
    """Measures the real speed of every configuration, then estimates the hours of the whole official run."""
    import torch
    dev = hl.device_name(); nd = pd.read_csv(c["TMP"] / "index_table.csv", dtype=str); y = torch.tensor((nd.label == "Rotten").astype(int).values, device=dev); tr = torch.arange(len(y), device=dev); pace = {}
    for name, VARIANT in (("DINOv2", ("frozen", "finetune")), ("ResNet18", ("frozen", "finetune")), ("score", ("full_network",))):
        orig, store = _store(c, name, dev)
        for variant in VARIANT:
            tuned, head, body = build_model(orig, variant, 0, dev); m = "ResNet18" if name == "score" else name
            pace[f"{m} {variant}"] = fit(tuned, head, body, store, variant, tr, y, 0, 150 if dev.type == "cuda" else 3)
        orig = store = None
    Z = np.load(c["DL"] / "split.npz"); secs = {"abc": 0.0, "A": 0.0}
    for n, k, b, net, variant in run_list({"n_pairs": 10, "n_parts_A": 10}):
        secs[n] += len(Z[f"{n}__{k:02d}__{b}"]) * EPOCH / pace[f"{net} {variant}"] + 15
    print("Measured speed (images/s):", {k: round(v) for k, v in pace.items()}); hl.write_json(c["TMP"] / "estimate.json", {"speed": pace, "secs": secs})


def step_run(c, gpu):
    dev = hl.device_name(); import torch
    nd = pd.read_csv(c["TMP"] / "index_table.csv", dtype=str); label = torch.tensor((nd.label == "Rotten").astype(int).values, device=dev); Z = np.load(c["TMP"] / "train.npz"); T = {k: Z[k].astype(np.int64) for k in Z.files}
    store_of = lambda l: "score" if l[4] == "full_network" else l[3]
    order = (("score", "DINOv2", "ResNet18") if gpu % 2 == 0 else ("DINOv2", "ResNet18", "score"))       # GPU 0 does the networks trained in full first, GPU 1 does the rest and then helps
    DS = run_list(c); key_name = c["TMP"] / "key_name"; key_name.mkdir(exist_ok=True); form = None
    for name in order:
        for l in [x for x in DS if store_of(x) == name]:
            if time.time() > c["deadline"]:
                print("The session is about to end: no new runs are started.", flush=True); return
            try:
                os.close(os.open(key_name / run_name(*l), os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
            if form != name and not (c["OUT"] / run_name(*l) / "metrics.json").is_file():
                orig = store = None; orig, store = _store(c, name, dev); form = name
            if form != name:                                            # run already present: only check the configuration
                store = type("K", (), {"dev": dev})(); orig = None
            one_run(c, store, orig, l, T, label)


def step_neighbours(c):
    """Nearest training image by frozen DINOv2 features, for every scored image and every training set."""
    F = np.load(c["TMP"] / "DINOv2_f.npy"); F = F / np.linalg.norm(F, axis=1, keepdims=True); Z = np.load(c["TMP"] / "train.npz"); pos = np.load(c["OUT"] / "image_order.npy"); joined = {v: i for i, v in enumerate(pos.tolist())}
    q = pd.read_csv(c["TMP"] / "scored.csv", keep_default_na=False); output = []
    for k in Z.files:
        n, pair, b = k.split("__"); g = q[(q.group == n) & (q.pair == int(pair))]; h = np.array([joined[v] for v in g.pos]); tr = Z[k]; S = F[h] @ F[tr].T; j = S.argmax(1)
        output.append(pd.DataFrame({"group": n, "pair": int(pair), "side": b, "pos": g.pos.values, "nearest_pos": pos[tr[j]], "cos": S[np.arange(len(h)), j].round(5)}))
    hl.write_csv(c["OUT"] / "neighbours.csv", pd.concat(output, ignore_index=True))


def step_summary(c):
    import dg37_stage1_analysis as pt
    ds = [run_name(*l) for l in run_list(c)]; having = [d for d in ds if (c["OUT"] / d / "metrics.json").is_file()]; print(f"Present: {len(having)}/{len(ds)} runs")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    if having:
        pt.print_out(pt.execute(c["DL"], c["OUT"], repeat=pt.B if c["mode"] == "complete" else 300))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(); a.add_argument("step", choices=["image", "net", "measure", "execute", "neighbour", "summary"]); a.add_argument("--config", required=True)
    a.add_argument("--net", choices=hl.NET); a.add_argument("--gpu", type=int, default=0); a = a.parse_args(); c = hl.read_config(a.config); hl.build_index = build_index
    {"image": lambda: hl.step_images(c), "net": lambda: hl.step_net(c, a.net), "measure": lambda: step_measure(c), "execute": lambda: step_run(c, a.gpu), "neighbour": lambda: step_neighbours(c), "summary": lambda: step_summary(c)}[a.step]()
