# DG37 - trains DINOv2 ViT-S/14 and ResNet18 (frozen, last block fine-tuned) on two splits, 3 seeds: 24 runs.
# The notebook dg37-2-training calls this file step by step: images -> network -> run -> summary.
#
# Keeps the hyperparameters of the earlier project: 15 epochs, batch 32, AdamW, head lr 1e-3, last block lr 1e-4, weight decay 1e-4,
# CrossEntropy with class weights, epoch chosen by validation Macro-F1, network in eval mode, no image augmentation.
# The network body does not change and the input images are fixed, so the input of the fine-tuned block is fixed too: compute it once,
# store it (z), then run only the last block. Same result as running the whole network, up to float16 rounding.
import argparse, copy, csv, hashlib, io, json, math, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

DINO_REF = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"   # the DINOv2 version of the earlier project
NET, VARIANT, WAY = ("DINOv2", "ResNet18"), ("frozen", "finetune"), ("orig", "clean")
LABEL = {"Fresh": 0, "Rotten": 1}
LEAK_LEVEL = ("byte_identical", "same_original", "near_duplicate", "without")


def read_config(p):
    c = json.loads(Path(p).read_text(encoding="utf-8"))
    c["TMP"], c["OUT"], c["DL"] = Path(c["tmp"]) / c["mode"], Path(c["output"]) / c["mode"], Path(c["data"])
    c["TMP"].mkdir(parents=True, exist_ok=True); c["OUT"].mkdir(parents=True, exist_ok=True)
    return c


def write_json(p, v):
    t = Path(str(p) + ".part"); t.write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding="utf-8"); t.replace(p)


def write_csv(p, df):
    t = Path(str(p) + ".part"); df.to_csv(t, index=False, encoding="utf-8"); t.replace(p)


# ---------- Step 1: choose the images, decode once ----------
def build_index(c):
    """index.csv: one row per distinct image. sets.csv: every (split, set, image, number of files)."""
    split = pd.read_csv(c["DL"] / "split.csv", dtype=str)
    nd = pd.read_csv(c["DL"] / "content_and_clusters.csv", dtype=str)
    common = pd.read_csv(c["DL"] / "common_test.csv", dtype=str)
    subset = split.groupby(["way", "subset", "sha256", "label", "category"]).size().rename("n_files").reset_index()
    f_m = c["DL"] / "mendeley.csv"
    m = pd.read_csv(f_m, dtype=str) if f_m.is_file() and c.get("orig_mendeley") else None
    if m is not None:
        m = m[m.for_trial == "True"]
    if c["mode"] == "trial":  # trial: a few dozen images per set, still including the common test part
        r, C = random.Random(42), set(common.sha256)
        g = []
        for (way, t, label), b in subset.groupby(["way", "subset", "label"]):
            b = b.sample(frac=1, random_state=r.randint(0, 9999))
            if t == "test":
                b = pd.concat([b[b.sha256.isin(C)].sort_values("sha256").head(48), b[~b.sha256.isin(C)].head(24)])
            g.append(b.head({"train": 128, "val": 48}.get(t, 72)))
        subset = pd.concat(g)
        m = None if m is None else m.groupby(["category", "label"]).head(6)
    needed = nd[nd.sha256.isin(set(subset.sha256))][["sha256", "dataset", "file", "category", "label"]]
    if m is not None:
        needed = pd.concat([needed, m[["sha256", "file", "category", "label"]].assign(dataset="mendeley")])
    needed = needed.drop_duplicates("sha256").sort_values(["dataset", "sha256"]).reset_index(drop=True)
    pos = pd.Series(needed.index, index=needed.sha256)
    subset["pos"] = subset.sha256.map(pos)
    assert subset.pos.notna().all(), "split.csv contains images that are not in content_and_clusters.csv"
    return needed, subset.sort_values(["way", "subset", "sha256"]).reset_index(drop=True)


def _transform():
    from torchvision import transforms as T
    return T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224)])


def _decode(jobs):
    from PIL import Image
    p_out, n, drop_jobs = jobs
    X, bd = np.lib.format.open_memmap(p_out, mode="r+"), _transform()
    for i, p, sha in drop_jobs:
        b = Path(p).read_bytes()
        if hashlib.sha256(b).hexdigest() != sha:
            raise ValueError(f"The image on disk differs from the recorded hash: {p}")
        with Image.open(io.BytesIO(b)) as im:
            X[i] = np.asarray(bd(im.convert("RGB")))
    return len(drop_jobs)


def step_images(c):
    needed, subset = build_index(c)
    code = hashlib.sha256("".join(needed.sha256).encode()).hexdigest()
    done, p = c["TMP"] / "images_done.txt", c["TMP"] / "image.npy"
    needed.to_csv(c["TMP"] / "index_table.csv", index=False); subset.to_csv(c["TMP"] / "subset.csv", index=False)
    if done.is_file() and done.read_text() == code and p.is_file():
        print("The images were already decoded in this session."); return
    for f in c["TMP"].glob("*_done.txt"):
        f.unlink()
    n = len(needed)
    print(f"Decoding {n:,} images to 224×224, needs {n*150528/2**30:.1f} GB on the temporary disk", flush=True)
    np.lib.format.open_memmap(p, mode="w+", dtype=np.uint8, shape=(n, 224, 224, 3)).flush()
    orig = {**c["orig_dataset"], "mendeley": c.get("orig_mendeley")}
    jobs = [(i, str(Path(orig[b]) / t), s) for i, (b, t, s) in enumerate(zip(needed.dataset, needed.file, needed.sha256))]
    t0, k = time.time(), 0
    block = [(str(p), n, jobs[a:a + 200]) for a in range(0, n, 200)]
    with ProcessPoolExecutor(c.get("n_processes") or os.cpu_count() or 2) as ex:
        for j, m in enumerate(ex.map(_decode, block), 1):
            k += m
            if j % 20 == 0 or k == n:
                print(f"  {k:,}/{n:,} images, {k/(time.time()-t0):.0f} images/s", flush=True)
    done.write_text(code)


# ---------- Step 2: network body (fixed) ----------
def make_net(name):
    """Returns (network up to the features, first fine-tuned block, tail, number of dimensions)."""
    import torch
    from torch import nn

    class TailDINO(nn.Module):
        def __init__(s, block, norm):
            super().__init__(); s.block, s.norm = block, norm

        def forward(s, z):
            return s.norm(s.block(z))[:, 0]

    class TailResNet(nn.Module):
        def __init__(s, l4, pooled):
            super().__init__(); s.l4, s.pooled = l4, pooled

        def forward(s, z):
            return torch.flatten(s.pooled(s.l4(z)), 1)

    if name == "DINOv2":
        if os.environ.get("DG37_DINO_FAKE"):  # only for tests on a machine without internet: same architecture, random weights
            import timm
            torch.manual_seed(0)
            m = timm.create_model("vit_small_patch14_dinov2", pretrained=False, num_classes=0, img_size=224)
        else:
            m = torch.hub.load(f"facebookresearch/dinov2:{DINO_REF}", "dinov2_vits14", pretrained=True, trust_repo=True, skip_validation=True)
        m.eval()
        return m, m.blocks[-1], TailDINO(m.blocks[-1], m.norm), m.embed_dim
    from torchvision.models import ResNet18_Weights, resnet18
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    d, m.fc = m.fc.in_features, nn.Identity()
    m.eval()
    return m, m.layer4, TailResNet(m.layer4, m.avgpool), d


def device_name():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def step_net(c, name):
    import torch
    needed = pd.read_csv(c["TMP"] / "index_table.csv", dtype=str)
    code = hashlib.sha256("".join(needed.sha256).encode()).hexdigest()
    done = c["TMP"] / f"{name}_done.txt"
    if done.is_file() and done.read_text() == code:
        print(f"{name}: already computed in this session."); return
    dev = device_name()
    m, block, below, d = make_net(name)
    m.requires_grad_(False).to(dev)
    keep = {}
    mark = block.register_forward_pre_hook(lambda _, a: keep.__setitem__("z", a[0]))
    X = np.load(c["TMP"] / "image.npy", mmap_mode="r")
    mean_rgb, std_rgb = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    n, lo = len(X), 128 if dev.type == "cuda" else 32
    Z = F = None
    t0 = time.time()
    with torch.no_grad():
        for a in range(0, n, lo):
            x = torch.from_numpy(np.array(X[a:a + lo])).to(dev).permute(0, 3, 1, 2).float().div(255)
            f = m((x - mean_rgb) / std_rgb).float()
            z = keep["z"].half()
            if Z is None:
                Z = np.lib.format.open_memmap(c["TMP"] / f"{name}_z.npy", mode="w+", dtype=np.float16, shape=(n, *z.shape[1:]))
                F = np.lib.format.open_memmap(c["TMP"] / f"{name}_f.npy", mode="w+", dtype=np.float32, shape=(n, d))
                g = below(z.float())  # self-check: the last block run from z must give the features of the whole network
                cos = torch.nn.functional.cosine_similarity(g, f).min().item()
                shift = ((g - f).abs().max() / f.std()).item()
                print(f"{name}: self-check of the stored part, lowest cos {cos:.6f}, largest deviation {shift:.4f} standard deviations", flush=True)
                if not (cos > 0.999 and shift < 0.1):
                    raise RuntimeError(f"{name}: the stored part does not match the full network. Stopped, no training.")
            Z[a:a + lo], F[a:a + lo] = z.cpu().numpy(), f.cpu().numpy()
            if (a // lo) % 40 == 0 or a + lo >= n:
                print(f"  {name}: {min(a+lo, n):,}/{n:,} images, {min(a+lo, n)/(time.time()-t0):.0f} images/s", flush=True)
    if not (np.isfinite(F).all() and all(np.isfinite(Z[i:i + 512]).all() for i in range(0, n, 512))):
        raise RuntimeError(f"{name}: contains infinite values when stored as float16.")
    Z.flush(); F.flush(); mark.remove(); done.write_text(code)


# ---------- Step 3: training ----------
def macro_f1(true, predicted, w=None):
    w = np.ones(len(true)) if w is None else np.asarray(w, float)
    cell = []
    for k in (0, 1):
        right = w[(true == k) & (predicted == k)].sum(); sample = w[true == k].sum() + w[predicted == k].sum()
        cell.append(2 * right / sample if sample else 0.0)
    return float(np.mean(cell))


def run_name(way, net, variant, seed_id):
    return f"{way}__{net}__{variant}__seed{seed_id}"


def run_config(c, way, net, variant, seed_id, amp):
    return {"protocol": 1, "data_hash": c["data_hash"], "mode": c["mode"], "split_way": way, "net": net, "variant": variant, "seed": seed_id,
            "epochs": 15 if c["mode"] == "complete" else 2, "batch": 32, "head_lr": 1e-3, "backbone_lr": 1e-4, "weight_decay": 1e-4,
            "epoch_chosen_by": "val_macro_f1", "dino_ref": DINO_REF, "resnet_weights": "IMAGENET1K_V1", "amp": amp, "pre_saved": "float16"}


class ImageStore:
    """Stored input of one network, moved to the GPU if it fits."""

    def __init__(s, c, name, dev):
        import torch
        s.name, s.dev = name, dev
        s.f = torch.from_numpy(np.load(c["TMP"] / f"{name}_f.npy")).to(dev)
        Z = np.load(c["TMP"] / f"{name}_z.npy", mmap_mode="r")
        s.z = Z
        if dev.type == "cuda" and torch.cuda.mem_get_info(dev)[0] > Z.nbytes + 3 * 2**30:
            s.z = torch.empty(Z.shape, dtype=torch.float16, device=dev)
            for a in range(0, len(Z), 1024):
                s.z[a:a + 1024] = torch.from_numpy(np.array(Z[a:a + 1024])).to(dev)

    def get(s, variant, i):
        import torch
        if variant == "frozen":
            return s.f[i]
        if isinstance(s.z, np.ndarray):
            return torch.from_numpy(s.z[i.cpu().numpy()]).to(s.dev).float()
        return s.z[i].float()


def build_model(net_root, variant, seed_id, dev):
    """New classification head by seed; the tail always starts from the pretrained weights."""
    import torch
    from torch import nn
    random.seed(seed_id); torch.manual_seed(seed_id)
    head = nn.Linear(net_root[3], 2).to(dev)
    if variant == "frozen":
        return head, head, None
    below = copy.deepcopy(net_root[2]).to(dev).eval().requires_grad_(True)
    return nn.Sequential(below, head), head, below


def predictions(tuned, store, variant, pos, lo=256):
    import torch
    tuned.eval(); output = []
    with torch.no_grad():
        for a in range(0, len(pos), lo):
            output.append(tuned(store.get(variant, pos[a:a + lo])).float().softmax(1)[:, 1].cpu())
    return torch.cat(output).numpy()


def write_predictions(p, tables, xs):
    write_csv(p, pd.DataFrame({"sha256": tables.sha256.values, "true_label": tables.label.map(LABEL).values, "predictions": (xs > 0.5).astype(int), "p_rotten": np.round(xs, 8)}))


def one_run(c, store, net_root, way, variant, seed_id, subset, index_table):
    import torch
    dev, net = store.dev, store.name
    amp = dev.type == "cuda"
    ch = run_config(c, way, net, variant, seed_id, amp)
    d = c["OUT"] / run_name(way, net, variant, seed_id); d.mkdir(parents=True, exist_ok=True)
    tuned, head, below = build_model(net_root, variant, seed_id, dev)
    weights = lambda: {k: v.detach().cpu().clone() for k, v in tuned.named_parameters()}

    def load(ts):
        if set(ts) != {k for k, _ in tuned.named_parameters()}:
            raise ValueError(f"{d.name}: the stored weights do not match the model.")
        tuned.load_state_dict(ts, strict=False)  # only the BatchNorm statistics are missing, which do not change

    T = {t: subset[(subset.way == way) & (subset.subset == t)] for t in ("train", "val", "test")}
    outside = index_table[index_table.dataset == "mendeley"]
    pos = {t: torch.tensor(b.pos.values, device=dev) for t, b in T.items()}

    def external_test():
        if len(outside) and not (d / "predictions_mendeley.csv").is_file():
            write_predictions(d / "predictions_mendeley.csv", outside, predictions(tuned, store, variant, torch.tensor(outside.index.values, device=dev)))

    if (d / "metrics.json").is_file():
        old = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        if {**old["config"], "amp": amp} != ch or not (d / "predictions_test.csv").is_file():
            raise ValueError(f"The stored run has another configuration or other data: {d}. Delete this folder to run it again.")
        if len(outside) and not (d / "predictions_mendeley.csv").is_file():
            load(torch.load(d / "best.pt", map_location="cpu", weights_only=True)["weights"])
            external_test(); print(f"{d.name}: finished before, now also tested on Mendeley", flush=True)
        return

    # every file is one training row, so an image with several copies appears several times, as in the earlier project
    tr = torch.tensor(np.repeat(T["train"].pos.values, T["train"].n_files.values), device=dev)
    y = torch.tensor(np.repeat(T["train"].label.map(LABEL).values, T["train"].n_files.values), device=dev)
    tally = torch.bincount(y, minlength=2).float()
    loss = torch.nn.CrossEntropyLoss(weight=len(y) / (2 * tally))
    group = [{"params": head.parameters(), "lr": ch["head_lr"]}]
    if below is not None:
        group.append({"params": list(below.parameters()), "lr": ch["backbone_lr"]})
    optimizer = torch.optim.AdamW(group, weight_decay=ch["weight_decay"])
    tl = torch.amp.GradScaler("cuda", enabled=amp)
    vy, vw = T["val"].label.map(LABEL).values, T["val"].n_files.values
    head_ep, good, best_ts, ls = 1, -1.0, None, []
    score = d / "last.pt"
    if score.is_file():
        s = torch.load(score, map_location="cpu", weights_only=True)
        if s["config"] == ch:
            load(s["blur"]); optimizer.load_state_dict(s["optimizer"]); tl.load_state_dict(s["tl"])
            head_ep, good, best_ts, ls = s["epoch"] + 1, s["good"], s["best_ts"], s["ls"]
            print(f"{d.name}: continues from epoch {head_ep}", flush=True)
    for ep in range(head_ep, ch["epochs"] + 1):
        t0 = time.time()
        th = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed_id * 1000 + ep)).to(dev)
        head.train(); total = torch.zeros((), device=dev)
        for a in range(0, len(y), ch["batch"]):
            i = th[a:a + ch["batch"]]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                l = loss(tuned(store.get(variant, tr[i])), y[i])
            tl.scale(l).backward(); tl.step(optimizer); tl.update()
            total += l.detach() * len(i)
        f = macro_f1(vy, (predictions(tuned, store, variant, pos["val"]) > 0.5).astype(int), vw)
        if f > good:
            good, best_ts = f, weights()
        ls.append({"epoch": ep, "train_loss": float(total) / len(y), "val_macro_f1": f, "secs": round(time.time() - t0, 3)})
        if not math.isfinite(ls[-1]["train_loss"]):
            raise RuntimeError(f"{d.name}: loss is not finite at epoch {ep}")
        if below is not None:
            t = Path(str(score) + ".part")
            torch.save({"config": ch, "epoch": ep, "blur": weights(), "optimizer": optimizer.state_dict(), "tl": tl.state_dict(), "good": good, "best_ts": best_ts, "ls": ls}, t); t.replace(score)
    load(best_ts)
    torch.save({"config": ch, "weights": best_ts}, d / "best.pt")
    xs = predictions(tuned, store, variant, pos["test"]); ty = T["test"].label.map(LABEL).values
    write_predictions(d / "predictions_test.csv", T["test"], xs); external_test()
    results_dir = {"macro_f1_own_test_by_file": macro_f1(ty, (xs > 0.5).astype(int), T["test"].n_files.values), "macro_f1_own_test_each_image_once": macro_f1(ty, (xs > 0.5).astype(int))}
    write_json(d / "metrics.json", {"config": ch, "val_macro_f1_best": good, "chosen_epoch": max(ls, key=lambda e: e["val_macro_f1"])["epoch"], "results": results_dir, "n_train_files": len(y),
                                  "history": ls, "torch": str(torch.__version__), "device_name": torch.cuda.get_device_name() if amp else "CPU"})
    score.unlink(missing_ok=True)
    print(f"DONE {d.name} | {sum(e['secs'] for e in ls)/60:.1f} min | val {good:.4f} | separate test (by file) {results_dir['macro_f1_own_test_by_file']:.4f}", flush=True)


def step_run(c, gpu):
    import torch
    dev = device_name()
    index_table = pd.read_csv(c["TMP"] / "index_table.csv", dtype=str)
    subset = pd.read_csv(c["TMP"] / "subset.csv", dtype={"sha256": str})
    net = NET if gpu % 2 == 0 else NET[::-1]   # the two GPUs start from different networks; the one that finishes first helps the other
    key_name = c["TMP"] / "key_name"; key_name.mkdir(exist_ok=True)
    store = net_root = None
    for name, variant, seed_id, way in product(net, VARIANT[::-1], c["seeds"], WAY):
        if time.time() > c["deadline"]:
            print("The session is about to end: no new runs are started.", flush=True); return
        try:
            os.close(os.open(key_name / run_name(way, name, variant, seed_id), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        if store is None or store.name != name:
            store = net_root = None
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            net_root, store = make_net(name), ImageStore(c, name, dev)
        one_run(c, store, net_root, way, variant, seed_id, subset, index_table)


# ---------- Step 4: summary ----------
def mcnemar(b, k):
    n = b + k
    if n == 0:
        return 1.0
    g = math.lgamma(n + 1) - n * math.log(2)
    return min(1.0, 2 * math.fsum(math.exp(g - math.lgamma(i + 1) - math.lgamma(n - i + 1)) for i in range(min(b, k) + 1)))


def f1_noise(true, predicted, W):
    """Macro-F1 for many weight vectors at once. truth (n,), predicted (n,), W (B, n)."""
    cell = []
    for k in (0, 1):
        right = W @ ((true == k) & (predicted == k)).astype(float); sample = W @ (true == k).astype(float) + W @ (predicted == k).astype(float)
        cell.append(2 * right / np.maximum(sample, 1e-12))
    return (cell[0] + cell[1]) / 2


def compare_two_ways(true, P, cluster, w, repeat=2000):
    """P[split]: (number of seeds, n). Difference in Macro-F1, mean of three seeds (supplied - clean), 95% cluster bootstrap interval."""
    rng = np.random.default_rng(37)
    _, code = np.unique(cluster, return_inverse=True)
    k = code.max() + 1
    W = rng.multinomial(k, np.full(k, 1 / k), size=repeat).astype(float)[:, code] * w
    W = np.vstack([w, W])
    f = {c: np.stack([f1_noise(true, p, W) for p in P[c]]) for c in WAY}
    h = 100 * (f["orig"].mean(0) - f["clean"].mean(0))
    return {"f1_orig": 100 * f["orig"][:, 0].mean(), "sd_orig": 100 * f["orig"][:, 0].std(ddof=1) if len(P["orig"]) > 1 else np.nan,
            "f1_clean": 100 * f["clean"][:, 0].mean(), "sd_clean": 100 * f["clean"][:, 0].std(ddof=1) if len(P["clean"]) > 1 else np.nan,
            "gain": h[0], "ci_low": np.percentile(h[1:], 2.5), "ci_high": np.percentile(h[1:], 97.5)}, h


def step_summary(c):
    read = lambda p: pd.read_csv(p, dtype={"sha256": str}).set_index("sha256")
    common = pd.read_csv(c["DL"] / "common_test.csv", dtype={"sha256": str})
    run = {}
    for f in sorted(c["OUT"].glob("*/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8")); h = m["config"]
        if h["data_hash"] != c["data_hash"]:
            raise ValueError(f"Run {f.parent.name} belongs to another dataset.")
        run[h["split_way"], h["net"], h["variant"], h["seed"]] = (m, f.parent)
    print(f"Present: {len(run)}/{4*2*len(c['seeds'])} runs")
    if not run:
        return
    r1 = next(iter(run.values()))[1]
    common = common[common.sha256.isin(set(read(r1 / "predictions_test.csv").index))].reset_index(drop=True)  # a trial has only a part
    dd = common[common.representative.astype(str) == "True"].reset_index(drop=True)
    MD = None
    if (c["DL"] / "mendeley.csv").is_file():
        MD = pd.read_csv(c["DL"] / "mendeley.csv", dtype=str).drop_duplicates("sha256").set_index("sha256")

    # (a) table of all runs
    line = []
    for (way, net, variant, seed_id), (m, d) in sorted(run.items()):
        t = read(d / "predictions_test.csv"); x = t.loc[common.sha256]; y = t.loc[dd.sha256]
        r = {"split_way": way, "net": net, "variant": variant, "seed": seed_id, "chosen_epoch": m["chosen_epoch"], "minute": sum(e["secs"] for e in m["history"]) / 60,
             "own_test_by_file": m["results"]["macro_f1_own_test_by_file"], "common_test_one_image_per_cluster": macro_f1(y.true_label.values, y.predictions.values),
             "common_test_per_image": macro_f1(x.true_label.values, x.predictions.values), "common_test_by_file": macro_f1(x.true_label.values, x.predictions.values, common.n_original_test_files.values)}
        if MD is not None and (d / "predictions_mendeley.csv").is_file():
            e = read(d / "predictions_mendeley.csv"); having = MD.loc[e.index].produce_in_train.values == "True"
            r["mendeley_learned_produce"] = macro_f1(e.true_label.values[having], e.predictions.values[having]); r["mendeley_all_items"] = macro_f1(e.true_label.values, e.predictions.values)
        line.append(r)
    bl = pd.DataFrame(line); write_csv(c["OUT"] / "run_table.csv", bl)

    # (b) remaining leakage: similarity to the nearest training image by frozen DINOv2 features
    cos = None
    if (c["TMP"] / "DINOv2_f.npy").is_file():
        ml = pd.read_csv(c["TMP"] / "index_table.csv", dtype=str); subset = pd.read_csv(c["TMP"] / "subset.csv", dtype={"sha256": str})
        F = np.load(c["TMP"] / "DINOv2_f.npy"); F = F / np.linalg.norm(F, axis=1, keepdims=True)
        asked = ml.index[ml.sha256.isin(set(common.sha256)) | (ml.dataset == "mendeley")].values
        cos = pd.DataFrame({"sha256": ml.sha256.values[asked], "start": np.where(ml.dataset.values[asked] == "mendeley", "mendeley", "common_test")})
        for k in WAY:
            v = subset.pos[(subset.way == k) & (subset.subset == "train")].values
            S = F[asked] @ F[v].T
            cos[f"cos_train_{k}"], cos[f"nearest_image_{k}"] = S.max(1), ml.sha256.values[v[S.argmax(1)]]
        write_csv(c["OUT"] / "leakage_left_dinov2.csv", cos)
        cos = cos.set_index("sha256").cos_clean_train

    # (c) gain from duplicate images, paired on the same test images
    line = []
    for net, variant in product(NET, VARIANT):
        seed_id = [s for s in c["seeds"] if all((k, net, variant, s) in run for k in WAY)]
        if not seed_id:
            continue
        T = {k: [read(run[k, net, variant, s][1] / "predictions_test.csv") for s in seed_id] for k in WAY}

        def added(name, b, w, source=None):
            true = (source or T)["orig"][0].loc[b.sha256].true_label.values
            if len(b) < 10 or len(set(true)) < 2:
                return None
            P = {k: np.stack([t.loc[b.sha256].predictions.values for t in (source or T)[k]]) for k in WAY}
            r, h = compare_two_ways(true, P, b.cluster.values, np.asarray(w, float))
            g, s = P["orig"] == true, P["clean"] == true
            line.append({"net": net, "variant": variant, "comparison": name, "n_seeds": len(seed_id), "n_images": len(b), "n_clusters": b.cluster.nunique(), **r,
                         "mcnemar_p_each_seed": " ".join(f"{mcnemar(int((a & ~e).sum()), int((~a & e).sum())):.3g}" for a, e in zip(g, s)) if name.startswith("CHÍNH") else ""})
            return h

        added("MAIN: common test, one image per cluster", dd, np.ones(len(dd)))
        added("common test, by file as scored in the earlier project", common, common.n_original_test_files)
        leaky = dd[dd.leakage_original_train != "without"]; ko = dd[dd.leakage_original_train == "without"]
        a = added("  only images with a related version in the original training set", leaky, np.ones(len(leaky)))
        b = added("  only images without a related version (control)", ko, np.ones(len(ko)))
        if a is not None and b is not None:  # the two groups of clusters are disjoint, so the two bootstrap series are independent
            h = a - np.r_[b[0], np.random.default_rng(38).permutation(b[1:])]
            line.append({"net": net, "variant": variant, "comparison": "  difference of the two lines above", "n_seeds": len(seed_id), "n_images": len(dd), "n_clusters": dd.cluster.nunique(),
                         "gain": h[0], "ci_low": np.percentile(h[1:], 2.5), "ci_high": np.percentile(h[1:], 97.5)})
        for level in LEAK_LEVEL[:3]:
            e = dd[dd.leakage_original_train == level]; added(f"    level {level}", e, np.ones(len(e)))
        if cos is not None:
            for ng in (0.98, 0.95, 0.90):
                e = dd[cos.reindex(dd.sha256).values < ng]; added(f"  without images whose DINOv2 cos to the clean training set is ≥ {ng}", e, np.ones(len(e)))
        if MD is not None and all((run[k, net, variant, s][1] / "predictions_mendeley.csv").is_file() for k in WAY for s in seed_id):
            G = {k: [read(run[k, net, variant, s][1] / "predictions_mendeley.csv") for s in seed_id] for k in WAY}
            e = MD.loc[G["orig"][0].index].reset_index()
            e = e[e.produce_in_train == "True"]; added("independent Mendeley dataset, kinds of produce seen in training", e, np.ones(len(e)), G)
    if line:
        b = pd.DataFrame(line); write_csv(c["OUT"] / "gain_table_points.csv", b)
        pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60); pd.set_option("display.max_columns", 30)
        print("\nGain = Macro-F1 after training on the original split minus Macro-F1 after training on the clean split, same test images (points):")
        print(b[["net", "variant", "comparison", "n_images", "f1_orig", "f1_clean", "gain", "ci_low", "ci_high"]].round(2).to_string(index=False))
    print("\nRun by run:"); print(bl.round(4).to_string(index=False))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(); a.add_argument("step", choices=["image", "net", "execute", "summary"]); a.add_argument("--config", required=True)
    a.add_argument("--net", choices=NET); a.add_argument("--gpu", type=int, default=0); a = a.parse_args()
    c = read_config(a.config)
    {"image": lambda: step_images(c), "net": lambda: step_net(c, a.net), "execute": lambda: step_run(c, a.gpu), "summary": lambda: step_summary(c)}[a.step]()
