# DG37, stage W, data step: two datasets that share no source with datasets A, B and C. Finds related images with the detector of stage E, unchanged. No training, no GPU.
#   F  FruitNet (Meshram, Patil; Mendeley b6fftwbr2v, CC BY 4.0), folders "Good Quality" and "Bad Quality", six kinds of fruit; file names give the capture time
#   S  Fresh and Rotten Fruits Dataset (Sultana, Jahan, Uddin; Mendeley bdd69gyhv8, CC BY 4.0), the released "Augmented Image" folder, eight kinds; file names do not tell which original a version comes from
# Differences from stage E: no name groups exist, so every image is its own group and the 20 (not 10) nearest images are compared; the search runs on processor cores instead of a GPU.
import hashlib, io, json, math, os, re, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

import dg37_detector as dt

INP, OUT, TMP = Path(os.environ.get("DG37_INP", "/kaggle/input")), Path(os.environ.get("DG37_OUT", "/kaggle/working")) / "stage_W", Path(os.environ.get("DG37_TMP", "/tmp")) / "stage_W"
SEED, K_NEAR, N_SELF, N_NEG, LIMIT = 20270101, int(os.environ.get("DG37_K", 20)), int(os.environ.get("DG37_N_SELF_MADE", 1500)), int(os.environ.get("DG37_N_NEG", 5000)), int(os.environ.get("DG37_LIMIT", 0))
OLD = {"A": "fruits-fresh-and-rotten-for-classification", "B": "fresh-and-stale-classification", "C": "fruits-and-vegetables-dataset"}
PART = os.environ.get("DG37_PART", "all")          # all; or F, S (pairs within that dataset) or X (nearest image in A, B, C; also saves the decoded images) to divide the work over several sessions
CORES = int(os.environ.get("DG37_CORES", 0)) or os.cpu_count() or 2
T0 = time.time(); say = lambda *a: print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def folder(name):
    for d, ds, _ in os.walk(INP):
        if name in ds:
            return Path(d) / name
        if len(Path(d).relative_to(INP).parts) > 6:
            ds[:] = []
    raise FileNotFoundError(name)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def inventory(ex):
    L = []
    f = folder("Processed Images_Fruits")
    for q, label in (("Good Quality_Fruits", "Fresh"), ("Bad Quality_Fruits", "Rotten")):
        for d in sorted((f / q).iterdir()):
            L += [("F", str(p), d.name.split("_")[0].capitalize(), label) for p in sorted(d.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    s = folder("Augmented Image")
    for d in sorted(s.iterdir()):
        label = "Fresh" if d.name.startswith("Fresh") else "Rotten"; L += [("S", str(p), d.name.replace(label, ""), label) for p in sorted(d.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    nd = pd.DataFrame(L, columns=["dataset", "path", "category", "label"]); old = pd.DataFrame([(b, os.path.join(d, x)) for b, slug in OLD.items() for d, _, fs in os.walk(folder(slug)) for x in fs if x.lower().endswith((".jpg", ".jpeg", ".png"))], columns=["dataset", "path"])
    if LIMIT:
        nd = nd.groupby(["dataset", "category", "label"]).head(LIMIT).reset_index(drop=True); old = old.groupby("dataset").head(LIMIT).reset_index(drop=True)
    for t in (nd, old):
        t["sha256"] = list(ex.map(sha, t.path, chunksize=200))
    say("files:", nd.dataset.value_counts().to_dict(), "| earlier datasets:", old.dataset.value_counts().to_dict())
    s = {"files": nd.dataset.value_counts().to_dict(), "files_old": old.dataset.value_counts().to_dict(), "distinct_old": int(old.sha256.nunique()), "identical_to_A_B_C": {b: int(nd[nd.dataset == b].sha256.isin(set(old.sha256)).sum()) for b in "FS"}, "shared_by_F_and_S": len(set(nd[nd.dataset == "F"].sha256) & set(nd[nd.dataset == "S"].sha256))}
    nd["cell"] = nd.category + "/" + nd.label; k = nd.groupby(["dataset", "sha256"]).cell.transform("nunique"); s["files_with_two_labels"] = nd[k > 1].dataset.value_counts().to_dict(); nd.assign(two_labels=k > 1).drop(columns="cell").to_csv(OUT / "all_files_W.csv", index=False)
    nd = nd[k == 1].drop_duplicates(["dataset", "sha256"]).drop(columns="cell").reset_index(drop=True); s["distinct_images"] = nd.dataset.value_counts().to_dict(); return nd, old.drop_duplicates("sha256").reset_index(drop=True), s


def read_images(ex, paths, hashes, made_from, keep):
    """keep: positions that this session needs; the others stay empty."""
    n, m = len(paths), len(made_from); N = n + m
    for name, kt, shape in (("rgb224", np.uint8, (N, 224, 224, 3)), ("ct_big", np.int8, (N, dt.SHEET, dt.SHEET)), ("ct_small", np.int8, (N, dt.SMALL, dt.SMALL)), ("ct_min", np.int8, (N, dt.SHEET, dt.SHEET))):
        np.lib.format.open_memmap(TMP / f"{name}.npy", mode="w+", dtype=kt, shape=shape).flush()
    jobs = [(i, paths[i], hashes[i], False) for i in range(n)] + [(n + j, paths[g], hashes[g], True) for j, g in enumerate(made_from)]; jobs = [j for j in jobs if keep[j[0]]]; v = {}
    for k in ex.map(dt._read, [(str(TMP), jobs[a:a + 100]) for a in range(0, len(jobs), 100)]):
        v.update(k)
    return v


def dino(keep):
    """Features of DINOv2 ViT-S/14, same weights and preprocessing as in stage E, on the processor."""
    import torch
    torch.set_num_threads(max(1, CORES // 2)); X = np.load(TMP / "rgb224.npy", mmap_mode="r"); m = torch.hub.load(f"facebookresearch/dinov2:{dt.DINO_REF}", "dinov2_vits14", pretrained=True, trust_repo=True, skip_validation=True).eval(); mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))); F = []; P = np.flatnonzero(keep); G = np.zeros((len(X), 384), np.float32)
    with torch.inference_mode():
        for a in range(0, len(P), 256):
            F.append(m((torch.from_numpy(np.array(X[P[a:a + 256]])).permute(0, 3, 1, 2).float().div(255) - mean) / std).float().numpy())
            if a % 12800 == 0:
                say(f"  DINOv2 {a + len(F[-1]):,}/{len(P):,}")
    F = np.concatenate(F); F /= np.linalg.norm(F, axis=1, keepdims=True); assert np.isfinite(F).all(); G[P] = F; return G


def nearest(F, asked, store, k):
    """Row and position of the k most similar images in `store`, without the image itself."""
    import torch
    K = torch.from_numpy(F[store]); a_, b_ = [], []
    for a in range(0, len(asked), 2048):
        q = asked[a:a + 2048]; j = (torch.from_numpy(F[q]) @ K.T).topk(min(k + 1, len(store)), 1).indices.numpy(); j = store[j]
        for x, r in zip(q, j):
            r = r[r != x][:k]; a_.append(np.full(len(r), x)); b_.append(r)
    return np.concatenate(a_), np.concatenate(b_)


def coarse(job):
    """Coarse search of stage E for one block of pairs, on one core."""
    import torch
    torch.set_num_threads(1); a, b = job; u, z = np.unique(np.r_[a, b], return_inverse=True); D = np.load(TMP / "ct_small.npy", mmap_mode="r")[u]; n = len(a); return dt.CoarseSearch(D, torch.device("cpu"))(z[:n], z[n:], 8)


def fine(job):
    a, b, k = job; return dt._n_blocks((str(TMP), a, b, k))


def sheet(x, P, name):
    from PIL import Image
    s = 130; W = Image.new("RGB", (12 * s, max(1, math.ceil(len(x) / 6)) * s), "white")
    for i, (a, b) in enumerate(zip(x.a, x.b)):
        for j, p in enumerate((a, b)):
            im = Image.open(P[p]).convert("RGB"); im.thumbnail((s - 8, s - 8)); W.paste(im, ((i % 6) * 2 * s + j * (s - 6), (i // 6) * s))
    W.save(OUT / name)


def speed():
    """How fast does a network train on this processor? Only to plan the runs."""
    import torch, torchvision.models as tv
    torch.set_num_threads(CORES // 2 or 1); o = {}
    for name, net in (("ResNet18", tv.resnet18), ("ConvNeXt-Tiny", tv.convnext_tiny)):
        m = net(weights=None).to(memory_format=torch.channels_last).train(); z = torch.optim.AdamW(m.parameters()); x = torch.rand(32, 3, 224, 224).contiguous(memory_format=torch.channels_last); y = torch.zeros(32, dtype=torch.long)
        for i in range(8):
            if i == 3:
                t = time.time()
            z.zero_grad()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                l = torch.nn.functional.cross_entropy(m(x), y)
            l.backward(); z.step()
        o[name] = round(5 * 32 / (time.time() - t), 1)
    return o


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True); say("cores", CORES); os.system("free -g | head -2; lscpu | grep -i 'model name'")
    with ProcessPoolExecutor(CORES) as ex:
        nd, old, s = inventory(ex); say(json.dumps(s)); n, no = len(nd), len(old); r = np.random.default_rng([SEED, 1]); ds = nd.dataset.values
        made = np.sort(np.concatenate([r.choice(np.flatnonzero(ds == b), min(N_SELF, (ds == b).sum()), replace=False) for b in "FS"])); N = n + no; where = np.r_[ds, ["old"] * no, ds[made]]; keep = np.ones(len(where), bool) if PART == "all" else where == PART if PART in "FS" else np.arange(len(where)) < N; v = read_images(ex, list(nd.path) + list(old.path), list(nd.sha256) + list(old.sha256), made, keep); say("images read:", int(keep.sum()))
        tt = pd.DataFrame([{"pos": N + j, "orig_pos": int(g), "dataset": ds[g], **v.get(N + j, {})} for j, g in enumerate(made)])
    F = dino(keep); np.save(OUT / "dino_W.npy", F[:n].astype(np.float16)); say("DINOv2 done"); P = []; added = lambda a, b, h: P.append(pd.DataFrame({"a": np.minimum(a, b), "b": np.maximum(a, b), "having": h})); import torch; torch.set_num_threads(CORES // 2 or 1)
    for b in "FS":
        i = np.flatnonzero(ds == b); cat = nd.category.values; h = np.sort(r.choice(i, min(N_NEG, len(i)), replace=False))
        if PART in ("all", "X"):
            added(*nearest(F, i, np.arange(n, N), 1), 2)
        if PART not in ("all", b):
            continue
        added(*nearest(F, i, i, K_NEAR), 1); neg = [nearest(F, h[cat[h] == l], i[cat[i] != l], 1) for l in sorted(set(cat[h]))]; added(np.concatenate([x for x, _ in neg]), np.concatenate([y for _, y in neg]), 16)
        q = tt[tt.dataset == b]; a_, b_ = nearest(F, q.pos.values, i, K_NEAR); got = set(zip(a_, b_)); tt.loc[q.index, "found_original"] = [int((x, y) in got) for x, y in zip(q.pos, q.orig_pos)]
    q = tt[keep[tt.pos.values]] if PART != "X" else tt.head(0)
    if len(q):
        added(q.orig_pos.values, q.pos.values, 64)
    x = dt.pooled_having(pd.concat(P, ignore_index=True)); x["cos"] = np.concatenate([(F[x.a.values[i:i + 100000]] * F[x.b.values[i:i + 100000]]).sum(1) for i in range(0, len(x), 100000)]).round(5); say(f"{len(x):,} pairs to compare"); i_, n_ = map(int, os.environ.get("DG37_SHARD", "0/1").split("/")); x = x[np.arange(len(x)) // 64 % n_ == i_].reset_index(drop=True); say(f"{len(x):,} of them in this session")
    K = int(os.environ.get("DG37_BLOCK", 64)); block = [(x.a.values[i:i + K], x.b.values[i:i + K]) for i in range(0, len(x), K)]; T = []
    with ProcessPoolExecutor(CORES) as ex:
        for j, t in enumerate(ex.map(coarse, block)):
            T.append(t)
            if j % 300 == 0:
                say(f"  aligned {min((j + 1) * K, len(x)):,}/{len(x):,}")
        T = np.concatenate(T); T[:, 1] = np.round(T[:, 1]); o = np.array([z for t in ex.map(fine, [(x.a.values[i:i + K], x.b.values[i:i + K], T[i:i + K, 1:]) for i in range(0, len(x), K)]) for z in t])
    x["score"], x["common_part"], x["n_pixels"], x["coarse_search"], x["flip"], x["orig"], x["ratio"] = o[:, 0].round(4), o[:, 1].round(3), o[:, 3].astype(int), T[:, 0].round(4), T[:, 1].astype(int), T[:, 2].round(1), T[:, 3].round(3); assert np.isfinite(x.score).all(); say("pairs compared")
    x.to_csv(OUT / "compared_pairs_W.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}); tt.to_csv(OUT / "self_made_W.csv", index=False); nd.assign(file=[p.split("/input/")[-1] for p in nd.path]).drop(columns="path").to_csv(OUT / "images_W.csv", index=False); old.drop(columns="path").to_csv(OUT / "images_old.csv", index=False)
    d = np.where(x.common_part >= dt.EXTRA, x.score, 0); A = list(nd.path) + list(old.path); da = np.r_[ds, ["old"] * no, tt.dataset.values]
    for b in "FS":
        m = da[x.a.values] == b
        if PART not in ("all", "X", b):
            continue
        for h, t in ((16, "other_kind"), (64, "self_made"), (2, "nearest_in_A_B_C")):
            g = d[m & ((x.having.values & h) > 0)]
            if len(g):
                s[f"{b}_{t}"] = {"pairs": len(g), **{f"share_from_{c}": round(float((g >= c).mean()), 5) for c in (.5, .8, .92)}}
        for lo, hi in ((.8, 1.1), (.65, .8), (.5, .65), (.35, .5)):
            g = x[m & ((x.having.values & 1) > 0) & (d >= lo) & (d < hi)]; s[f"{b}_pairs_{lo}"] = len(g); sheet(g.sample(min(48, len(g)), random_state=1), A, f"pairs_{b}_{lo}.png")
        g = x[m & ((x.having.values & 2) > 0)]; sheet(g.assign(d=d[g.index]).nlargest(24, "d"), A, f"nearest_old_{b}.png")
    if PART in ("all", "X"):
        np.save(OUT / "image_W.npy", np.load(TMP / "rgb224.npy", mmap_mode="r")[:n])
    s["part"] = PART; s["image_list_hash"] = hashlib.sha256("".join(nd.sha256).encode()).hexdigest()[:16]; s["detector_hash"] = dt.file_hash("dg37_detector.py"); s["cores"] = CORES; s["minutes"] = round((time.time() - T0) / 60, 1)
    (OUT / "summary_W_data.json").write_text(json.dumps(s, indent=1)); print(json.dumps(s, indent=1)); say("STAGE W DATA DONE")
    import subprocess
    try:
        print(subprocess.run([sys.executable, "-c", "import dg37_stage_W_data as w; print('images per second', w.speed())"], capture_output=True, text=True, timeout=300, env=dict(os.environ, OMP_NUM_THREADS=str(CORES // 2 or 1))).stdout)
    except subprocess.TimeoutExpired:
        print("speed test stopped after 5 minutes")
