# DG37, stage E - second search for duplicate images: DINOv2 finds candidates; for every pair all rotations, flips, scales and shifts are tried to align the images, then the image detail is compared. No training.
# SIFT/ORB are not used: on smooth produce they found too few keypoints in our tests.
# The notebook dg37-6-duplicate-detector calls this file step by step: images -> dino -> search -> pairs. Every step is a separate process.
# Every threshold is computed AUTOMATICALLY by the rule locked in 1_data/PLAN_STAGE_E.md (function "threshold"), not chosen by eye.
import argparse, hashlib, io, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SEED_ID = 20261226
SHEET, SMALL, BOX = 160, 64, 96             # long side of the detail image: final comparison, coarse search; square frame of the coarse search
ORIG, TILE = [i * 7.5 for i in range(48)], [round(.68 * 1.137 ** i, 4) for i in range(7)]     # coarse search: 48 angles x 7 scales (0.68 to 1.47) x with/without flip
K_COMMON, K_TRAIN = 10, 3                 # number of nearest name groups: in the whole image store; in every training set of every split
N_SELF_MADE = int(os.environ.get("DG37_N_SELF_MADE", 3000)); N_NEG = int(os.environ.get("DG37_N_NEG", 10000))
DINO_REF = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
THREAD = int(os.environ.get("DG37_THREAD", os.cpu_count() or 2))


# ============================ image reading ============================
def detail(rgb, edge, s1, s2):
    """Detail image: gray image minus a blurred background, divided by the local contrast (so that outlines do not drown the spots). Areas that are fully black or white (background, corners left by rotation) are excluded.
    Returns int8, 0 = not used. A median filter first removes noise dots."""
    import cv2
    g = cv2.medianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 3); h, w = g.shape; t = edge / max(h, w); g = cv2.resize(g, (max(8, round(w * t)), max(8, round(h * t))), interpolation=cv2.INTER_AREA if t < 1 else cv2.INTER_CUBIC)
    m = cv2.erode(((g > 6) & (g < 250)).astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=1).astype(np.float32); g = g.astype(np.float32); blur = lambda z, s: cv2.GaussianBlur(z * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)
    d = blur(g, s1) - blur(g, s2); d = d / (np.sqrt(np.maximum(blur(d * d, s2), 0)) + 4); q = np.clip(np.rint(d * 40), -127, 127); q[(q == 0)] = 1; q[m == 0] = 0; output = np.zeros((edge, edge), np.int8); a, b = (edge - q.shape[0]) // 2, (edge - q.shape[1]) // 2; output[a:a + q.shape[0], b:b + q.shape[1]] = q; return output


def distorted(rgb, r):
    """Makes a random distorted version of the image with the usual operations: rotation by any angle, flip, shift, crop, rescaling, brightness, JPEG compression."""
    import cv2
    from PIL import Image
    h, w = rgb.shape[:2]; variant = {"orig": float(r.uniform(-180, 180)) if r.random() < .8 else 0.0, "flip": bool(r.random() < .5), "target": float(r.uniform(0, .15)), "cat": float(r.uniform(.7, 1)), "having": float(r.uniform(.6, 1.5)), "bright": float(r.uniform(-30, 30)), "contrast": float(r.uniform(.8, 1.2)), "jpeg": int(r.integers(50, 95))}
    x = rgb[:, ::-1] if variant["flip"] else rgb; direction = r.uniform(0, 2 * math.pi); M = cv2.getRotationMatrix2D((w / 2, h / 2), variant["orig"], 1.0); M[:, 2] += (variant["target"] * w * math.cos(direction), variant["target"] * h * math.sin(direction))
    background = (0, 0, 0) if r.random() < .5 else (255, 255, 255); x = cv2.warpAffine(np.ascontiguousarray(x), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=background)
    ch, cw = max(16, int(h * variant["cat"])), max(16, int(w * variant["cat"])); a, b = int(r.integers(0, h - ch + 1)), int(r.integers(0, w - cw + 1)); x = x[a:a + ch, b:b + cw]
    x = cv2.resize(x, (max(24, int(cw * variant["having"])), max(24, int(ch * variant["having"]))), interpolation=cv2.INTER_AREA if variant["having"] < 1 else cv2.INTER_LINEAR); x = np.clip((x.astype(np.float32) - 128) * variant["contrast"] + 128 + variant["bright"], 0, 255).astype(np.uint8)
    cell = io.BytesIO(); Image.fromarray(x).save(cell, "JPEG", quality=variant["jpeg"]); return np.asarray(Image.open(cell).convert("RGB")), variant


def _read(jobs):
    """Every process handles one block of images and writes directly to a shared file."""
    import cv2
    from PIL import Image
    cv2.setNumThreads(1); tmp, block = jobs; blur = lambda t: np.lib.format.open_memmap(f"{tmp}/{t}.npy", mode="r+"); X, G, C, V = blur("rgb224"), blur("ct_big"), blur("ct_small"), blur("ct_min"); variant = {}
    for i, p, sha, make in block:
        b = Path(p).read_bytes()
        if hashlib.sha256(b).hexdigest() != sha:
            raise ValueError(f"The image on disk differs from the recorded hash: {p}")
        with Image.open(io.BytesIO(b)) as im:
            rgb = np.asarray(im.convert("RGB"))
        if make:
            rgb, variant[i] = distorted(rgb, np.random.default_rng([SEED_ID, 7, i]))
        im = Image.fromarray(rgb); w, h = im.size; t = 256 / min(w, h); im = im.resize((max(256, round(w * t)), max(256, round(h * t))), Image.BICUBIC); a, c = (im.size[0] - 224) // 2, (im.size[1] - 224) // 2
        X[i] = np.asarray(im.crop((a, c, a + 224, c + 224))); G[i] = detail(rgb, SHEET, 1.0, 6.0); C[i] = detail(rgb, SMALL, .8, 4.0); V[i] = detail(rgb, SHEET, .8, 3.0)
    return variant


def step_images(c):
    nd = pd.read_csv(c["DL"] / "images.csv", dtype=str); n = len(nd); r = np.random.default_rng([SEED_ID, 1]); dataset = np.where(nd.datasets.str.contains("sriramr"), "A", np.where(nd.datasets.str.contains("swoyam"), "B", "C"))
    m = min(N_SELF_MADE // 2, (dataset == "B").sum(), (dataset == "C").sum()); orig = np.sort(np.concatenate([r.choice(np.flatnonzero(dataset == b), m, replace=False) for b in "BC"])); N = n + len(orig); t = c["TMP"]
    print(f"{n:,} real images and {len(orig):,} distorted images made to measure the detection rate", flush=True)
    for name, kt, having in (("rgb224", np.uint8, (N, 224, 224, 3)), ("ct_big", np.int8, (N, SHEET, SHEET)), ("ct_small", np.int8, (N, SMALL, SMALL)), ("ct_min", np.int8, (N, SHEET, SHEET))):
        np.lib.format.open_memmap(t / f"{name}.npy", mode="w+", dtype=kt, shape=having).flush()
    P = [str(Path(c["orig_dataset"][b]) / x) for b, x in zip(nd.dataset, nd.file)]; jobs = [(i, P[i], nd.sha256[i], False) for i in range(n)] + [(n + j, P[g], nd.sha256[g], True) for j, g in enumerate(orig)]
    block = [(str(t), jobs[a:a + 200]) for a in range(0, N, 200)]; t0, variant = time.time(), {}
    with ProcessPoolExecutor(THREAD) as ex:
        for j, k in enumerate(ex.map(_read, block), 1):
            variant.update(k)
            if j % 25 == 0 or j == len(block):
                print(f"  {min(j * 200, N):,}/{N:,} images, {min(j * 200, N) / (time.time() - t0):.0f} images/s", flush=True)
    pd.DataFrame([{"pos": n + j, "orig_pos": int(g), "dataset": dataset[g], **variant[n + j]} for j, g in enumerate(orig)]).to_csv(c["OUT"] / "self_made_images.csv", index=False)


# ============================ DINOv2 and the list of pairs ============================
def features(c):
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); X = np.load(c["TMP"] / "rgb224.npy", mmap_mode="r")
    if os.environ.get("DG37_DINO_FAKE"):                                   # only for tests on a machine without internet: the shrunken image serves as feature
        F = np.asarray(X[:, ::14, ::14].reshape(len(X), -1), np.float32); F -= F.mean(1, keepdims=True)
    else:
        m = torch.hub.load(f"facebookresearch/dinov2:{DINO_REF}", "dinov2_vits14", pretrained=True, trust_repo=True, skip_validation=True).eval().to(dev); F = []; mean_rgb, std_rgb = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        with torch.inference_mode():
            for a in range(0, len(X), 256):
                F.append(m((torch.from_numpy(np.array(X[a:a + 256])).to(dev).permute(0, 3, 1, 2).float().div(255) - mean_rgb) / std_rgb).float().cpu().numpy())
        F = np.concatenate(F)
    F /= np.linalg.norm(F, axis=1, keepdims=True); assert np.isfinite(F).all(); np.save(c["TMP"] / "dino.npy", F); return F, dev


def nearest_by_group(F, asked, store, group, k, dev, drop_self=True, get=400):
    """For every image in `query`: the k nearest different name groups in `store`, the most similar image of each group. Returns (row, image position, cos)."""
    import torch
    K = torch.from_numpy(F[store]).to(dev); nk = group[store]; output = [[], [], []]; get = min(get, len(store))
    for a in range(0, len(asked), 1024):
        s, j = (torch.from_numpy(F[asked[a:a + 1024]]).to(dev) @ K.T).topk(get, 1); s, j = s.cpu().numpy(), j.cpu().numpy(); g = nk[j]
        for d in range(len(s)):
            _, head = np.unique(g[d], return_index=True); head.sort(); head = head[g[d][head] != group[asked[a + d]]] if drop_self else head; head = head[:k]
            output[0].append(np.full(len(head), asked[a + d])); output[1].append(store[j[d][head]]); output[2].append(s[d][head])
    return tuple(np.concatenate(v) for v in output)


def mirrored(nd, Z, k):
    """Scored images that allow the reverse measurement: clusters of the pair (only in the clean training set) that have an image in the test part; one image per cluster, picked by hash. Same as further_checks_v4.py."""
    cluster = nd.cluster.values; te = Z[f"test__{k:02d}"].astype(int); leaky, sa = set(cluster[Z[f"abc__{k:02d}__leaky"]]), set(cluster[Z[f"abc__{k:02d}__clean"]]); v = te[[x in sa and x not in leaky for x in cluster[te]]]
    return pd.DataFrame({"pos": v, "c": cluster[v], "s": nd.sha256.values[v]}).sort_values("s").drop_duplicates("c").pos.values.astype(int)


def step_dino(c):
    """Builds the list of pairs to compare. One row per pair (a < b), with flags that tell where the pair comes from."""
    nd = pd.read_csv(c["DL"] / "images.csv", dtype=str); n = len(nd); F, dev = features(c); print("DINOv2 features done on", dev, flush=True); _, group = np.unique(nd.cluster_name.values, return_inverse=True); category = nd.category.values
    all_done = np.arange(n); tt = pd.read_csv(c["OUT"] / "self_made_images.csv"); group_ = np.r_[group, np.arange(group.max() + 1, group.max() + 1 + len(tt))]; P = []
    added = lambda a, b, having: P.append(pd.DataFrame({"a": np.minimum(a, b), "b": np.maximum(a, b), "having": having}))
    a, b, _ = nearest_by_group(F, all_done, all_done, group, K_COMMON, dev); added(a, b, 1); print(f"  common candidates: {len(a):,}", flush=True)
    Z = np.load(c["DL"] / "split.npz"); scored = pd.read_csv(c["DL"] / "scored.csv", keep_default_na=False); scored = scored[scored.group == "abc"]
    for k in sorted(set(scored.pair)):
        for side in ("leaky", "clean"):
            a, b, _ = nearest_by_group(F, np.r_[scored.pos.values[scored.pair.values == k].astype(int), mirrored(nd, Z, k)], Z[f"abc__{k:02d}__{side}"].astype(int), group, K_TRAIN, dev); added(a, b, 2)
    print("  candidates within every training set done", flush=True)
    g = pd.read_csv(c["DL"] / "pair_near_duplicate.csv", dtype=str); pos = pd.Series(all_done, index=nd.sha256); g = g[g.sha_a.isin(pos.index) & g.sha_b.isin(pos.index)]; a, b = pos[g.sha_a].values, pos[g.sha_b].values; m = group[a] != group[b]; added(a[m], b[m], 4)
    r = np.random.default_rng([SEED_ID, 2]); A = nd[nd.datasets.str.contains("sriramr")]; orig_ = {x: i for i, x in zip(A.index, A.cluster_name) if nd.file[i].split("/")[-1].startswith("Screen Shot")}
    v = np.array([(orig_[x], i) for i, x in zip(A.index, A.cluster_name) if x in orig_ and orig_[x] != i]).reshape(-1, 2); added(v[:, 0], v[:, 1], 8)          # original and every distorted version of dataset A: certainly the same image
    h = np.sort(r.choice(n, min(N_NEG, n), replace=False)); neg = []
    for l in sorted(set(category)):                                                                                                                    # most similar images of a DIFFERENT KIND OF PRODUCE: certainly different images
        i = h[category[h] == l]; k_ = all_done[category != l]
        if len(i) and len(k_):
            x, y, _ = nearest_by_group(F, i, k_, group, 1, dev); neg.append((x, y))
    added(np.concatenate([x for x, _ in neg]), np.concatenate([y for _, y in neg]), 16)
    if (c["DL"] / "pair_review_list.csv").is_file() or Path("pair_review_list.csv").is_file():
        s = pd.read_csv(next(p for p in (Path("pair_review_list.csv"), c["DL"] / "pair_review_list.csv") if p.is_file()), dtype=str); s = s[s.sha256_a.isin(pos.index) & s.sha256_b.isin(pos.index)]; added(pos[s.sha256_a].values, pos[s.sha256_b].values, 32)
    added(tt.orig_pos.values, tt.pos.values, 64); x = pd.concat(P, ignore_index=True); x = x[x.a != x.b]; x = x.groupby(["a", "b"]).having.agg(lambda v: int(np.bitwise_or.reduce(v.values))).reset_index() if len(x) < 5000 else pooled_having(x)
    if os.environ.get("DG37_TRIAL_PAIR"):                                    # only for local tests without GPU: takes fewer pairs from every source
        x = pd.concat([x[(x.having & k) > 0].sample(frac=1, random_state=1).head(int(os.environ["DG37_TRIAL_PAIR"])) for k in HAVING.values()]).drop_duplicates(["a", "b"]).sort_values(["a", "b"]).reset_index(drop=True)
    x["cos"] = np.concatenate([(F[x.a.values[i:i + 100000]] * F[x.b.values[i:i + 100000]]).sum(1) for i in range(0, len(x), 100000)]).round(5)
    x["priority"] = np.where((x.having & (8 | 16 | 32 | 64)) > 0, 0, np.where((x.having & 2) > 0, 1, np.where((x.having & 4) > 0, 2, 3))); x = x.sort_values(["priority", "a", "b"]).reset_index(drop=True); x.to_csv(c["TMP"] / "pair.csv", index=False)      # if time runs short, drops from the end
    # distorted images: is the original among the K_COMMON nearest groups
    a, b, _ = nearest_by_group(F, tt.pos.values, all_done, group_, K_COMMON, dev); right = dict(zip(tt.pos, group[tt.orig_pos.values])); dup = {v for v, y in zip(a, b) if group[y] == right[v]}; tt["candidates_having_orig"] = [int(v in dup) for v in tt.pos]
    # dataset A: pretend the names are unknown; does every version find another version of itself among the K_COMMON nearest images (every image its own group)
    ia = A.index.values; ia = ia[r.permutation(len(ia))[:3000]]; a, b, _ = nearest_by_group(F, ia, all_done, np.arange(n), K_COMMON, dev); having = {v for v, y in zip(a, b) if group[y] == group[v]}
    tt.to_csv(c["OUT"] / "self_made_images.csv", index=False); (c["OUT"] / "candidates.json").write_text(json.dumps({"dataset_A_found_other_copy_percent": round(100 * len(having) / len(ia), 2), "self_made_found_original_percent": round(100 * float(tt.candidates_having_orig.mean()), 2)}), encoding="utf-8")
    print(f"{len(x):,} distinct pairs to compare. By source:", {t: int(((x.having & k) > 0).sum()) for t, k in HAVING.items()}, flush=True)


HAVING = {"candidates_common": 1, "candidates_inside_train": 2, "joined_only_by_hash": 4, "dataset_A_same_image": 8, "other_produce": 16, "viewed": 32, "self_made": 64}


def pooled_having(x):
    """Merges rows of the same pair and combines the flags. Faster than groupby.agg with hundreds of thousands of rows."""
    x = x.sort_values(["a", "b"], kind="stable").reset_index(drop=True); head = np.flatnonzero(np.r_[True, (x.a.values[1:] != x.a.values[:-1]) | (x.b.values[1:] != x.b.values[:-1])])
    return pd.DataFrame({"a": x.a.values[head], "b": x.b.values[head], "having": np.bitwise_or.reduceat(x.having.values, head)})


# ============================ search for the alignment (GPU) ============================
class CoarseSearch:
    """Transform p_b = s R(angle) L p_a + t, with p measured from the image center in units of the long side. All shifts t are searched by FFT."""

    def __init__(s, D, dev):
        import torch
        s.t, s.dev = torch, dev; X = torch.zeros(len(D), 1, BOX, BOX, dtype=torch.int8); cell = (BOX - SMALL) // 2; X[:, 0, cell:cell + SMALL, cell:cell + SMALL] = torch.from_numpy(np.array(D)); s.X = X.to(dev)
        s.grid = torch.tensor([(l, g, k) for l in (0, 1) for g in ORIG for k in TILE], dtype=torch.float32, device=dev)

    def edges(s, x, th):
        """x (m, 1, K, K), th (m, v, 3) = (flip, angle, scale) -> normalized Fourier transforms (m, v, K, K/2 + 1)."""
        t = s.t; m, v = th.shape[:2]; g = th[..., 1] * math.pi / 180; c, n = t.cos(g) / th[..., 2], t.sin(g) / th[..., 2]; l = 1 - 2 * th[..., 0]       # inverse: L^-1 R^-1 / s
        A = t.zeros(m, v, 2, 3, device=s.dev); A[..., 0, 0], A[..., 0, 1], A[..., 1, 0], A[..., 1, 1] = c * l, n * l, -n, c
        y = t.nn.functional.grid_sample(x.float().repeat_interleave(v, 0), t.nn.functional.affine_grid(A.view(-1, 2, 3), (m * v, 1, BOX, BOX), align_corners=False), align_corners=False)[:, 0]
        return t.fft.rfft2(y / y.flatten(1).norm(dim=1).clamp_min(1e-3)[:, None, None]).view(m, v, BOX, -1)

    def fix(s, FA, b, keep):
        """FA (m, v, ...), b (m,) -> score and shift of the `keep` best variants."""
        t = s.t; y = s.X[b, 0].float(); FB = t.fft.rfft2(y / y.flatten(1).norm(dim=1).clamp_min(1e-3)[:, None, None]); c = t.fft.irfft2(FA.conj() * FB[:, None], s=(BOX, BOX)).flatten(2); d, i = c.max(2); d, v = d.topk(keep, 1); i = i.gather(1, v)
        dy, dx = i // BOX, i % BOX; f = lambda z: t.where(z >= BOX // 2, z - BOX, z).float() / SMALL; return d, v, f(dx), f(dy)

    def __call__(s, a, b, lo=48):
        """Returns (n, 6): score, flip, angle, scale, dx, dy."""
        t = s.t; output = np.zeros((len(a), 6), np.float32); shift = t.tensor([(0, g, k) for g in (-3, -1.5, 0, 1.5, 3) for k in (.95, 1, 1.05)], device=s.dev); V = len(s.grid)
        with t.inference_mode():
            for i in range(0, len(a), lo):
                u, z = np.unique(a[i:i + lo], return_inverse=True); bt = t.from_numpy(np.asarray(b[i:i + lo])).to(s.dev); z = t.from_numpy(z).to(s.dev); ut = t.from_numpy(u).to(s.dev); m = len(bt)
                FA = s.edges(s.X[ut], s.grid[None].expand(len(u), V, 3)); d, v, _, _ = s.fix(FA[z], bt, 3); th = s.grid[v]                                    # the 3 best alignments
                th = (th[:, :, None] * t.tensor([1., 1., 0.], device=s.dev) + t.stack([t.zeros(m, 3, 15, device=s.dev), shift[:, 1].expand(m, 3, 15), th[:, :, None, 2] * shift[:, 2]], 3)).view(m, 45, 3)
                d, v, dx, dy = s.fix(s.edges(s.X[ut[z]], th), bt, 1); k = th[t.arange(m, device=s.dev), v[:, 0]]; output[i:i + lo] = t.cat([d, k, dx, dy], 1).cpu().numpy()
        return output


def step_search(c, gpu, n_gpu):
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); x = pd.read_csv(c["TMP"] / "pair.csv"); a, b = x.a.values, x.b.values; block = np.arange(len(x)) // 960; part = np.flatnonzero(block % n_gpu == gpu); deadline = time.time() + float(os.environ.get("DG37_HOUR_FIND", 6)) * 3600; m = CoarseSearch(np.load(c["TMP"] / "ct_small.npy"), dev); t0, output, K = time.time(), [], 9600 if dev.type == "cuda" else 480
    for i in range(0, len(part), K):
        if time.time() > deadline:
            print(f"  Time for this step is up: dropped {len(part) - i:,} least important pairs at the end of the list.", flush=True); break
        j = part[i:i + K]; output.append(m(a[j], b[j], 48 if dev.type == "cuda" else 8)); n = min(i + K, len(part)); g = time.time() - t0
        if (i // K) % 3 == 0 or n == len(part):
            print(f"  {n:,}/{len(part):,} pairs, {n / g:.0f} pairs/s, about {(len(part) - n) / (n / g) / 60:.0f} min left", flush=True)
    output = np.concatenate(output); np.savez(c["TMP"] / f"find_{gpu}.npz", pos=part[: len(output)], output=output)


# ============================ fine alignment and scoring of every pair (CPU) ============================
SHIFT = 1.08                              # the two directions may be stretched differently by at most 8%


def matrix(k, edge):
    """(flip, angle, scale, dx, dy) -> 2x3 matrix that maps the pixels of image a to b, on a square frame of side x side."""
    l, g, s, dx, dy = k; g = math.radians(g); c, n = s * math.cos(g), s * math.sin(g); u = -1 if l > .5 else 1; cell = (edge - 1) / 2; A = np.array([[c * u, -n], [n * u, c]]); return np.c_[A, np.array([cell + dx * edge, cell + dy * edge]) - A @ np.array([cell, cell])]


def scored(a, b, H):
    """Correlation coefficient of two detail images over the common part that is still usable, and the share of that common part in the smaller usable part."""
    import cv2
    mb = b != 0; kt = b.shape[::-1]; x = cv2.warpAffine(a, H.astype(np.float32), kt, flags=cv2.INTER_LINEAR); code = cv2.warpAffine((a != 0).astype(np.float32), H.astype(np.float32), kt, flags=cv2.INTER_LINEAR) > .99; m = code & mb; n = int(m.sum()); few = min(int(mb.sum()), int(code.sum()) if code.any() else 0, )
    if n < 500:
        return 0.0, 0.0
    u, v = x[m], b[m]; u, v = u - u.mean(), v - v.mean(); return float((u * v).sum() / max(math.sqrt(float((u * u).sum() * (v * v).sum())), 1e-6)), n / max(few, 1)


def calibration(a, b, k):
    """Refines the alignment with ECC (blurred first, sharp later) and keeps the best match. Returns the matrix, the correlation of the whole image, the common part."""
    import cv2
    a, b = a.astype(np.float32), b.astype(np.float32); H = matrix(k, SHEET); good = scored(a, b, H); mb = (b != 0).astype(np.uint8)
    for variant, blurred, epoch in ((cv2.MOTION_AFFINE, 9, 25), (cv2.MOTION_AFFINE, 3, 25)):
        try:
            K = cv2.invertAffineTransform(H).astype(np.float32); _, K = cv2.findTransformECC(b, a, K, variant, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, epoch, 1e-4), mb, blurred); H2 = cv2.invertAffineTransform(K); sv = np.linalg.svd(H2[:, :2], compute_uv=False); m = scored(a, b, H2)
        except cv2.error:
            break
        if .5 < sv[1] and sv[0] < 2 and sv[0] < SHIFT * sv[1] and m[0] > good[0]:                    # do not allow a distortion that turns one item into another
            good, H = m, H2
    return H, good


O, HAVING_CT = 13, 10.0                      # side of a square cell (pixels, on an image with a long side of 160) and the minimum detail for a cell to count


def same_by_cell(a, b, H):
    """Main score: mean of the correlation coefficients within 13 x 13 cells, using only cells with detail in AT LEAST one image. A spot present in one image and missing in the other lowers the score."""
    import cv2
    a, b = a.astype(np.float32), b.astype(np.float32); kt = b.shape[::-1]; H = H.astype(np.float32); x = cv2.warpAffine(a, H, kt, flags=cv2.INTER_LINEAR); m = ((cv2.warpAffine((a != 0).astype(np.float32), H, kt, flags=cv2.INTER_LINEAR) > .99) & (b != 0)).astype(np.float32)
    bx = lambda z: cv2.blur(z, (O, O), borderType=cv2.BORDER_CONSTANT); f = np.maximum(bx(m), 1e-6); u, v = x * m, b * m; mu, mv = bx(u) / f, bx(v) / f; su, sv = np.sqrt(np.maximum(bx(u * u) / f - mu * mu, 0)), np.sqrt(np.maximum(bx(v * v) / f - mv * mv, 0))
    ok = (f >= .6) & (m > 0) & (np.maximum(su, sv) >= HAVING_CT); return (float(((bx(u * v) / f - mu * mv) / (su * sv + 16))[ok].mean()), int(ok.sum())) if ok.sum() >= 200 else (0.0, int(ok.sum()))


def n_pairs(a, b, va, vb, k):
    """Returns (cell score, common part, correlation of the whole image, number of pixels counted)."""
    H, (tq, extra) = calibration(a, b, k); d, n = same_by_cell(va, vb, H); return d, extra, tq, n


def _n_blocks(jobs):
    import cv2
    cv2.setNumThreads(1); tmp, a, b, k = jobs; D, V = (np.load(f"{tmp}/{t}.npy", mmap_mode="r") for t in ("ct_big", "ct_min")); return [n_pairs(D[x], D[y], V[x], V[y], z) for x, y, z in zip(a, b, k)]


def step_pairs(c):
    x = pd.read_csv(c["TMP"] / "pair.csv"); Z = [np.load(p) for p in sorted(c["TMP"].glob("find_*.npz"))]; pos = np.concatenate([z["pos"] for z in Z]); T = np.concatenate([z["output"] for z in Z]); cell = np.argsort(pos); pos, T = pos[cell], T[cell]; assert len(set(pos)) == len(pos); dataset = len(x) - len(pos); x = x.iloc[pos].reset_index(drop=True); T[:, 1] = np.round(T[:, 1])
    print(f"{len(x):,} pairs aligned, dropped {dataset:,} pairs because time was up", flush=True)
    th = np.random.default_rng([SEED_ID, 3]).permutation(len(x)); K = 250; v = [(str(c["TMP"]), x.a.values[th[i:i + K]], x.b.values[th[i:i + K]], T[th[i:i + K], 1:]) for i in range(0, len(x), K)]; output = np.zeros((len(x), 4)); t0 = time.time()
    with ProcessPoolExecutor(THREAD) as ex:
        for j, k in enumerate(ex.map(_n_blocks, v)):
            output[th[j * K:j * K + K]] = k; m = min((j + 1) * K, len(x)); g = time.time() - t0
            if (j + 1) % 40 == 0 or j + 1 == len(v):
                print(f"  {m:,}/{len(x):,} pairs, {m / g:.0f} pairs/s, about {(len(x) - m) / (m / g) / 60:.0f} min left", flush=True)
    x["score"], x["common_part"], x["overall_all_images"], x["n_pixels"], x["coarse_search"] = output[:, 0].round(4), output[:, 1].round(3), output[:, 2].round(4), output[:, 3].astype(int), T[:, 0].round(4); x["flip"], x["orig"], x["ratio"] = T[:, 1].astype(int), T[:, 2].round(1), T[:, 3].round(3); assert np.isfinite(x.score).all(); (c["OUT"] / "dropped_out_of_time.txt").write_text(str(dataset)); x.drop(columns="priority").to_csv(c["OUT"] / "compared_pairs.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


# ============================ automatic threshold and decision for every pair ============================
def half(name):
    """Halves the data by name group: 0 for setting the threshold, 1 for evaluating the detector."""
    return np.array([int(hashlib.sha256(f"{SEED_ID}|\x6e\x75\x61|{t}".encode()).hexdigest(), 16) & 1 for t in name])


EXTRA, FAR_HOURS = .35, 600                   # the common part covers at least 35% of the usable part of the smaller image; two images of dataset A more than 600 seconds apart are treated as different


def capture_time(nd):
    """Capture time (seconds) of the images of dataset A, read from the file name; nan for other images."""
    g = nd.file.str.extract(r"(\d{4}-\d\d-\d\d) at (\d+\.\d\d\.\d\d) ?([AP]M)"); t = (pd.to_datetime(g[0] + " " + g[1] + g[2], format="%Y-%m-%d %I.%M.%S%p", errors="coerce") - pd.Timestamp("1970-01-01")).dt.total_seconds(); return t.where(nd.datasets.str.contains("sriramr")).values


def pair_kind(x, nd):
    """Groups of pairs with a known answer. other_kind: different kinds of produce. distant: DINOv2 candidates within dataset A, same kind and label, captured more than 10 minutes apart."""
    n = len(nd); b = np.minimum(x.b.values, n - 1); a = x.a.values; true = x.b.values < n; t = capture_time(nd); nh = (nd.category + "/" + nd.label).values; d = np.abs(t[a] - t[b])
    return {"other_kind": ((x.having.values & 16) > 0) & true, "distant": true & ((x.having.values & 3) > 0) & (nh[a] == nh[b]) & (d > FAR_HOURS), "close_hour": true & (nh[a] == nh[b]) & (d > 0) & (d <= 60), "dataset_A_same_image": (x.having.values & 8) > 0, "self_made": (x.having.values & 64) > 0}


def threshold(x, nd):
    """Locked rule, uses HALF 0 only: the lowest score that satisfies both: at most 0.1% of the other-kind pairs pass, and at most 1% of the distant pairs pass. Never below 0.5.
    In effect: at most 0.05% of the other-kind pairs and 0.5% of the distant pairs."""
    h = half(nd.cluster_name.values)[x.a.values] == 0; L = pair_kind(x, nd); d = np.where(x.common_part >= EXTRA, x.score, 0); u, v = np.sort(d[L["other_kind"] & h])[::-1], np.sort(d[L["distant"] & h])[::-1]; level = lambda z, t: float(z[int(math.floor(t * len(z)))]) + 1e-4 if len(z) else 0.0
    return {"score": round(max(.5, level(u, .001), level(v, .01)), 4), "score_strict": round(max(.5, level(u, .0005), level(v, .005)), 4), "n_pairs_reaching_threshold": {"other_kind": len(u), "distant": len(v)}}


def is_same_image(x, t):
    return ((x.score >= t) & (x.common_part >= EXTRA)).values


def file_hash(p):
    """Hash of a source file, independent of trailing line breaks."""
    return hashlib.sha256(Path(p).read_text(encoding="utf-8").rstrip().encode()).hexdigest()[:16]


def read_config(p):
    c = json.loads(Path(p).read_text(encoding="utf-8")); c["DL"], c["TMP"], c["OUT"] = Path(c["data"]), Path(c["tmp"]), Path(c["output"]); c["TMP"].mkdir(parents=True, exist_ok=True); c["OUT"].mkdir(parents=True, exist_ok=True); return c


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(); p.add_argument("step", choices=["image", "dino", "find", "pair"]); p.add_argument("--config", required=True); p.add_argument("--gpu", type=int, default=0); p.add_argument("--n_gpu", type=int, default=1); p = p.parse_args(); c = read_config(p.config); t0 = time.time()
    {"image": step_images, "dino": step_dino, "find": lambda c: step_search(c, p.gpu, p.n_gpu), "pair": step_pairs}[p.step](c); print(f"— finished step {p.step}, {(time.time() - t0) / 60:.1f} min left", flush=True)
