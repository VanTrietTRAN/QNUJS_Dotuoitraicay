# DG37, stage F - checks the duplicate links with SSCD (Pizzi et al., CVPR 2022), model sscd_disc_mixup of the authors, not retrained. Locked plan: 1_data/PLAN_STAGE_F.md.
# The notebook dg37-8-sscd-check calls this file step by step: images -> embed (one half per GPU) -> compare -> samples. Every step is a separate process.
# Similarity of two images = largest cosine over 24 orientations (12 angles x flip), computed in both directions. Stored as integers: 10000 x cosine.
import argparse, hashlib, io, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import dg37_detector as dt

SEED_ID = 20261228
EDGE = int(os.environ.get("DG37_EDGE", 320)); N_ORIG = int(os.environ.get("DG37_N_ORIG", 12)); LO = int(os.environ.get("DG37_LO", 8)); THREAD = int(os.environ.get("DG37_THREAD", os.cpu_count() or 2))      # the environment variable is only for local tests
N_SELF_MADE, N_NEG, SAVE_FROM, SAVE_AT_MOST = 3000, 10000, 7000, 2_500_000          # stores every pair of different name groups with similarity of at least 0.70
DIRECTION = [(360.0 / N_ORIG * i, l) for l in (0, 1) for i in range(N_ORIG)]          # orientation 0 = upright image, no flip
file_hash = lambda p: hashlib.sha256(Path(p).read_text(encoding="utf-8").rstrip().encode()).hexdigest()[:16]


def datasets_abc(nd):
    return np.where(nd.datasets.str.contains("sriramr"), "A", np.where(nd.datasets.str.contains("swoyam"), "B", "C"))


def self_made_images(nd):
    """Rebuilds the 3,000 images of datasets B and C that stage E distorted: same way of drawing, same seed."""
    r = np.random.default_rng([dt.SEED_ID, 1]); dataset = datasets_abc(nd); m = min(N_SELF_MADE // 2, (dataset == "B").sum(), (dataset == "C").sum()); return np.sort(np.concatenate([r.choice(np.flatnonzero(dataset == b), m, replace=False) for b in "BC"]))


# ============================ image reading ============================
def _read(jobs):
    from PIL import Image
    tmp, block = jobs; X = np.lib.format.open_memmap(f"{tmp}/rgb.npy", mode="r+"); T = np.lib.format.open_memmap(f"{tmp}/ratio.npy", mode="r+")
    for i, p, sha, make in block:
        b = Path(p).read_bytes()
        if hashlib.sha256(b).hexdigest() != sha and not os.environ.get("DG37_DATASET_CHECK_CODE"):
            raise ValueError(f"The image on disk differs from the recorded hash: {p}")
        with Image.open(io.BytesIO(b)) as im:
            rgb = im.convert("RGB")
        if make:
            rgb = Image.fromarray(dt.distorted(np.asarray(rgb), np.random.default_rng([dt.SEED_ID, 7, i]))[0])
        T[i] = rgb.size[0] / rgb.size[1]; X[i] = np.asarray(rgb.resize((EDGE, EDGE), Image.BILINEAR))


def step_images(c):
    nd = pd.read_csv(c["DL"] / "images.csv", dtype=str); n = len(nd); orig = self_made_images(nd); N = n + len(orig); t = c["TMP"]; print(f"{n:,} real images and {len(orig):,} distorted images (exactly the images of stage E)", flush=True)
    np.lib.format.open_memmap(t / "rgb.npy", mode="w+", dtype=np.uint8, shape=(N, EDGE, EDGE, 3)).flush(); np.lib.format.open_memmap(t / "ratio.npy", mode="w+", dtype=np.float32, shape=(N,)).flush()
    P = [str(Path(c["orig_dataset"][b]) / x) for b, x in zip(nd.dataset, nd.file)]; jobs = [(i, P[i], nd.sha256[i], False) for i in range(n)] + [(n + j, P[g], nd.sha256[g], True) for j, g in enumerate(orig)]; block = [(str(t), jobs[a:a + 200]) for a in range(0, N, 200)]; t0 = time.time()
    with ProcessPoolExecutor(THREAD) as ex:
        for j, _ in enumerate(ex.map(_read, block), 1):
            if j % 30 == 0 or j == len(block):
                print(f"  {min(j * 200, N):,}/{N:,} images, {min(j * 200, N) / (time.time() - t0):.0f} images/s", flush=True)
    assert (np.load(t / "ratio.npy", mmap_mode="r") > 0).all()


# ============================ SSCD vectors ============================
def rotate(x, tl, orig, flip):
    """x (B, 3, C, C) stretched to a square; tl = true width / height. Rotates at the true aspect ratio and stretches back to a square. Right angles swap the frame, oblique angles keep it. Empty areas are black."""
    import torch
    r = math.radians(orig); c, s = math.cos(r), math.sin(r); square = abs(round(orig / 90) * 90 - orig) < 1e-6 and round(orig / 90) % 2 == 1; w, h = (torch.ones_like(tl), tl) if square else (tl, torch.ones_like(tl)); d = -1.0 if flip else 1.0; cell = torch.zeros_like(tl)
    M = torch.stack([torch.stack([d * c * w / tl, -s * h / tl, cell], 1), torch.stack([d * s * w, c * h, cell], 1)], 1)
    return torch.nn.functional.grid_sample(x, torch.nn.functional.affine_grid(M, x.shape, align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)


def step_embed(c, g, G):
    """GPU number g of G: 24-orientation vectors for the images i with i % G == g."""
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); m = torch.jit.load(str(c["TMP"] / "sscd.pt"), map_location=dev).eval(); X = np.load(c["TMP"] / "rgb.npy", mmap_mode="r"); T = np.load(c["TMP"] / "ratio.npy"); I = np.arange(g, len(X), G); mean_rgb, std_rgb = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))); half = {"right": dev.type == "cuda"}

    def execute(i):
        x = torch.from_numpy(np.array(X[i])).to(dev).permute(0, 3, 1, 2).float().div(255); tl = torch.from_numpy(T[i]).to(dev); y = torch.cat([(rotate(x, tl, a, l) if (a, l) != (0.0, 0) else x) for a, l in DIRECTION]); y = (y - mean_rgb) / std_rgb
        with torch.autocast(dev.type, enabled=half["right"], dtype=torch.float16 if dev.type == "cuda" else torch.bfloat16):
            e = m(y)
        e = e.float(); return (e / e.norm(dim=1, keepdim=True)).view(len(DIRECTION), len(i), -1).transpose(0, 1)
    with torch.inference_mode():
        a = execute(I[:LO])
        if half["right"]:                                                          # half precision must agree with full precision, otherwise full precision is used
            half["right"] = False; b = execute(I[:LO]); shift = float((a - b).abs().max()); half["right"] = bool(np.isfinite(shift) and shift < .01); print(f"Deviation between half and full precision: {shift:.5f} -> {'using half precision' if half['right'] else 'using full precision (slower)'}", flush=True)
        E = np.lib.format.open_memmap(c["TMP"] / f"e_{g}.npy", mode="w+", dtype=np.float16, shape=(len(I), len(DIRECTION), a.shape[2])); t0 = time.time()
        for j in range(0, len(I), LO):
            E[j:j + LO] = execute(I[j:j + LO]).cpu().numpy().astype(np.float16); k = j // LO + 1
            if k in (20, 100) or k % 400 == 0:
                already = min(j + LO, len(I)); print(f"  {already:,}/{len(I):,} images, about {(len(I) - already) * (time.time() - t0) / already / 60:.0f} min left", flush=True)
    E.flush(); assert np.isfinite(np.asarray(E[:, 0])).all(); print("Vectors done", len(I), "images on", dev, flush=True)


# ============================ comparison of all pairs ============================
class SimilarityTable:
    """n x n similarity table (int16, 10000 x cosine), on the temporary disk."""

    def __init__(s, c, n, G):
        import torch
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); s.E = [np.load(c["TMP"] / f"e_{g}.npy", mmap_mode="r") for g in range(G)]; s.G, s.n, s.dev = G, n, dev; N = sum(map(len, s.E)); th = np.empty((N, s.E[0].shape[2]), np.float32)
        for g in range(G):
            th[g::G] = s.E[g][:, 0]
        s.th = torch.from_numpy(th).to(dev); s.R = s.th[:n]; s.S = np.lib.format.open_memmap(c["TMP"] / "identical.npy", mode="w+", dtype=np.int16, shape=(n, n)); t0 = time.time()
        with torch.inference_mode():
            for a in range(0, n, 256):
                s.S[a:a + 256] = s.asked(np.arange(a, min(a + 256, n)), s.R)
        print(f"  one-directional similarity table done, {time.time() - t0:.0f} seconds", flush=True); B = 2048
        for a in range(0, n, B):                                                 # takes the larger number of the two directions
            for b in range(a, n, B):
                u, v = s.S[a:a + B, b:b + B], s.S[b:b + B, a:a + B]; m = np.maximum(u, v.T); s.S[a:a + B, b:b + B] = m; s.S[b:b + B, a:a + B] = m.T
        print(f"  both directions done, {time.time() - t0:.0f} seconds", flush=True)

    def vec(s, i):
        return np.stack([s.E[j % s.G][j // s.G] for j in i])

    def asked(s, i, R):
        """Image i (every orientation) queries store R: integer 10000 x largest cosine."""
        import torch
        q = torch.from_numpy(s.vec(i).astype(np.float32)).to(s.dev); k = q.shape[1]; return (q.reshape(-1, q.shape[2]) @ R.T).view(len(i), k, -1).amax(1).mul(10000).round().clamp(-10000, 10000).to(torch.int16).cpu().numpy()


def nearest(S, row, cols):
    """For every row: the largest value and its column, only within `cols`. (-10000, -1) if there are no columns."""
    if not len(row) or not len(cols):
        return np.full(len(row), -10000, np.int16), np.full(len(row), -1, np.int32)
    v, j = np.empty(len(row), np.int16), np.empty(len(row), np.int32)
    for a in range(0, len(row), 512):
        u = np.asarray(S[row[a:a + 512]])[:, cols]; k = u.argmax(1); v[a:a + 512] = u[np.arange(len(u)), k]; j[a:a + 512] = cols[k]
    return v, j


def step_compare(c, G):
    nd = pd.read_csv(c["DL"] / "images.csv", dtype=str); n = len(nd); F = np.load(c["stage_f"]); B = SimilarityTable(c, n, G); S = B.S; all_done = np.arange(n); _, group = np.unique(nd.cluster_name.values, return_inverse=True); _, category = np.unique(nd.category.values, return_inverse=True); rotten = (nd.label == "Rotten").values; file = nd.file.str.split("/").str[-1]; output = {}

    def same_kind(row, cols):
        """nearest, but counting only images of the same kind of produce."""
        v, j = np.full(len(row), -10000, np.int16), np.full(len(row), -1, np.int32)
        for l in range(category.max() + 1):
            m = category[row] == l; v[m], j[m] = nearest(S, row[m], cols[category[cols] == l])
        return v, j
    a, b = F["a"].astype(np.int64), F["b"].astype(np.int64); output["pairs_stage_e"] = S[a, b]                                                    # same order as stage_f.npz
    g = pd.read_csv(c["DL"] / "pair_near_duplicate.csv", dtype=str); pos = pd.Series(all_done, index=nd.sha256); g = g[g.sha_a.isin(pos.index) & g.sha_b.isin(pos.index)]; a, b = pos[g.sha_a].values, pos[g.sha_b].values; m = group[a] != group[b]; a, b = np.minimum(a, b)[m], np.maximum(a, b)[m]; output.update(hash_a=a.astype(np.uint16), hash_b=b.astype(np.uint16), digest=S[a, b]); print(f"  pairs of stage E {len(F['a']):,}, hash pairs {len(a):,}", flush=True)
    A = nd[nd.datasets.str.contains("sriramr")]; orig_ = {x: i for i, x in zip(A.index, A.cluster_name) if file[i].startswith("Screen Shot")}; v = np.array([(orig_[x], i) for i, x in zip(A.index, A.cluster_name) if x in orig_ and orig_[x] != i]); output.update(setA_orig=v[:, 0].astype(np.uint16), setA_copies=v[:, 1].astype(np.uint16), setA=S[v[:, 0], v[:, 1]])
    orig = self_made_images(nd); new = np.empty(len(orig), np.int16)
    for i in range(0, len(orig), 256):
        u, w = np.arange(n + i, min(n + i + 256, n + len(orig))), orig[i:i + 256]; k = np.arange(len(u)); new[i:i + 256] = np.maximum(B.asked(u, B.th[w])[k, k], B.asked(w, B.th[u])[k, k])
    output.update(make_orig=orig.astype(np.uint16), make=new); r = np.random.default_rng([SEED_ID, 3]); h = np.sort(r.choice(n, min(N_NEG, n), replace=False)); kl, kn = (np.full(len(h), -10000, np.int16) for _ in range(2)); jl, jn = (np.full(len(h), -1, np.int32) for _ in range(2))
    for l in range(category.max() + 1):
        m = category[h] == l; kl[m], jl[m] = nearest(S, h[m], all_done[category != l])
        for t in (False, True):
            m = (category[h] == l) & (rotten[h] == t); kn[m], jn[m] = nearest(S, h[m], all_done[(category == l) & (rotten != t)])
    output.update(neg=h.astype(np.uint16), neg_other_kind=kl, neg_other_kind_j=jl, neg_opposite_label=kn, neg_opposite_label_j=jn); print("  pairs with a known answer done", flush=True)
    for k in range(10):                                                          # experiment 3
        s = F["state"][k]; i = np.flatnonzero(s >= 5); te = np.flatnonzero(s >= 4); output[f"exp3_{k}_pos"] = i.astype(np.uint16)
        for side, cols in ((1, np.flatnonzero((s == 1) | (s == 3))), (2, np.flatnonzero((s == 2) | (s == 3)))):
            v, j = same_kind(i, cols); output[f"exp3_{k}_train{side}"], output[f"exp3_{k}_train{side}_j"] = v, j
        v, j = same_kind(te, np.flatnonzero(s < 4)); output[f"test_{k}_pos"], output[f"test_{k}"] = te.astype(np.uint16), v
    Z = np.load(c["DL"] / "split.npz"); ch = pd.read_csv(c["DL"] / "scored.csv", keep_default_na=False); ch = ch[ch.group == "abc"]
    for k in range(10):                                                          # experiment 1
        i = ch.pos.values[ch.pair.values == k].astype(int); output[f"exp1_{k}_pos"] = i.astype(np.uint16)
        for side in ("leaky", "clean"):
            output[f"exp1_{k}_{side}"], output[f"exp1_{k}_{side}_j"] = same_kind(i, Z[f"abc__{k:02d}__{side}"].astype(int))
    print("  training sets done", flush=True); mark = np.arange(5000, 10001, 500); tally = {t: np.zeros(len(mark), np.int64) for t in ("same_name", "same_kind_same_label", "same_kind_opposite_label", "other_kind")}; foreign, Lb, Lv = [], [], []; K = 1024
    for a in range(0, n, K):                                                     # counts every pair a < b from 0.50; stores pairs of different name groups from 0.70
        u = np.asarray(S[a:a + K]); x, y = np.nonzero(u >= 5000); m = y > x + a; x, y = x[m] + a, y[m]; v = u[x - a, y]; ct = group[x] == group[y]; cl = category[x] == category[y]; cn = rotten[x] == rotten[y]
        for t, m in (("same_name", ct), ("same_kind_same_label", ~ct & cl & cn), ("same_kind_opposite_label", ~ct & cl & ~cn), ("other_kind", ~ct & ~cl)):
            tally[t] += np.array([(v[m] >= z).sum() for z in mark])
        m = ~ct & (v >= SAVE_FROM); foreign.append(x[m]); Lb.append(y[m]); Lv.append(v[m])
    x, y, v = (np.concatenate(z) for z in (foreign, Lb, Lv)); total = len(x)
    if total > SAVE_AT_MOST:
        i = np.sort(np.argsort(-v.astype(int), kind="stable")[:SAVE_AT_MOST]); x, y, v = x[i], y[i], v[i]
    output.update(sscd_a=x.astype(np.uint16), sscd_b=y.astype(np.uint16), sscd=v); np.savez_compressed(c["OUT"] / "sscd_similarity.npz", **output)
    (c["OUT"] / "tally_pair.json").write_text(json.dumps({"mark": (mark / 10000).tolist(), "n_pairs": {t: d.tolist() for t, d in tally.items()}, "pairs_from_0.7_other_name_group": int(total), "stored": int(len(x))}, ensure_ascii=False, indent=1), encoding="utf-8"); print(f"done: {total:,} pairs of different name groups with similarity of at least 0.70, stored {len(x):,}", flush=True)


# ============================ sample images ============================
NAME_GROUP = {1: "1_same_original", 2: "2_hash_and_detector", 3: "3_missed_by_hash", 4: "4_consecutive_shots", 5: "5_joined_wrongly_by_hash", 6: "6_suspect"}


def step_samples(c):
    """Exports the image pairs drawn in advance (only datasets B and C) and one composite sheet per group."""
    from PIL import Image, ImageDraw
    nd = pd.read_csv(c["DL"] / "images.csv", dtype=str); F = np.load(c["stage_f"]); output = c["OUT"] / "illustration_images"; output.mkdir(exist_ok=True); num = {}
    for g, a, b in zip(F["group_sample"].tolist(), F["sample_a"].tolist(), F["sample_b"].tolist()):
        num[g] = num.get(g, 0) + 1
        for side, i in (("a", a), ("b", b)):
            assert "sriramr" not in nd.datasets[i]
            with Image.open(Path(c["orig_dataset"][nd.dataset[i]]) / nd.file[i]) as im:
                im = im.convert("RGB"); im.thumbnail((640, 640), Image.LANCZOS); im.save(output / f"{NAME_GROUP[g]}__{num[g]}{side}.jpg", quality=92)
    for g, t in NAME_GROUP.items():
        cell = Image.new("RGB", (4 * 420, 2 * 235), "white"); d = ImageDraw.Draw(cell)
        for s in range(1, num[g] + 1):
            x0, y0 = ((s - 1) % 4) * 420, ((s - 1) // 4) * 235; d.text((x0 + 5, y0 + 3), f"{t}  pair {s}", fill="black")
            for k, side in enumerate("ab"):
                im = Image.open(output / f"{t}__{s}{side}.jpg"); im.thumbnail((200, 210)); cell.paste(im, (x0 + 5 + k * 205, y0 + 18))
        cell.save(output / f"paired_sheet_{t}.png")
    print("done", 2 * sum(num.values()), "sample images", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); p = argparse.ArgumentParser(); p.add_argument("step", choices=["image", "embed", "num", "sample"]); p.add_argument("--gpu", type=int, default=0); p.add_argument("--n_gpu", type=int, default=1); p.add_argument("--config", required=True); a = p.parse_args(); h = json.loads(Path(a.config).read_text(encoding="utf-8")); c = {"DL": Path(h["data"]), "TMP": Path(h["tmp"]), "OUT": Path(h["output"]), "orig_dataset": h["orig_dataset"], "stage_f": h["stage_f"]}
    {"image": lambda: step_images(c), "embed": lambda: step_embed(c, a.gpu, a.n_gpu), "num": lambda: step_compare(c, a.n_gpu), "sample": lambda: step_samples(c)}[a.step]()
