# DG37 - rebuilds the data: hashes the images, matches the sources, groups duplicate images into clusters, makes two splits.
# Shared by the Kaggle notebook dg37-1-data and by local test runs.
import csv, hashlib, io, json, os, re, unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

DATASET = {  # short name -> path on Kaggle
    "sriramr": "sriramr/fruits-fresh-and-rotten-for-classification",
    "swoyam2609": "swoyam2609/fresh-and-stale-classification",
    "muhriddin": "muhriddinmuxiddinov/fruits-and-vegetables-dataset",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SEED = 20261224          # the only seed of the splits
THRESHOLD = [(5, 8), (4, 6), (3, 4)]  # (pHash, dHash); uses the first threshold that does not merge everything into one cluster
LARGEST_CLUSTER = 0.05           # the largest cluster may hold at most 5% of the distinct contents, otherwise the threshold is tightened
TEST_PART = 0.60              # part of the contents kept out of training: 60% test, 40% validation
CLUSTERS_INTO_TRAIN = 0.20          # a cluster larger than 20% of the test quota of its group (kind, label) always goes to training
SUBSET = ("train", "val", "test")


# ---------- 1. Find the datasets and hash the images ----------
def find_folder(orig, name, after=4, skipped=()):
    """Finds the folder with the name of the dataset, regardless of how Kaggle sets the path."""
    row = [(str(orig), 0)]
    while row:
        d, s = row.pop(0)
        try:
            with os.scandir(d) as few:
                rest = sorted(x.name for x in few if x.is_dir())
        except OSError:
            continue
        if name in rest:
            return Path(d) / name
        if s + 1 < after:
            row += [(os.path.join(d, x), s + 1) for x in rest if x not in skipped]
    return None


def find_file(orig, name, skipped=(), after=7):
    orig = Path(orig)
    for d, rest, file in os.walk(orig):
        if len(Path(d).relative_to(orig).parts) >= after:
            rest[:] = []
        rest[:] = sorted(c for c in rest if c not in skipped)
        if name in file:
            return Path(d) / name
    return None


def list_images(orig):
    output = []
    for d, rest, file in os.walk(orig):
        rest.sort()
        output += [Path(d) / t for t in sorted(file) if Path(t).suffix.lower() in IMAGE_SUFFIXES]
    return output


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run_thread(func, jobs, label, thread=None, new=8192):
    thread = thread or min(8, (os.cpu_count() or 2) * 2)
    output = []
    with ThreadPoolExecutor(thread) as ex:
        for i in range(0, len(jobs), new):
            output += ex.map(func, jobs[i:i + new])
            print(f"  {label}: {len(output):,}/{len(jobs):,}", flush=True)
    return output


def dataset_hashes(name, orig):
    P = list_images(orig)
    H = run_thread(sha256_file, P, name)
    return pd.DataFrame({"dataset": name, "file": [p.relative_to(orig).as_posix() for p in P], "sha256": H})


# ---------- 2. pHash, dHash (computed as in the earlier project) ----------
_u = np.arange(8, dtype=np.float32)[:, None]
_x = np.arange(32, dtype=np.float32)[None, :]
_dct = np.cos(np.pi * (_x + 0.5) * _u / 32).astype(np.float32) * np.float32(np.sqrt(2 / 32))
_dct[0] /= np.float32(np.sqrt(2))
_LZ = Image.Resampling.LANCZOS


def _n(bits):
    return int.from_bytes(np.packbits(bits.reshape(-1)).tobytes(), "big")


def _ph(large):
    c = (_dct @ large @ _dct.T).reshape(-1)
    b = c > np.median(c[1:])
    b[0] = False
    return _n(b)


def _dh(small):
    return _n(small[:, 1:] > small[:, :-1])


def hash_8_directions(gray):
    """Hashes of the 8 directions: original, mirrored, then rotated by 90/180/270 degrees with the mirrored copy of each.
    Only 3 resizes, then the small matrix is rotated, which is faster than rotating the full image 8 times."""
    large = np.asarray(gray.resize((32, 32), _LZ), dtype=np.float32)
    equivalent = np.asarray(gray.resize((9, 8), _LZ))
    read = np.asarray(gray.resize((8, 9), _LZ))
    output = []
    for k in range(4):
        a, s = np.rot90(large, k), np.rot90(equivalent if k % 2 == 0 else read, k)
        output += [(_ph(a), _dh(s)), (_ph(a[:, ::-1]), _dh(s[:, ::-1]))]
    return output


def read_hash_image(p):
    try:
        with Image.open(p) as im:
            return hash_8_directions(ImageOps.exif_transpose(im).convert("L"))
    except Exception as e:  # broken image: report it, do not stop the whole notebook
        return f"{type(e).__name__}: {e}"


def variants_from_hash(ph, dh):
    """Estimates the hashes of the horizontal flip, vertical flip and 180-degree rotation from the original hash alone (when there is no image)."""
    n = len(ph)
    P = np.unpackbits(ph.astype(">u8").view(np.uint8).reshape(n, 8), axis=1).reshape(n, 8, 8)
    D = np.unpackbits(dh.astype(">u8").view(np.uint8).reshape(n, 8), axis=1).reshape(n, 8, 8)
    le = (np.arange(8) % 2).astype(np.uint8)
    output = []
    for equivalent, read in ((0, 0), (1, 0), (1, 1), (0, 1)):
        p, d = P.copy(), D.copy()
        if equivalent:
            p ^= le[None, None, :]
            d = 1 - d[:, :, ::-1]
        if read:
            p ^= le[None, :, None]
            d = d[:, ::-1, :]
        p[:, 0, 0] = 0
        g = lambda b: np.packbits(b.reshape(n, 64), axis=1).view(">u8").reshape(n).astype(np.uint64)
        output.append(np.stack([g(p), g(np.ascontiguousarray(d))], 1))
    return np.stack(output, 1)  # (n, 4, 2)


_tables = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def tally_bit(v):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(v)
    return _tables[v.view(np.uint8).reshape(*v.shape, 8)].sum(-1, dtype=np.uint8)


def pair_near_duplicate(A, B=None, p_max=5, d_max=8):
    """A: (n, orientations, 2) uint64. B: (m, 2) or None (compares A with itself). Returns i, j, d_pHash, d_dHash, orientation."""
    self_compare = B is None
    B = A[:, 0, :] if self_compare else B
    bp, bd = np.ascontiguousarray(B[:, 0]), np.ascontiguousarray(B[:, 1])

    def jobs(a):
        output = []
        for h in range(A.shape[1]):
            q = np.ascontiguousarray(A[a:a + 256, h, 0])
            K = tally_bit(q[:, None] ^ bp[None, :])
            i, j = np.nonzero(K <= p_max)
            if self_compare:
                m = i + a < j
                i, j = i[m], j[m]
            d = tally_bit(np.ascontiguousarray(A[a + i, h, 1]) ^ bd[j])
            m = d <= d_max
            output.append(np.stack([a + i[m], j[m], K[i[m], j[m]], d[m], np.full(m.sum(), h)], 1).astype(np.int64))
        return np.concatenate(output)

    with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
        output = list(ex.map(jobs, range(0, len(A), 256)))
    output = pd.DataFrame(np.concatenate(output) if output else np.zeros((0, 5), int), columns=["i", "j", "dp", "dd", "direction"])
    return output.sort_values(["i", "j", "dp", "dd", "direction"]).drop_duplicates(["i", "j"]).reset_index(drop=True)


# ---------- 3. Read the file names: transformed images and images of the same shot ----------
_PREFIX = re.compile(r"^(?:rotated_by_\d+_|translation_|vertical_flip_|horizontal_flip_|saltandpepper_|copy of )+")
_SHOT = re.compile(r"screen[\W_]*shot[\W_]+(20\d{2})[\W_]+(\d{2})[\W_]+(\d{2})[\W_]+(?:at[\W_]+)?"
                   r"(\d{1,2})[\W_]+(\d{2})[\W_]+(\d{2})[\W_]+([ap]m)")
_MACHINE = re.compile(r"(?<![a-z0-9])(?:img|dsc|pxl)[_-](20\d{6})[_-](\d{6})(?!\d)")
_ROBO = re.compile(r"^(.+)_(?:jpg|jpeg|png|webp)\.rf\.[0-9a-z]+\.\w+$")
_N_COPIES = re.compile(r"^(.+)\.(?:jpg|jpeg|png)_\d+_\d+\.\w+$")


def name_key(name):
    """Key of the original image derived from the file name; empty if the name says nothing (e.g. 'freshApple (12).jpg')."""
    t = _PREFIX.sub("", unicodedata.normalize("NFC", name.split("/")[-1]).casefold())
    m = _SHOT.search(t)
    if m:
        n, th, ng, g, p, s, b = m.groups()
        return f"screen/{n}{th}{ng}/{int(g) % 12 + 12 * (b == 'pm'):02d}{p}{s}"
    m = _MACHINE.search(t)
    if m:
        return f"machine_image/{m[1]}/{m[2]}"
    m = _ROBO.match(t)
    if m:
        return f"roboflow/{m[1]}"
    m = _N_COPIES.match(t)
    if m:
        return f"n_copies/{m[1]}"
    return ""


# ---------- 4. Build the clusters ----------
class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def orig(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def joined(self, a, b):
        a, b = self.orig(a), self.orig(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)

    def label(self):
        return np.array([self.orig(i) for i in range(len(self.p))])


def make_clusters(content, name_by_sha, pair):
    """content: table with one SHA-256 per row (columns sha256, kind, label). name_by_sha: sha -> set of file names.
    Returns content with cluster_name (SHA + name) and cluster (near-duplicates added), the sensitivity table, and the threshold used."""
    nd = content.reset_index(drop=True).copy()
    h, head = UnionFind(len(nd)), {}
    for i, (s, category) in enumerate(zip(nd.sha256, nd.category)):
        for k in sorted({name_key(t) for t in name_by_sha[s]} - {""}):
            h.joined(i, head.setdefault((category, k), i))
    nd["cluster_name"] = h.label()
    orig = list(h.p)
    sensitivity, choose, chosen_label = [], None, None
    for p, d in [(6, 8)] + THRESHOLD + [(0, 0)]:
        h.p = list(orig)
        c = pair[(pair.dp <= p) & (pair.dd <= d)]
        for i, j in zip(c.i.tolist(), c.j.tolist()):
            h.joined(i, j)
        n = h.label()
        k = Counter(n.tolist())
        two = pd.Series(nd.label.values).groupby(n).nunique()
        sensitivity.append({"phash": p, "dhash": d, "n_edges": len(c), "n_clusters": len(k), "cluster_1_image": sum(v == 1 for v in k.values()),
                        "largest_cluster": max(k.values()), "share_largest_cluster": max(k.values()) / len(nd), "two_label_clusters": int((two > 1).sum())})
        if (p, d) in THRESHOLD and choose is None and max(k.values()) <= LARGEST_CLUSTER * len(nd):
            choose, chosen_label = (p, d), n
    if choose is None:
        raise RuntimeError("Every threshold merges into one cluster that is too large. See the sensitivity table:\n" + pd.DataFrame(sensitivity).to_string())
    # stable cluster name: first 12 characters of the smallest SHA in the cluster
    for cols, label in (("cluster_name", nd.cluster_name.values), ("cluster", chosen_label)):
        small = pd.Series(nd.sha256.values).groupby(label).min()
        nd[cols] = [small[x][:12] for x in label]
    return nd, pd.DataFrame(sensitivity), choose


# ---------- 5. Two splits ----------
def split(file, nd):
    """file: one row per file of the source dataset (archive_path, sha256, kind, label, original_set).
    nd: result of make_clusters. Returns the split table (way, subset, archive_path, ...) and the common test table."""
    rng = np.random.default_rng(SEED)
    file = file.merge(nd[["sha256", "cluster", "cluster_name"]], on="sha256", validate="m:1").sort_values(["sha256", "archive_path"]).reset_index(drop=True)
    file["cell"] = file.category + "/" + file.label
    n1 = file.drop_duplicates("sha256").set_index("sha256")
    in_original_test = set(file.sha256[file.original_set == "test"])
    K = n1.cell.value_counts()
    tg = file[file.original_set == "train"]
    F, C = tg.cell.value_counts(), tg.drop_duplicates("sha256").cell.value_counts()
    rest = {cell: int(K[cell] - C.get(cell, 0)) for cell in K.index}      # number of contents allowed to leave training
    only_test = {cell: int(round(TEST_PART * rest[cell])) for cell in rest}
    tally = {c: Counter(g) for c, g in n1.groupby("cluster").cell}    # cluster -> number of contents per cell
    main = {c: max(sorted(v), key=lambda cell: v[cell]) for c, v in tally.items()}
    # Large clusters always stay in training, but contribute exactly the images they had in the original training set; the surplus is not used in the clean split.
    # Otherwise a few large clusters would fill the clean training set (rotten bell pepper: 15 clusters against 275) and the score would shift because of lower diversity, not because of duplicates.
    large = {c for c, v in tally.items() if sum(v.values()) > max(CLUSTERS_INTO_TRAIN * max(only_test[main[c]], 1), 1)}
    in_original_train = set(tg.sha256)
    dataset = {s for s, c in zip(n1.index, n1.cluster) if c in large and s not in in_original_train}
    for cell, v in Counter(n1.cell[sorted(dataset)]).items():
        rest[cell] -= v
    only_test = {cell: int(round(TEST_PART * rest[cell])) for cell in rest}
    scored = {n1.cluster[s] for s in in_original_test}
    near = {}

    def label_cluster(ds, subset, ceiling):
        """Takes the shuffled clusters in turn and stops when the quota is reached; no cell may exceed the part allowed to leave training."""
        already = Counter()
        for c in ds:
            cell, v = main[c], tally[c]
            if c in near or c in large:
                continue
            if already[cell] + v[cell] > ceiling[cell] or any(v[x] > rest[x] for x in v):
                continue
            near[c] = subset
            already[cell] += v[cell]
            for x in v:
                rest[x] -= v[x]

    ds = np.array(sorted(tally))
    label_cluster([c for c in rng.permutation(ds) if c in scored], "test", only_test)
    label_cluster(list(rng.permutation(ds)), "val", dict(rest))
    file["clean_set"] = ["dataset" if s in dataset else near.get(c, "train") for s, c in zip(file.sha256, file.cluster)]

    # clean training set: same number of contents and of files as the original training set in every cell (kind, label)
    keep, edge_report, dataset_orig = [], [], []
    for cell in sorted(K.index):
        store = file[(file.cell == cell) & (file.clean_set == "train")]
        f, c = int(F.get(cell, 0)), int(C.get(cell, 0))
        sha = rng.permutation(np.array(sorted(store.sha256.unique())))[:c]
        k = store[store.sha256.isin(set(sha))].sample(frac=1, random_state=rng.integers(2**31))
        unit = k.drop_duplicates("sha256").index
        added = [i for i in k.index if i not in set(unit)][: max(f - len(unit), 0)]
        keep += list(unit) + added
        passed = len(unit) + len(added)
        if passed < f:  # not enough copies: remove exactly that many files of the cell from the original training set, so that both sides stay equal
            edge_report.append(f"{cell}: the clean training set has only {passed} files, the original training set has {f}; removed {f - passed} files from the original training set to make them equal")
            t = file[(file.cell == cell) & (file.original_set == "train")]
            repeated = t[t.duplicated("sha256")].index
            full = list(rng.permutation(repeated)) + list(rng.permutation(t.index.difference(repeated)))
            dataset_orig += full[: f - passed]
    keep, dataset_orig = set(keep), set(dataset_orig)

    cols = ["archive_path", "sha256", "category", "label", "cluster", "cluster_name"]
    orig = file.assign(way="orig", subset=file.original_set)[lambda t: ~t.index.isin(dataset_orig)]
    clean = file.assign(way="clean", subset=file.clean_set)[lambda t: t.subset.isin(["val", "test"]) | t.index.isin(keep)]
    tables = pd.concat([orig, clean])[["way", "subset"] + cols].sort_values(["way", "subset", "sha256", "archive_path"]).reset_index(drop=True)

    # diversity of the two training sets: report cells with too few clusters on the clean side
    n_clusters = tables[tables.subset == "train"].groupby(["way", "category", "label"]).cluster.nunique()
    for cell in sorted(K.index):
        a, b = (int(n_clusters.get((k, *cell.split("/")), 0)) for k in ("orig", "clean"))
        if b < 0.8 * a:
            edge_report.append(f"{cell}: the clean training set has {b} clusters, the original training set has {a}; the clean training images are less diverse in this group")
    if dataset:
        edge_report.append(f"{len(dataset):,} surplus images of {len(large):,} large clusters are not used in the clean split, so that they do not dominate training")

    # common test set: contents in the original test set AND in the clean test set
    aug = file[(file.original_set == "test") & (file.clean_set == "test")]
    num = aug.sha256.value_counts()
    aug = aug.drop_duplicates("sha256")[["sha256", "category", "label", "cluster", "cluster_name"]].copy()
    aug["n_original_test_files"] = aug.sha256.map(num)
    tg = tables[(tables.way == "orig") & (tables.subset == "train")]
    S, T, U = set(tg.sha256), set(tg.cluster_name), set(tg.cluster)
    aug["leakage_original_train"] = ["byte_identical" if s in S else "same_original" if t in T else "near_duplicate" if c in U else "without"
                             for s, t, c in zip(aug.sha256, aug.cluster_name, aug.cluster)]
    # one representative image per cluster: order by the hash of (seed + sha), independent of labels and predictions
    order = [hashlib.sha256(f"{SEED}{s}".encode()).hexdigest() for s in aug.sha256]
    aug = aug.assign(_t=order).sort_values("_t")
    aug["representative"] = ~aug.duplicated("cluster")
    return tables, aug.drop(columns="_t").sort_values("sha256").reset_index(drop=True), edge_report


def verify_split(tables, common, nd, pair, threshold):
    """Stops at once if there is a violation. Returns the list of checked statements."""
    ok = []

    def passed(condition, message):
        if not condition:
            raise AssertionError("FAILED: " + message)
        ok.append(message)

    s = tables[tables.way == "clean"]
    passed((s.groupby("cluster").subset.nunique() == 1).all(), "clean split: no cluster lies in two sets")
    passed((s.groupby("cluster_name").subset.nunique() == 1).all(), "clean split: no group of images from the same original lies in two sets")
    passed((s.groupby("sha256").subset.nunique() == 1).all(), "clean split: no byte-identical image lies in two sets")
    subset = s.drop_duplicates("sha256").set_index("sha256").subset
    c = pair[(pair.dp <= threshold[0]) & (pair.dd <= threshold[1])]
    a, b = nd.sha256.values[c.i.values], nd.sha256.values[c.j.values]
    ta, dev = subset.reindex(a).values, subset.reindex(b).values
    having = pd.notna(ta) & pd.notna(dev)
    passed((ta[having] == dev[having]).all(), f"clean split: no near-duplicate pair (pHash ≤ {threshold[0]}, dHash ≤ {threshold[1]}) lies in two sets")
    passed((tables.groupby("sha256").label.nunique() == 1).all(), "no image has two labels")
    passed(not tables.duplicated(["way", "archive_path"]).any(), "every file appears at most once in every split")
    d = lambda k: tables[(tables.way == k) & (tables.subset == "train")]
    g, h = d("orig"), d("clean")
    passed((g.groupby(["category", "label"]).size().sort_index().equals(h.groupby(["category", "label"]).size().sort_index())),
        f"both training sets have the same number of files in every group (kind, label): {len(g):,} files each")
    a, b = g.groupby(["category", "label"]).cluster.nunique(), h.groupby(["category", "label"]).cluster.nunique()
    passed((b.reindex(a.index).fillna(0) >= 0.5 * a).all(), "no group of the clean training set has fewer than half as many clusters as in the original training set")
    T = set(common.sha256)
    for k in ("orig", "clean"):
        b = tables[tables.way == k]
        passed(T <= set(b.sha256[b.subset == "test"]), f"the common test set lies entirely within the test set of the split {'original' if k == 'orig' else 'clean'}")
    passed(not set(common.cluster) & set(h.cluster), "no cluster of the common test set is in the clean training set")
    passed(not set(common.cluster) & set(s.cluster[s.subset == "val"]), "no cluster of the common test set is in the clean validation set")
    passed(common.representative.sum() == common.cluster.nunique(), "every cluster of the common test set has exactly one representative image")
    return ok


def size_table(tables):
    g = tables.groupby(["way", "subset"])
    r = pd.DataFrame({"n_files": g.size(), "n_contents": g.sha256.nunique(), "n_clusters": g.cluster.nunique(),
                      "fresh": g.label.apply(lambda x: (x == "Fresh").sum()), "rotten": g.label.apply(lambda x: (x == "Rotten").sum())})
    return r.reset_index()


def kind_table(tables):
    return tables.groupby(["category", "label", "way", "subset"]).agg(n_files=("sha256", "size"), n_contents=("sha256", "nunique"),
                                                          n_clusters=("cluster", "nunique")).reset_index()


# ---------- 6. Descriptive tables ----------
def by_pair_table(subset_sha):
    """sets_sha: dataset name -> Series of the SHA-256 of its files. Number of contents shared by every pair of datasets."""
    name, output = list(subset_sha), []
    for i, a in enumerate(name):
        for b in name[i:]:
            A, B = set(subset_sha[a]), set(subset_sha[b])
            c = A & B
            output.append({"dataset_a": a, "dataset_b": b, "content_a": len(A), "content_b": len(B), "common_content": len(c),
                       "percent_of_a": 100 * len(c) / max(len(A), 1), "percent_of_b": 100 * len(c) / max(len(B), 1)})
    return pd.DataFrame(output)


def subset_in_dataset(file):
    p = [x.lower() for x in file.split("/")[:-1]]
    return "train" if any(x in ("train", "training") for x in p) else "test" if "test" in p else ""


def leakage_within_dataset(digest):
    """Within the public dataset itself: how many test images have an identical copy or a version of the same original in the training set."""
    output = []
    for dataset, g in digest.assign(subset=digest.file.map(subset_in_dataset), key_name=digest.file.map(name_key), cls=[t.split("/")[-2].lower() if "/" in t else "" for t in digest.file]).groupby("dataset"):
        tr, te = g[g.subset == "train"], g[g.subset == "test"].drop_duplicates("sha256")
        if not len(tr) or not len(te):
            continue
        S = set(tr.sha256)
        K = {(l, k) for l, k in zip(tr.cls, tr.key_name) if k}
        a = te.sha256.isin(S)
        b = pd.Series([(l, k) in K for l, k in zip(te.cls, te.key_name)], index=te.index)
        output.append({"dataset": dataset, "test_content": len(te), "byte_identical_to_train": int(a.sum()), "same_original_as_train": int((b & ~a).sum()),
                   "percent_leakage": 100 * float((a | b).mean())})
    return pd.DataFrame(output)


def write(df, p):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)


def data_hash(tables, common):
    h = hashlib.sha256()
    for t in (tables, common):
        h.update(t.to_csv(index=False, lineterminator="\n").encode())
    return h.hexdigest()[:16]
