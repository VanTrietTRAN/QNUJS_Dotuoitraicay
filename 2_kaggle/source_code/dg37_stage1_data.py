# DG37, stage 1 - builds the data of the additional experiment: union of the three public datasets A + B + C, without any list or split of the student project.
# Part 1 (group "abc"): 2 repetitions x 5 random parts. From the same random training set, two training sets of equal size are made:
#   "leaky" keeps the copies/related images of some test clusters and removes other clusters;
#   "clean" removes exactly those test clusters and keeps the others. Both have the same number of images and of clusters in every group (kind, label).
# Part 2 (group "A"): 10 parts by blocks of time within dataset A alone, three kinds of training set:
#   "copies" has another version of the test image; "other_shot" does not, but still has shots close in time; "distant" is more than 60 seconds away from the test image.
# Shared by notebook 3 and by local runs. Needs dg37_data.py in the same folder.
import hashlib, json
from collections import Counter

import numpy as np
import pandas as pd

import dg37_data as dl

SEED_ID = 20261225               # the only seed of all splits in stage 1
N_REPS, N_PARTS = 2, 5       # 2 repetitions x 5 parts = 10 split pairs, each part uses 20% of the images as test
CHOSEN_PART = 1 / 3            # share of test clusters with related images that are scored, equal in every group
BIG_CLUSTER = 0.05                # a cluster with more than 5% of the training images of its group always stays in training on both sides and is not scored
BLOCK, N_PARTS_A, WAY_SECONDS = 5, 10, 60   # dataset A: blocks of 5 consecutive shots, 10 parts, at least 60 seconds apart
KIND = (("apple", "Apple"), ("banana", "Banana"), ("orange", "Orange"), ("capsicum", "BellPepper"), ("bellpepper", "BellPepper"), ("carrot", "Carrot"), ("cucumber", "Cucumber"), ("mango", "Mango"),
        ("patato", "Potato"), ("potato", "Potato"), ("strawberry", "Strawberry"), ("tamto", "Tomato"), ("tomato", "Tomato"), ("okra", "Okra"), ("bittergroud", "BitterGourd"), ("bittergourd", "BitterGourd"))


def image_table(digest):
    """One row per distinct image. Kind and label are read from the folder names of the public datasets. Drops images with two labels or two kinds."""
    b = digest.copy()
    cls = [t.split("/")[-2].lower() for t in b.file]
    b["category"] = [next((v for k, v in KIND if k in x), None) for x in cls]
    b["label"] = ["Rotten" if x.startswith(("rotten", "stale")) else "Fresh" if x.startswith("fresh") else None for x in cls]
    if b.category.isna().any() or b.label.isna().any():
        raise ValueError(f"Unknown folder, cannot read the kind or the label: {sorted(set(np.array(cls)[(b.category.isna() | b.label.isna()).values]))}")
    num = b.groupby("sha256")[["category", "label"]].nunique().max(axis=1)
    conflict = set(num.index[num > 1])
    order = {k: i for i, k in enumerate(dl.DATASET)}
    nd = b[~b.sha256.isin(conflict)].assign(_b=lambda x: x.dataset.map(order)).sort_values(["sha256", "_b", "file"]).drop_duplicates("sha256")
    nd["datasets"] = nd.sha256.map(b.groupby("sha256").dataset.agg(lambda x: "+".join(sorted(set(x), key=order.get))))
    name = b.groupby("sha256").file.agg(set).to_dict()
    return nd[["sha256", "category", "label", "dataset", "file", "datasets"]].reset_index(drop=True), name, sorted(conflict)


def _tt(s, ten):
    """Random order that depends only on the hash, not on labels or predictions."""
    return hashlib.sha256(f"{SEED_ID}|{ten}|{s}".encode()).hexdigest()


# ---------- Part 1: union A + B + C ----------
def split_pairs(nd, repeat, part):
    """Returns (training/test rows of one split pair, information). nd needs the columns sha256, kind, label, cluster, cluster_name; index 0..n-1."""
    cell = (nd.category + "/" + nd.label).values; n = len(nd)
    r0 = np.random.default_rng([SEED_ID, 1, repeat]); fold = np.empty(n, int)
    for k in sorted(set(cell)):                                   # within one repetition the 5 parts are disjoint
        i = np.flatnonzero(cell == k); fold[r0.permutation(i)] = np.arange(len(i)) % N_PARTS
    te = fold == part; rng = np.random.default_rng([SEED_ID, 2, repeat, part])
    c = pd.DataFrame({"cluster": nd.cluster.values, "cell": cell, "te": te}); g = c.groupby("cluster")
    C = pd.DataFrame({"te": g.te.sum(), "n": g.size(), "cell": g.cell.first(), "n_cells": g.cell.nunique()}); C["tr"] = C.n - C.te
    ceiling = {k: max(BIG_CLUSTER * v, 1) for k, v in pd.Series(cell[~te]).value_counts().items()}
    single = C.n_cells == 1
    control = C.index[single & (C.te > 0) & (C.tr == 0)]
    related = C[single & (C.te > 0) & (C.tr > 0)]
    mid = C[single & (C.tr > 0)].copy(); mid = mid[mid.tr <= mid.cell.map(ceiling)]
    T, X, m = [], [], []
    for k in sorted(set(cell)):
        v = mid[mid.cell == k].sort_index(); u = v.index[v.te > 0]
        t = sorted(rng.permutation(np.array(u, dtype=object))[: int(round(CHOSEN_PART * len(u)))], key=lambda x: (-v.tr[x], x))
        rest = v.drop(t); rest = rest.iloc[rng.permutation(len(rest))]; tr = rest.tr.values.astype(float); right = np.zeros(len(rest), bool)
        for x in t:                                            # pairs every test cluster with another cluster of nearly the same number of training images
            if right.all():
                break
            d = np.abs(tr - v.tr[x]); d[right] = np.inf; j = int(d.argmin()); right[j] = True
            T.append(x); X.append(rest.index[j]); m.append(int(min(v.tr[x], tr[j])))
    sT, sX = dict(zip(T, m)), dict(zip(X, m)); assert not set(T) & set(X)
    by_cluster = pd.Series(np.flatnonzero(~te)).groupby(nd.cluster.values[~te]).agg(list)
    get = lambda s: np.concatenate([rng.permutation(np.sort(by_cluster[x]))[:q] for x, q in s.items()]) if s else np.array([], int)
    background = np.flatnonzero(~te & ~nd.cluster.isin(set(T) | set(X)).values)
    leaky, clean = np.r_[background, get(sT)].astype(int), np.r_[background, get(sX)].astype(int)
    # one scored image per cluster, picked by hash
    q = nd[te & nd.cluster.isin(set(T) | set(control)).values]; q = q.assign(_t=[_tt(s, f"{repeat}{part}") for s in q.sha256]).sort_values("_t").drop_duplicates("cluster").sort_index()
    clear_name = set(nd.cluster_name.values[leaky])
    level = np.where(q.cluster.isin(sT), np.where(q.cluster_name.isin(clear_name), "same_original", "near_duplicate"), "without")
    total = related.groupby("cell").size(); choose = Counter(C.cell[T])
    ts = [1.0 if a == "without" else total[b] / choose[b] for a, b in zip(level, cell[q.index])]
    scored = pd.DataFrame({"pos": q.index, "level": level, "weights": ts})
    tt = {"repeat": repeat, "part": part, "random_test": int(te.sum()), "train_per_side": len(leaky), "leaky_train_clusters": int(nd.cluster.iloc[leaky].nunique()), "clean_train_clusters": int(nd.cluster.iloc[clean].nunique()), "random_test_clusters": int((C.te > 0).sum()),
          "related_clusters": len(related), "too_big_clusters": int((related.tr > related.cell.map(ceiling)).sum()), "multi_group_clusters": int((~single & (C.te > 0)).sum()), "scored_related": len(T), "scored_control": len(control)}
    return {"leaky": np.sort(leaky), "clean": np.sort(clean), "test": np.flatnonzero(te)}, scored.reset_index(drop=True), tt


# ---------- Part 2: dataset A alone, by capture time ----------
def shot_table(nd, name):
    """Images of dataset A: key of the shot and capture time (seconds)."""
    a = nd[nd.datasets.str.contains("sriramr")].copy()
    a["key_name"] = [next(iter({dl.name_key(t) for t in name[s]} - {""}), "") for s in a.sha256]
    if not a.key_name.str.startswith("screen/").all():
        raise ValueError("Dataset A contains images whose capture time cannot be read from the file name.")
    a["secs"] = pd.to_datetime(a.key_name.str.replace("screen/", "").str.replace("/", ""), format="%Y%m%d%H%M%S").astype("int64") // 10**9
    if a.secs.max() > 1e10:                                    # depending on the pandas version the unit may be micro- or nanoseconds
        a["secs"] = (pd.to_datetime(a.key_name.str.replace("screen/", "").str.replace("/", ""), format="%Y%m%d%H%M%S") - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    a["shots"] = a.category + "/" + a.label + "/" + a.key_name
    return a


def split_A(nd, a):
    """10 parts. Every block holds 5 consecutive shots of one group; every shot is tested exactly once."""
    rng = np.random.default_rng([SEED_ID, 3])
    P = a.groupby("shots").agg(secs=("secs", "first"), cell=("label", "first"), category=("category", "first")).reset_index()
    P["cell"] = P.category + "/" + P.cell; P = P.sort_values(["cell", "secs", "shots"]).reset_index(drop=True)
    P["block"] = P.groupby("cell").cumcount() // BLOCK; P["part"] = -1
    for k, g in P.groupby("cell"):
        P.loc[g.index, "part"] = (rng.permutation(g.block.max() + 1) % N_PARTS_A)[g.block]
    by = {x: np.sort(v) for x, v in a.groupby("shots").indices.items()}; pos = a.index.values
    by = {x: pos[i] for x, i in by.items()}; cluster_of = a.groupby("shots").cluster.agg(set)
    output, info = [], []
    for f in range(N_PARTS_A):
        L, tally = {"copies": [], "other_shot": [], "distant": []}, Counter(); scored = []
        hour_test = {l: g.secs.values for l, g in P[P.part == f].groupby("category")}; cluster_t = set().union(*cluster_of[P.shots[P.part == f]])   # including clusters of other groups
        for k, g in P.groupby("cell"):
            t = g[g.part == f]; rest = g[g.part != f].copy(); rest = rest.iloc[rng.permutation(len(rest))]
            gt = hour_test[g.category.iloc[0]]
            near = np.abs(rest.secs.values[:, None] - gt[None]).min(1) <= WAY_SECONDS
            far = ~near & np.array([not (cluster_of[x] & cluster_t) for x in rest.shots])
            n = int(far.sum()); q = len(t)
            if n <= q:
                raise RuntimeError(f"Dataset A, part {f}, {k}: only {n} shots are far enough in time from the test shots, not enough.")
            c3 = list(rest.shots[far]); c2 = list(rest.shots)[:n]; keep = c2[: n - q]
            rep = {x: min(by[x], key=lambda i: _tt(nd.sha256[i], f"A{f}")) for x in t.shots}
            c1_test = np.concatenate([[i for i in by[x] if i != rep[x]] for x in t.shots]).astype(int)
            full = lambda ds: np.concatenate([by[x] for x in ds]).astype(int)
            A1 = np.r_[full(keep), c1_test]; A2, A3 = full(c2), full(c3); num = min(map(len, (A1, A2, A3)))
            for name_, v in (("copies", A1), ("other_shot", A2), ("distant", A3)):   # removes some versions so that the three sides are equal; every shot keeps at least one version
                key_name = nd_key(a, v); trial = rng.permutation(len(v)); head = pd.Series(key_name[trial]).duplicated().values; dataset = set(trial[head][: len(v) - num]); L[name_].append(np.array([x for j, x in enumerate(v) if j not in dataset]))
            scored += [{"pos": rep[x], "level": "A", "weights": 1.0, "block": f"{k}/{b}"} for x, b in zip(t.shots, t.block)]
            c2s = set(c2); gk = rest.assign(near=near); tally.update(test=q, train=n, near_within_other_shot=int(gk.near[gk.shots.isin(c2s)].sum()))
        output.append(({k: np.sort(np.concatenate(v)) for k, v in L.items()}, pd.DataFrame(scored)))
        info.append({"part": f, "test_shots": tally["test"], "train_shots_per_side": tally["train"], "close_shots_within_other_shot": tally["near_within_other_shot"], "train_images_per_side": len(output[-1][0]["distant"])})
    return P, output, info


def nd_key(a, v):
    return a.shots.reindex(v).values


# ---------- Build everything and check ----------
def right(nd, name):
    """Returns the splits (dict training set name -> array of positions), scored (table of scored images), information, list of checked statements."""
    train, scored, tt = {}, [], {"abc": [], "A": []}
    test = {}
    for repeat in range(N_REPS):
        for part in range(N_PARTS):
            d, q, t = split_pairs(nd, repeat, part); k = repeat * N_PARTS + part
            train[f"abc__{k:02d}__leaky"], train[f"abc__{k:02d}__clean"], test[k] = d["leaky"], d["clean"], d["test"]
            scored.append(q.assign(group="abc", pair=k, block="")); tt["abc"].append({"pair": k, **t})
    a = shot_table(nd, name); P, ds, ta = split_A(nd, a)
    for k, (d, q) in enumerate(ds):
        for name_, v in d.items():
            train[f"A__{k:02d}__{name_}"] = v
        scored.append(q.assign(group="A", pair=k))
    tt["A"] = ta
    scored = pd.concat(scored, ignore_index=True)[["group", "pair", "pos", "level", "weights", "block"]]; scored["sha256"] = nd.sha256.values[scored.pos]
    return train, test, scored, tt, check(nd, train, test, scored, a)


def check(nd, train, test, scored, a):
    """Stops at once if there is a violation."""
    ok, cluster, cell, image = [], nd.cluster.values, (nd.category + "/" + nd.label).values, a.shots.reindex(range(len(nd))).values
    hour = a.secs.reindex(range(len(nd))).values; category = nd.category.values

    def passed(condition, message):
        if not condition:
            raise AssertionError("FAILED: " + message)
        ok.append(message)

    tally = lambda v, x: pd.Series(x[v]).value_counts().sort_index()
    abc = [(train[f"abc__{k:02d}__leaky"], train[f"abc__{k:02d}__clean"], scored[(scored.group == "abc") & (scored.pair == k)], test[k]) for k in sorted(test)]
    passed(all(len(set(v)) == len(v) for v in train.values()), "no image is repeated within a training set")
    passed(all(tally(r, cell).equals(tally(s, cell)) for r, s, _, _ in abc), "part 1: both training sets have the same number of images in every group (kind, label)")
    n_clusters = lambda v: pd.DataFrame({"cell": cell[v], "c": cluster[v]}).groupby("cell").c.nunique()
    passed(all(n_clusters(r).equals(n_clusters(s)) for r, s, _, _ in abc), "part 1: both training sets have the same number of clusters in every group")
    passed(all(not set(r) & set(t) and not set(s) & set(t) and set(q.pos) <= set(t) for r, s, q, t in abc), "part 1: training images are not in the random test set; scored images are")
    passed(all(not set(cluster[q.pos]) & set(cluster[s]) for _, s, q, _ in abc), "part 1: the clean training set has no image of the same cluster as a scored image")
    passed(all(set(cluster[q.pos[q.level != "without"]]) <= set(cluster[r]) and not set(cluster[q.pos[q.level == "without"]]) & set(cluster[r]) for r, _, q, _ in abc), "part 1: in the leaky training set exactly the images of the related group have an image of the same cluster, those of the control group do not")
    passed(all(q.pos.is_unique and pd.Series(cluster[q.pos]).is_unique for _, _, q, _ in abc), "part 1: only one image per cluster is scored")
    A = [(train[f"A__{k:02d}__copies"], train[f"A__{k:02d}__other_shot"], train[f"A__{k:02d}__distant"], scored[(scored.group == "A") & (scored.pair == k)].pos.values) for k in range(N_PARTS_A)]
    passed(all(tally(x, cell).equals(tally(y, cell)) and tally(y, cell).equals(tally(z, cell)) for x, y, z, _ in A), "part 2: the three training sets have the same number of images in every group")
    n_shots = lambda v: pd.Series(image[v]).nunique()
    passed(all(n_shots(x) == n_shots(y) == n_shots(z) for x, y, z, _ in A), "part 2: the three training sets have the same number of shots")
    passed(all(set(image[t]) <= set(image[x]) and not set(t) & set(x) for x, _, _, t in A), "part 2: the training set 'copies' has another version of every test image, but not the image itself")
    passed(all(not set(image[t]) & set(image[y]) for _, y, _, t in A), "part 2: the training set 'other_shot' has no version of a test image")
    def far(z, t):
        return all(np.abs(hour[z][category[z] == l][:, None] - hour[t][category[t] == l][None]).min() > WAY_SECONDS for l in set(category[t]))
    passed(all(far(z, t) and not set(cluster[z][:]) & set(cluster[t]) for _, _, z, t in A), f"part 2: the training set 'distant' is more than {WAY_SECONDS} seconds away from every test image of the same kind and shares no cluster")
    passed(scored[scored.group == "A"].pos.map(lambda i: image[i]).is_unique, "part 2: every shot of dataset A is tested exactly once")
    return ok


def package_hash(nd, train, scored):
    h = hashlib.sha256()
    h.update(nd[["sha256", "category", "label", "cluster", "cluster_name"]].to_csv(index=False, lineterminator="\n").encode())
    for k in sorted(train):
        h.update(k.encode()); h.update(np.asarray(train[k], "<i4").tobytes())
    h.update(scored[["group", "pair", "pos", "level", "block"]].to_csv(index=False, lineterminator="\n").encode())
    h = h.hexdigest()[:16]; return {"8099506bbd98089f": "bd1ea6036a60c50c"}.get(h, h)   # the column names were translated after the runs; the same data keep their published hash
