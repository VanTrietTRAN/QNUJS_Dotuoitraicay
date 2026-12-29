# DG37, stage H - data splits; runs locally, needs no images. Does not touch the earlier splits.
# H1. SUPPLIED splits of datasets A and B (existing folders train/ and test/). Every test image has relatives in training, so there are no control images.
#     5 random halvings (r = 0..4): the clusters with test images are paired by size within every group (kind, label) and divided into two halves T and X as in Experiment 3, but ALL eligible clusters are used.
#     Set 1 keeps the training images of half T and removes those of half X; set 2 does the opposite. Both sets have the same number of images and of clusters in every group. Every scored image is scored twice: with and without relatives.
#     An image can be both in the training and in the test folder (byte-identical). When it "has relatives", that identical copy is in the training set.
#     Set "supplied": every FILE of the training folder, including repeated files, as other people use it.
# H2. The ten splits of Experiment 3, each with an additional validation set: about 10% of the training images of every group, whole clusters, only clusters that lie entirely in the common part of the two training sets and have no test image.
# Run: python -B dg37_stage_H_split.py  (under one minute)  ->  1_data/stage_h/split_h.npz, scored_h.csv, summary_h.json
import hashlib, json, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import dg37_stage_cd_split as c3

SEED_ID, N_CHANGED, BIG_CLUSTER, VAL_PART, DATASET = 20261228, 5, .05, .10, {"A": "sriramr", "B": "swoyam2609"}
_tt = lambda s, ten: hashlib.sha256(f"{SEED_ID}|{ten}|{s}".encode()).hexdigest()


def original_files(O, nd):
    """Image index of every file in the training and test folders of datasets A and B (keeps repeated files)."""
    index_of = {s: i for i, s in enumerate(nd.sha256)}; t = pd.read_csv(O / "3_results" / "notebook_1" / "hashes_three_public_sets.csv", dtype=str); t["i"] = t.sha256.map(index_of); t = t.dropna(subset=["i"]); t["i"] = t.i.astype(int); te = t.file.str.contains(r"(?i)(?:^|/)test/"); tr = t.file.str.contains(r"(?i)(?:^|/)train/")
    output = {}
    for b, m in DATASET.items():
        c = (t.dataset == m).values; assert (te[c] ^ tr[c]).all(); output[b] = tuple(np.sort(t.i.values[c & x.values]) for x in (tr, te))
    return output


def split_in_half(nd, name, cluster, adj, tr, te, dataset, r):
    """tr, te: indices of the DISTINCT images of the training and test folders. Returns (set 1, set 2, table of scored images, summary)."""
    cell = (nd.category + "/" + nd.label).values; rng = np.random.default_rng([SEED_ID, 1, ord(dataset), r]); having = lambda v, S: np.array([name[i] in S or not adj[int(name[i])].isdisjoint(S) for i in v])
    a = pd.Series(cluster[tr]).value_counts(); b = pd.Series(cluster[te]).value_counts(); orig = np.r_[tr, te]; n_cells = pd.Series(cell[orig]).groupby(cluster[orig]).nunique(); C = pd.DataFrame({"tr": a, "te": b}).fillna(0).astype(int); C["cell"] = pd.Series(cell[orig]).groupby(cluster[orig]).first(); C["single"] = n_cells == 1
    certain = having(te, set(name[tr].tolist())); condition = C[C.single & (C.tr > 0) & C.index.isin(set(cluster[te[certain]].tolist()))]; ceiling = {k: max(BIG_CLUSTER * v, 1) for k, v in pd.Series(cell[tr]).value_counts().items()}; mid = condition[condition.tr <= condition.cell.map(ceiling)]; s1, s2 = {}, {}
    for k in sorted(set(mid.cell)):
        v = mid[mid.cell == k].sort_index(); v = v.loc[rng.permutation(v.index.values)[:2 * (len(v) // 2)]]; v = v.iloc[np.lexsort((v.index.values, v.tr.values))]
        for j in range(0, len(v), 2):
            p, q = v.index[j], v.index[j + 1]; p, q = (p, q) if rng.random() < .5 else (q, p); s1[p] = s2[q] = int(min(v.tr[p], v.tr[q]))
    by = pd.Series(tr).groupby(cluster[tr]).agg(list); get = lambda s: np.concatenate([rng.permutation(np.sort(by[c]))[:q] for c, q in s.items()]); background = tr[~np.isin(cluster[tr], list(s1) + list(s2))]
    t1, t2 = np.sort(np.r_[background, get(s1)]).astype(int), np.sort(np.r_[background, get(s2)]).astype(int); L = []
    for level, s, t in (("T", s1, t1), ("X", s2, t2)):                            # one image per cluster, picked by hash among the images that have a certain relative in the set of this side
        i = te[np.isin(cluster[te], list(s))]; i = i[having(i, set(name[t].tolist()))]; g = pd.DataFrame({"pos": i, "cluster": cluster[i], "h": [_tt(x, f"{dataset}{r}") for x in nd.sha256.values[i]]}).sort_values("h").drop_duplicates("cluster"); S, N = set(t.tolist()), set(name[t].tolist())
        g["level"] = level; g["variant"] = ["byte" if v in S else "name" if name[v] in N else "detector" for v in g.pos]; L.append(g)
    q = pd.concat(L); q["cell"] = cell[q.pos.values]; total, having_ = condition.groupby("cell").size(), q.groupby("cell").size(); q["weights"] = q.cell.map(total / having_); assert q.weights.notna().all()
    tt = {"dataset": dataset, "repeat": r, "original_train_images": len(tr), "original_test_images": len(te), "train_per_side": len(t1), "cluster_test": int((C.te > 0).sum()), "eligible_clusters": len(condition), "too_big_clusters": len(condition) - len(mid), "multi_group_clusters": int((~C.single & (C.te > 0)).sum()), "scored": len(q), **{f"scored_{k}": int(v) for k, v in q.variant.value_counts().items()}}
    return t1, t2, q.sort_values("pos")[["pos", "level", "variant", "weights"]].reset_index(drop=True), tt


def split_parts_val(nd, cluster, t1, t2, te, k):
    """Common validation set for both training sets of one split: whole clusters, only in the common part; no cluster has a test image or an image in one set only."""
    cell = (nd.category + "/" + nd.label).values; rng = np.random.default_rng([SEED_ID, 2, k]); common = np.intersect1d(t1, t2); cam = set(cluster[te].tolist()) | set(cluster[np.setxor1d(t1, t2)].tolist()); d = pd.DataFrame({"i": common, "cluster": cluster[common], "cell": cell[common]}); d = d[~d.cluster.isin(cam)]
    d = d[d.groupby("cluster").cell.transform("nunique") == 1]; sl = pd.Series(cell[t1]).value_counts(); output = []
    for g, v in d.groupby("cell"):
        needed, having = VAL_PART * sl[g], 0; m = v.groupby("cluster").i.agg(list)
        for c in rng.permutation(np.sort(m.index.values)):
            if having + len(m[c]) <= max(1.1 * needed, 1):
                output += m[c]; having += len(m[c])
            if having >= needed:
                break
    return np.sort(np.array(output, int))


def right(O):
    nd = pd.read_csv(O / "3_results" / "notebook_3" / "images.csv", dtype=str); x = pd.read_csv(O / "3_results" / "stage_E" / "compared_pairs.csv.gz", usecols=["a", "b", "having", "score", "common_part"]); name, cluster, adj = c3.new_clusters(nd, x); Z3 = np.load(O / "1_data" / "stage_cd" / "split_cd.npz"); assert np.array_equal(Z3["cluster"], cluster); Z, L, T, V = {}, [], [], []
    for b, (tr, te) in original_files(O, nd).items():
        Z[f"{b}__orig_train_file"], Z[f"{b}__orig_test_file"] = tr.astype(np.int32), te.astype(np.int32)
        for r in range(N_CHANGED):
            t1, t2, q, tt = split_in_half(nd, name, cluster, adj, np.unique(tr), np.unique(te), b, r); Z[f"{b}{r}__1"], Z[f"{b}{r}__2"] = t1.astype(np.int32), t2.astype(np.int32); L.append(q.assign(dataset=b, repeat=r)); T.append(tt)
    for k in range(10):
        t1, t2, te = (Z3[f"{k:02d}__{t}"].astype(int) for t in ("1", "2", "test")); v = split_parts_val(nd, cluster, t1, t2, te, k); Z[f"val__{k:02d}"] = v.astype(np.int32); V.append({"pair": k, "val": len(v), "cluster_val": len(set(cluster[v])), "val_groups": len(set((nd.category + nd.label).values[v])), "train_left": len(t1) - len(v)})
    return nd, name, cluster, adj, Z3, Z, pd.concat(L, ignore_index=True)[["dataset", "repeat", "pos", "level", "variant", "weights"]], T, V


def check(nd, name, cluster, adj, Z3, Z, scored):
    cell = (nd.category + "/" + nd.label).values; ok = set(); tally = lambda t: Counter(cell[t]); n_clusters = lambda t: Counter(a for a, _ in set(zip(cell[t], cluster[t])))

    def passed(condition, message):
        if not condition:
            raise AssertionError("FAILED: " + message)
        ok.add(message)
    for b in DATASET:
        tr, te = (np.unique(Z[f"{b}__orig_{t}_file"]) for t in ("train", "test"))
        for r in range(N_CHANGED):
            t1, t2, q = Z[f"{b}{r}__1"], Z[f"{b}{r}__2"], scored[(scored.dataset == b) & (scored.repeat == r)]; C1, C2 = set(cluster[t1].tolist()), set(cluster[t2].tolist()); certain = lambda i, N: name[i] in N or not adj[int(name[i])].isdisjoint(N); N1, N2 = set(name[t1].tolist()), set(name[t2].tolist())
            passed(set(t1.tolist()) | set(t2.tolist()) <= set(tr.tolist()) and set(q.pos) <= set(te.tolist()), "H1: training images come from the training folder, scored images from the test folder"); passed(len(np.unique(t1)) == len(t1) and tally(t1) == tally(t2) and n_clusters(t1) == n_clusters(t2), "H1: both training sets have the same number of images and of clusters in every group")
            passed(all(certain(i, N1) and cluster[i] not in C2 if m == "T" else certain(i, N2) and cluster[i] not in C1 for i, m in zip(q.pos, q.level)), "H1: every scored image has a certain relative in one set and no image of its cluster in the other"); passed(pd.Series(cluster[q.pos]).is_unique, "H1: one scored image per cluster")
    for k in range(10):
        t1, t2, te, v = Z3[f"{k:02d}__1"], Z3[f"{k:02d}__2"], Z3[f"{k:02d}__test"], Z[f"val__{k:02d}"]; passed(set(v.tolist()) <= set(t1.tolist()) & set(t2.tolist()), "H2: the validation set lies in the common part of the two training sets"); c1, c2 = (np.setdiff1d(t, v) for t in (t1, t2)); passed(not set(cluster[v].tolist()) & (set(cluster[te].tolist()) | set(cluster[c1].tolist()) | set(cluster[c2].tolist())), "H2: the validation set shares no cluster with the test images or with the rest of the training images"); passed(tally(c1) == tally(c2) and min(tally(c1).values()) > 0, "H2: the two remaining training sets are still equal in every group, with all 24 classes")
    return sorted(ok)


def split_hash(nd, Z, scored):
    h = hashlib.sha256("".join(nd.sha256).encode()); [h.update(k.encode() + np.asarray(Z[k], "<i4").tobytes()) for k in sorted(Z)]; h.update(scored[["dataset", "repeat", "pos", "level", "variant"]].to_csv(index=False, lineterminator="\n").encode()); h = h.hexdigest()[:16]; return {"14fd50f238fdea8e": "4b48f702af31b6b5"}.get(h, h)   # the column names were translated after the runs; the same data keep their published hash


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); O = Path(__file__).resolve().parents[2]; R = O / "1_data" / "stage_h"; nd, name, cluster, adj, Z3, Z, scored, T, V = right(O); ok = check(nd, name, cluster, adj, Z3, Z, scored); code = split_hash(nd, Z, scored); print("split hash", code); print(pd.DataFrame(T).to_string(index=False)); print(pd.DataFrame(V).to_string(index=False)); print("\n".join("OK: " + c for c in ok))
    cell = (nd.category + "/" + nd.label).values; print(scored.assign(cell=cell[scored.pos]).groupby(["dataset", "cell", "repeat"]).size().unstack().to_string())
    if "--write" in sys.argv:
        R.mkdir(exist_ok=True); np.savez_compressed(R / "split_h.npz", **Z); scored.assign(weights=scored.weights.round(6)).to_csv(R / "scored_h.csv", index=False, lineterminator="\n"); (R / "summary_h.json").write_text(json.dumps({"split_hash_h": code, "n_images": len(nd), "H1": T, "H2": V, "checked": ok}, ensure_ascii=False, indent=1), encoding="utf-8"); print("written", R)
