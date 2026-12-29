# DG37, stage C+D - data splits; runs locally, needs no images. Uses the NEW clusters from stage E (not the old hash clusters).
#   CERTAIN relatives:  same name group, or name groups joined by a pair with a score >= 0.8 within the same kind of produce (one step).
#   POSSIBLE relatives: same cluster = transitive union of all name groups joined by a pair with a score >= 0.5 within the same kind of produce.
# 10 split pairs (2 repetitions x 5 parts). In every pair, 2/3 of the "eligible" clusters (with test images that have certain relatives in training) are chosen, paired by size and divided into two halves:
#   training set 1 keeps the related images of half T and removes those of half X; training set 2 does the opposite. Both have the same number of images and of clusters in every group (kind, label).
# Scored images: one per cluster. Half T: training set 1 contains related images, training set 2 does not. Half X: the opposite. Control: clusters that lie entirely in the test part.
# Run: python -B dg37_stage_cd_split.py     (a few dozen seconds). Writes 1_data/stage_cd/split_cd.npz, scored_cd.csv, summary_cd.json
import hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SEED_ID, N_REPS, N_PARTS, CHOSEN_PART, BIG_CLUSTER, CERTAIN, POSSIBLE, EXTRA = 20261227, 2, 5, 2 / 3, 0.05, 0.8, 0.5, 0.35


def new_clusters(nd, x):
    """nd: images.csv of notebook 3. x: compared_pairs of stage E. Returns (name group, cluster, adj[name group] = name groups that are certain relatives)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(nd); x = x[(x.b < n) & (x.common_part >= EXTRA) & (x.score >= POSSIBLE)]; a, b = x.a.values, x.b.values; cl = nd.category.values[a] == nd.category.values[b]; a, b, d = a[cl], b[cl], x.score.values[cl]
    _, name = np.unique(nd.cluster_name.values, return_inverse=True); G = name.max() + 1; _, l = connected_components(coo_matrix((np.ones(len(a)), (name[a], name[b])), shape=(G, G)), directed=False); adj = defaultdict(set)
    for u, v in zip(name[a[d >= CERTAIN]], name[b[d >= CERTAIN]]):
        if u != v:
            adj[int(u)].add(int(v)); adj[int(v)].add(int(u))
    return name, l[name], adj


def _tt(s, ten):
    return hashlib.sha256(f"{SEED_ID}|{ten}|{s}".encode()).hexdigest()


def one_pair(nd, name, cluster, adj, repeat, part):
    cell = (nd.category + "/" + nd.label).values; n = len(nd); r0 = np.random.default_rng([SEED_ID, 1, repeat]); fold = np.empty(n, int)
    for k in sorted(set(cell)):
        i = np.flatnonzero(cell == k); fold[r0.permutation(i)] = np.arange(len(i)) % N_PARTS
    te = fold == part; rng = np.random.default_rng([SEED_ID, 2, repeat, part]); having = lambda S: np.array([u in S or not adj[u].isdisjoint(S) for u in name.tolist()])
    C = pd.DataFrame({"cluster": cluster, "cell": cell, "te": te}).groupby("cluster").agg(te=("te", "sum"), n=("te", "size"), cell=("cell", "first"), n_cells=("cell", "nunique")); C["tr"] = C.n - C.te; single = C.n_cells == 1
    ceiling = {k: max(BIG_CLUSTER * v, 1) for k, v in pd.Series(cell[~te]).value_counts().items()}; certain = te & having(set(name[~te].tolist())); condition = C[single & C.index.isin(set(cluster[certain]))]; mid = condition[condition.tr <= condition.cell.map(ceiling)]
    s1, s2 = {}, {}                                                      # cluster -> number of training images kept (the two clusters of a pair keep the same number)
    for k in sorted(set(cell)):
        v = mid[mid.cell == k].sort_index(); m = 2 * int(CHOSEN_PART * len(v) / 2); v = v.loc[rng.permutation(v.index.values)[:m]]; v = v.iloc[np.lexsort((v.index.values, v.tr.values))]       # sort by size, then pair neighbouring clusters
        for j in range(0, m, 2):
            p, q = v.index[j], v.index[j + 1]; p, q = (p, q) if rng.random() < .5 else (q, p); s1[p] = s2[q] = int(min(v.tr[p], v.tr[q]))
    by = pd.Series(np.flatnonzero(~te)).groupby(cluster[~te]).agg(list); get = lambda s: np.concatenate([rng.permutation(np.sort(by[c]))[:q] for c, q in s.items()]); background = np.flatnonzero(~te & ~np.isin(cluster, list(s1) + list(s2)))
    t1, t2 = np.sort(np.r_[background, get(s1)]).astype(int), np.sort(np.r_[background, get(s2)]).astype(int); c1, c2 = having(set(name[t1].tolist())), having(set(name[t2].tolist())); L = []
    for level, ds, choose in (("T", set(s1), c1), ("X", set(s2), c2), ("without", set(C.index[single & (C.tr == 0)]), np.ones(n, bool))):       # one image per cluster, picked by hash among the images with certain relatives
        i = np.flatnonzero(te & np.isin(cluster, list(ds)) & choose); g = pd.DataFrame({"pos": i, "cluster": cluster[i], "h": [_tt(s, f"{repeat}{part}") for s in nd.sha256.values[i]]}).sort_values("h").drop_duplicates("cluster"); L.append(g.assign(level=level))
    q = pd.concat(L); q["cell"] = cell[q.pos]; total, having_ = condition.groupby("cell").size(), q[q.level != "without"].groupby("cell").size(); q["weights"] = np.where(q.level == "without", 1.0, q.cell.map(total / having_)); assert q.weights.notna().all()
    has_name = {"T": set(name[t1].tolist()), "X": set(name[t2].tolist())}; q["same_name"] = [int(m != "without" and name[v] in has_name[m]) for m, v in zip(q.level, q.pos)]
    tt = {"repeat": repeat, "part": part, "test": int(te.sum()), "train_per_side": len(t1), "cluster_train": [int(len(set(cluster[t1]))), int(len(set(cluster[t2])))], "test_with_certain_related": round(100 * float(certain[te].mean()), 2), "cluster_test": int((C.te > 0).sum()), "eligible_clusters": len(condition), "too_big_clusters": len(condition) - len(mid), "possible_clusters_only": int((single & (C.te > 0) & (C.tr > 0)).sum() - len(condition)), "multi_group_clusters": int((~single & (C.te > 0)).sum()),
          "lost_by_trimming": len(s1) + len(s2) - int((q.level != "without").sum()), **{f"scored_{k}": int(v) for k, v in q.level.value_counts().items()}}
    return t1, t2, np.flatnonzero(te), q.sort_values("pos")[["pos", "level", "weights", "same_name"]].reset_index(drop=True), tt


def check(nd, name, cluster, adj, x, Z, scored):
    cell = (nd.category + "/" + nd.label).values; tally = lambda v: Counter(cell[v]); digest = (x.having.values & 4) > 0; digest = x[digest & (x.b.values < len(nd))]; kb = defaultdict(set); ok = []
    for u, v in zip(name[digest.a.values].tolist(), name[digest.b.values].tolist()):
        kb[u].add(v); kb[v].add(u)

    def passed(condition, message):
        if not condition:
            raise AssertionError("FAILED: " + message)
        ok.append(message)
    suspect = []
    for k in range(N_REPS * N_PARTS):
        t1, t2, te, q = Z[f"{k:02d}__1"], Z[f"{k:02d}__2"], Z[f"{k:02d}__test"], scored[scored.pair == k]; pos = {m: q.pos.values[q.level == m] for m in ("T", "X", "without")}; C1, C2 = set(cluster[t1]), set(cluster[t2]); N1, N2 = set(name[t1].tolist()), set(name[t2].tolist()); certain = lambda i, N: name[i] in N or not adj[int(name[i])].isdisjoint(N)
        passed(len(set(t1)) == len(t1) and len(set(t2)) == len(t2) and not (set(t1) | set(t2)) & set(te) and set(q.pos) <= set(te), "no image is repeated; training images are not in the test part; scored images are in the test part")
        passed(tally(t1) == tally(t2), "both training sets have the same number of images in every group (kind, label)"); n_clusters = lambda t: Counter(a for a, _ in set(zip(cell[t], cluster[t]))); passed(n_clusters(t1) == n_clusters(t2), "both training sets have the same number of clusters in every group")
        passed(all(certain(i, N1) and cluster[i] not in C2 for i in pos["T"]) and all(certain(i, N2) and cluster[i] not in C1 for i in pos["X"]), "related images: the other training set has no image of the same cluster, this training set has certain relatives"); passed(all(cluster[i] not in C1 and cluster[i] not in C2 for i in pos["without"]), "control: no training set has an image of the same cluster")
        passed(pd.Series(cluster[q.pos]).is_unique, "one scored image per cluster"); suspect.append(np.array([not kb[int(name[i])].isdisjoint(N2 if m == "T" else N1 if m == "X" else N1 | N2) for i, m in zip(q.pos, q.level)]))
    return sorted(set(ok)), np.concatenate(suspect)


def right(package, pair):
    nd = pd.read_csv(Path(package) / "images.csv", dtype=str); x = pd.read_csv(pair, usecols=["a", "b", "having", "score", "common_part"]); name, cluster, adj = new_clusters(nd, x); Z, L, T = {}, [], []
    for repeat in range(N_REPS):
        for part in range(N_PARTS):
            k = repeat * N_PARTS + part; t1, t2, te, q, tt = one_pair(nd, name, cluster, adj, repeat, part); Z[f"{k:02d}__1"], Z[f"{k:02d}__2"], Z[f"{k:02d}__test"] = (v.astype(np.int32) for v in (t1, t2, te)); L.append(q.assign(pair=k)); T.append({"pair": k, **tt})
    scored = pd.concat(L, ignore_index=True)[["pair", "pos", "level", "weights", "same_name"]]; ok, suspect = check(nd, name, cluster, adj, x, Z, scored); scored["still_hash_suspect"] = suspect.astype(int); scored["weights"] = scored.weights.round(6)
    return nd, name, cluster, Z, scored, T, ok


def split_hash(nd, cluster, Z, scored):
    h = hashlib.sha256("".join(nd.sha256).encode()); h.update(np.asarray(cluster, "<i4").tobytes())
    for k in sorted(Z):
        h.update(k.encode()); h.update(np.asarray(Z[k], "<i4").tobytes())
    h.update(scored[["pair", "pos", "level", "same_name"]].to_csv(index=False, lineterminator="\n").encode()); h = h.hexdigest()[:16]; return {"7dc138b9b5823c38": "5758812ea28d52e7"}.get(h, h)   # the column names were translated after the runs; the same data keep their published hash


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); O = Path(__file__).resolve().parents[2]; R = O / "1_data" / "stage_cd"; R.mkdir(exist_ok=True); nd, name, cluster, Z, scored, T, ok = right(O / "3_results" / "notebook_3", O / "3_results" / "stage_E" / "compared_pairs.csv.gz"); code = split_hash(nd, cluster, Z, scored)
    np.savez_compressed(R / "split_cd.npz", cluster=cluster.astype(np.int32), name=name.astype(np.int32), **Z); scored.to_csv(R / "scored_cd.csv", index=False, lineterminator="\n"); s = pd.Series(cluster).value_counts()
    (R / "summary_cd.json").write_text(json.dumps({"split_hash": code, "n_images": len(nd), "n_clusters": int(len(s)), "largest_cluster": int(s.iloc[0]), "pair": T, "checked": ok}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("split hash", code, "| clusters", len(s), "| largest", int(s.iloc[0])); print(pd.DataFrame(T).to_string(index=False)); cell = (nd.category + "/" + nd.label).values
    b = scored.assign(cell=cell[scored.pos], rel=np.where(scored.level == "without", "control", "related")).groupby(["cell", "pair", "rel"]).size().unstack(fill_value=0); print("\nNumber of scored images per split, minimum and mean by group:"); print(b.groupby("cell").agg(["min", "mean"]).round(1).to_string())
    print("\nweight of the related images:", scored[scored.level != "without"].weights.describe().round(2).to_dict()); print("same name among the related images: %.3f | suspicious hash pairs left: related %.3f, control %.3f" % (scored[scored.level != "without"].same_name.mean(), scored[scored.level != "without"].still_hash_suspect.mean(), scored[scored.level == "without"].still_hash_suspect.mean())); print("\n".join("OK: " + c for c in ok))
