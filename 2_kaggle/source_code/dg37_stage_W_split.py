# DG37, stage W - data splits for the two independent datasets F and S. Runs without images. All rules are those of the main experiment (dg37_stage_cd_split.py, used unchanged):
# certain relatives = detector score of at least 0.80 within one kind of fruit, clusters = transitive union at 0.50, 2 repetitions x 5 parts, 2/3 of the eligible clusters in two halves T and X, clusters above 5% of their group are not scored.
# The one difference: these datasets have no name groups, so every image is its own group.
# Run: python -B dg37_stage_W_split.py <folder with the output of the data step> <output folder>
import hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

import dg37_stage_cd_split as sp

KINDS = {"F": ("Apple", "Banana", "Guava", "Lime", "Orange", "Pomegranate"), "S": ("Apple", "Banana", "Grape", "Guava", "Jujube", "Orange", "Pomegranate", "Strawberry")}


def class_label(nd):
    """2 x index of the kind within its dataset + (0 fresh/good, 1 rotten/bad)."""
    return np.array([2 * KINDS[d].index(c) + (l == "Rotten") for d, c, l in zip(nd.dataset, nd.category, nd.label)])


def one_dataset(nd, x, b):
    """nd: all images; x: all compared pairs (positions in nd). Returns the splits with positions in nd."""
    glob = np.flatnonzero(nd.dataset.values == b); local = np.full(len(nd), -1); local[glob] = np.arange(len(glob)); q = nd.iloc[glob].reset_index(drop=True).assign(cluster_name=[f"{i:06d}" for i in range(len(glob))])
    y = x[(x.b < len(nd))]; y = y[(local[y.a.values] >= 0) & (local[y.b.values] >= 0)].copy(); y["a"], y["b"] = local[y.a.values], local[y.b.values]; y["having"] = y.having & 1; name, cluster, adj = sp.new_clusters(q, y); Z, L, T = {}, [], []
    for r in range(sp.N_REPS):
        for p in range(sp.N_PARTS):
            k = r * sp.N_PARTS + p; t1, t2, te, s, tt = sp.one_pair(q, name, cluster, adj, r, p); Z[f"{k:02d}__1"], Z[f"{k:02d}__2"], Z[f"{k:02d}__test"] = (v.astype(np.int32) for v in (t1, t2, te)); L.append(s.assign(pair=k)); T.append({"dataset": b, **tt, "pair": k})
    s = pd.concat(L, ignore_index=True); ok, _ = sp.check(q, name, cluster, adj, y, Z, s); s["cluster"] = cluster[s.pos]; s["pos"] = glob[s.pos]; return {f"{b}__{k}": glob[v].astype(np.int32) for k, v in Z.items()}, s.assign(dataset=b)[["dataset", "pair", "pos", "cluster", "level", "weights"]], T, ok, cluster


def split_hash(nd, Z, s):
    h = hashlib.sha256("".join(nd.sha256).encode())
    for k in sorted(Z):
        h.update(k.encode()); h.update(np.asarray(Z[k], "<i4").tobytes())
    h.update(s.to_csv(index=False, lineterminator="\n").encode()); return h.hexdigest()[:16]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); A, O = Path(sys.argv[1]), Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True); nd = pd.read_csv(A / "images_W.csv", dtype=str); x = pd.read_csv(A / "compared_pairs_W.csv.gz"); Z, L, T, info, all_cluster = {}, [], [], {}, np.full(len(nd), -1)
    for b in "FS":
        z, s, t, ok, c = one_dataset(nd, x, b); Z.update(z); L.append(s); T += t; n = pd.Series(c).value_counts(); all_cluster[nd.dataset.values == b] = c; info[b] = {"images": int(n.sum()), "clusters": len(n), "largest_cluster": int(n.iloc[0]), "single_images": int((n == 1).sum())}
    s = pd.concat(L, ignore_index=True); s["weights"] = s.weights.round(6); code = split_hash(nd, Z, s); np.savez_compressed(O / "split_W.npz", cluster=all_cluster.astype(np.int32), **Z); s.to_csv(O / "scored_W.csv", index=False, lineterminator="\n")
    (O / "summary_W_split.json").write_text(json.dumps({"split_hash": code, "datasets": info, "pairs": T, "checked": ok}, indent=1)); print("split hash", code); print(json.dumps(info)); print(pd.DataFrame(T).drop(columns=["repeat", "part"]).to_string(index=False)); print("\n".join("OK: " + c for c in ok))
