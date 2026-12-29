# DG37, stage F - draws the lists to be uploaded to Kaggle in advance; runs locally, needs no images. Follows 1_data/PLAN_STAGE_F.md.
#   state (10 x images): 0 not used, 1 training 1 only, 2 training 2 only, 3 both training sets, 4 test but not scored, 5/6/7 scored test images (T / X / control) of experiment 3
#   pairs: pairs of different name groups with a stage E score of at least 0.5, and a random sample of pairs with lower scores;  samples: 6 groups x 8 image pairs for illustration, only images outside dataset A
# Run: python -B dg37_stage_F_data.py  ->  1_data/stage_f/stage_f.npz, summary_stage_f.json, image_sample.csv
import hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8"); SEED_ID = 20261228; O = Path(__file__).resolve().parents[2]; R = O / "3_results"; L = O / "1_data"; OUT = L / "stage_f"; OUT.mkdir(exist_ok=True); EXTRA, N_SAMPLES = .35, 8
nd = pd.read_csv(R / "notebook_3" / "images.csv", dtype=str); n = len(nd); Z = np.load(L / "stage_cd" / "split_cd.npz"); ch = pd.read_csv(L / "stage_cd" / "scored_cd.csv"); S = np.zeros((10, n), np.uint8)
for k in range(10):
    S[k, Z[f"{k:02d}__1"]] |= 1; S[k, Z[f"{k:02d}__2"]] |= 2; S[k, Z[f"{k:02d}__test"]] = 4; g = ch[ch.pair == k]; assert (S[k, g.pos] == 4).all(); S[k, g.pos] = g.level.map({"T": 5, "X": 6, "without": 7}).values
x = pd.read_csv(R / "stage_E" / "compared_pairs.csv.gz"); x = x[(x.b < n)]; name, category, label = nd.cluster_name.values, nd.category.values, nd.label.values; a, b = x.a.values, x.b.values; d = np.where(x.common_part.values >= EXTRA, x.score.values, 0.0); other = name[a] != name[b]; r = np.random.default_rng([SEED_ID, 1]); choose = [np.flatnonzero(other & (d >= .5))]
for lo, hi, m in ((.3, .5, 5000), (-9, .3, 10000)):
    i = np.flatnonzero(other & (d >= lo) & (d < hi) & (category[a] == category[b])); choose.append(np.sort(r.choice(i, m, replace=False)))
i = np.concatenate(choose); c = pd.DataFrame({"a": a[i], "b": b[i], "d": np.rint(d[i] * 10000).astype(int)}).drop_duplicates(["a", "b"]).sort_values(["a", "b"]).reset_index(drop=True); assert (c.a < c.b).all()

# ---------- image pairs for illustration: drawn with a fixed seed before anyone looked at the images ----------
outside = ~nd.datasets.str.contains("sriramr").values; w = pd.DataFrame({"a": a, "b": b, "d": d, "digest": (x.having.values & 4) > 0, "other": other, "cl": category[a] == category[b], "cn": label[a] == label[b]})[outside[a] & outside[b]]; file = nd.file.str.split("/").str[-1]; U = {}
g = nd[outside].assign(i=np.flatnonzero(outside)); v = [(p.i.values[s], p.i.values[t]) for _, p in g.groupby("cluster_name") if len(p) > 1 for s in range(len(p)) for t in range(s + 1, len(p))]; U["1_same_original"] = pd.DataFrame(v, columns=["a", "b"])
U["2_hash_and_detector"] = w[w.other & w.cl & w.digest & (w.d >= .92)]; U["3_missed_by_hash"] = w[w.other & w.cl & ~w.digest & (w.d >= .92)]
t = pd.to_datetime(file.str.extract(r"IMG_(\d{8}_\d{6})")[0], format="%Y%m%d_%H%M%S", errors="coerce"); q = nd.assign(i=np.arange(n), t=t)[outside & t.notna().values].sort_values(["category", "label", "t", "sha256"]); y = q[["i", "category", "label", "t", "cluster_name"]].reset_index(drop=True); z = y.shift(-1); m = (y.category == z.category) & (y.label == z.label) & (y.cluster_name != z.cluster_name) & ((z.t - y.t).dt.total_seconds().between(1, 10))
p = pd.DataFrame({"a": np.minimum(y.i[m], z.i[m]).astype(int), "b": np.maximum(y.i[m], z.i[m]).astype(int)}); score = pd.Series(w.d.values, index=pd.MultiIndex.from_arrays([w.a, w.b])); p["d"] = score.reindex(pd.MultiIndex.from_arrays([p.a, p.b])).values; U["4_consecutive_shots"] = p[~(p.d >= .5)]
U["5_joined_wrongly_by_hash"] = w[w.digest & ~w.cl & (w.d < .3)]; U["6_suspect"] = w[w.other & w.cl & (w.d >= .5) & (w.d < .8)]; M = []
for j, (k, u) in enumerate(U.items()):
    u = u.sort_values(["a", "b"]).iloc[np.random.default_rng([SEED_ID, 2, j]).permutation(len(u))]; already = set(); num = 0
    for s, e in zip(u.a.values, u.b.values):
        if num < N_SAMPLES and name[s] not in already and name[e] not in already and nd.cluster[s] not in already and nd.cluster[e] not in already:
            already |= {name[s], name[e], nd.cluster[s], nd.cluster[e]}; num += 1; M.append((k, num, int(s), int(e)))
    print(k, "candidates", len(u), "| drawn", num); assert num == N_SAMPLES
M = pd.DataFrame(M, columns=["group", "number", "a", "b"]); assert outside[M.a].all() and outside[M.b].all(); D = {"state": S, "a": c.a.values.astype(np.uint16), "b": c.b.values.astype(np.uint16), "d": c.d.values.astype(np.uint16), "sample_a": M.a.values.astype(np.uint16), "sample_b": M.b.values.astype(np.uint16), "group_sample": np.array([int(v[0]) for v in M.group], np.uint8)}
h = hashlib.sha256("".join(nd.sha256).encode()); [h.update(k.encode() + D[k].tobytes()) for k in sorted(D)]; code = h.hexdigest()[:16]; np.savez_compressed(OUT / "stage_f.npz", **D)
cell = lambda i, k: nd[k].values[i]; M.assign(dataset_a=cell(M.a, "dataset"), file_a=cell(M.a, "file"), sha256_a=cell(M.a, "sha256"), dataset_b=cell(M.b, "dataset"), file_b=cell(M.b, "file"), sha256_b=cell(M.b, "sha256")).to_csv(OUT / "sample_images.csv", index=False)
(OUT / "summary_stage_f.json").write_text(json.dumps({"package_hash_f": code, "image_list_hash": hashlib.sha256("".join(nd.sha256).encode()).hexdigest(), "n_pairs": len(c), "pairs_by_score": {"from_0.8": int((c.d >= 8000).sum()), "0.5_upto_0.8": int(((c.d >= 5000) & (c.d < 8000)).sum()), "0.3_upto_0.5": int(((c.d >= 3000) & (c.d < 5000)).sum()), "below_0.3": int((c.d < 3000).sum())}, "candidates_sample": {k: len(u) for k, u in U.items()}}, ensure_ascii=False, indent=1), encoding="utf-8"); print(code, len(c), "pairs"); print((OUT / "summary_stage_f.json").read_text(encoding="utf-8"))
