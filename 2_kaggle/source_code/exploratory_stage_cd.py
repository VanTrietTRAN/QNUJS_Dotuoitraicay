# DG37, stage C+D - EXPLORATORY, written AFTER the results were known (26 Dec 2026). Does not replace the planned results in results_stage_cd.json.
# (1) recomputes the scores with sklearn, without the functions of the project; (2) looks at where the gain comes from: type of link, dataset, kind of produce, type of error; (3) 24 classes merged into fresh/rotten against the 2-class networks.
# Run: python -B exploratory_stage_cd.py   (about one minute) -> 3_results/stage_cd/exploratory_stage_cd.json
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8"); O = Path(__file__).resolve().parents[2]; R = O / "3_results" / "stage_cd"; REP = 2000
nd = pd.read_csv(O / "3_results/notebook_3/images.csv", dtype=str); Z = dict(np.load(O / "1_data/stage_cd/split_cd.npz")); q = pd.read_csv(O / "1_data/stage_cd/scored_cd.csv"); cluster = Z["cluster"]
P = {}
for f in R.glob("pair*/metrics.json"):
    h = json.loads(f.read_text(encoding="utf-8"))["config"]; P[h["pair"], h["config"], h["train"]] = np.load(f.parent / "predictions.npz")["predicted"].astype(int)
KIND = ["Apple", "Banana", "BellPepper", "BitterGourd", "Carrot", "Cucumber", "Mango", "Okra", "Orange", "Potato", "Strawberry", "Tomato"]
import dg37_stage_cd as cd
assert list(cd.PRODUCE12) == KIND or set(cd.PRODUCE12) == set(KIND); L12 = list(cd.PRODUCE12)
rotten = (nd.label == "Rotten").astype(int).values; y24 = 2 * nd.category.map({t: i for i, t in enumerate(L12)}).values.astype(int) + rotten
CH = ("r18_2_plain", "r18_2_aug", "r18_24_aug", "cnx_24_aug"); D = []
for k in range(10):
    g = q[q.pair == k].reset_index(drop=True); te = Z[f"{k:02d}__test"]; j = np.searchsorted(te, g.pos.values); assert (te[j] == g.pos.values).all()
    t = pd.DataFrame({"pair": k, "pos": g.pos, "cluster": cluster[g.pos], "level": g.level, "w": g.weights, "name": g.same_name, "suspect": g.still_hash_suspect, "dataset": nd.dataset.values[g.pos], "category": nd.category.values[g.pos], "y2": rotten[g.pos], "y24": y24[g.pos]})
    for c in CH:
        t[c + "|1"], t[c + "|2"] = P[k, c, 1][j], P[k, c, 2][j]
        t[c + "|having"], t[c + "|lacking"] = np.where(t.level == "X", t[c + "|2"], t[c + "|1"]), np.where(t.level == "X", t[c + "|1"], t[c + "|2"])
    having1, having2 = pd.Series(cluster[Z[f"{k:02d}__1"]]).value_counts(), pd.Series(cluster[Z[f"{k:02d}__2"]]).value_counts(); t["cluster_size"] = np.where(t.level == "T", t.cluster.map(having1), np.where(t.level == "X", t.cluster.map(having2), 0)); D.append(t)
D = pd.concat(D, ignore_index=True); D.loc[:, "cluster_size"] = D.cluster_size.fillna(0); CLS = sorted(set.intersection(*[set(g.y24) for _, g in D.groupby("pair")])); output = {"note": "exploratory, written after the results were known"}


def score(g, c, cols, label, cls, f=lambda v: v):
    """Macro-F1 with sklearn: related images by column, control images half from each model."""
    a = g[g.level != "without"]; b = g[g.level == "without"]; y = np.r_[a[label], b[label], b[label]]; p = f(np.r_[a[f"{c}|{cols}"], b[f"{c}|1"], b[f"{c}|2"]].astype(int)); w = np.r_[a.w, np.full(2 * len(b), .5)]; return 100 * f1_score(y, p, labels=cls, average="macro", sample_weight=w, zero_division=0)


RESULTS_DIR = json.loads((R / "results_stage_cd.json").read_text(encoding="utf-8")); shift = 0
for c in CH:
    n, l = ("y2", [0, 1]) if "_2_" in c else ("y24", CLS)
    v = [[score(g, c, s, n, l) for s in ("having", "lacking")] for _, g in D.groupby("pair")]; shift = max(shift, np.abs(np.mean(v, 0) - RESULTS_DIR["score"]["main|" + c]).max())
    if n == "y24":
        v = [[score(g, c, s, "y2", [0, 1], lambda x: x % 2) for s in ("having", "lacking")] for _, g in D.groupby("pair")]; shift = max(shift, np.abs(np.mean(v, 0) - RESULTS_DIR["score"][f"main|{c}|freshness"]).max())
output["shift_largest_sklearn"] = float(shift); print("largest deviation from sklearn:", shift)

rel = D[D.level != "without"].copy(); output["component"] = {"related_images": len(rel), "distinct_clusters": int(rel.cluster.nunique()), "same_name_%": round(100 * rel.name.mean(), 1), "scored_distinct": int(D.pos.nunique()), "median_cluster_size": float(rel.cluster_size.median()), "mean_cluster_size": float(rel.cluster_size.mean()), "cluster_size_above_20_%": round(100 * float((rel.cluster_size > 20).mean()), 1)}
print(output["component"]); rel["having"] = pd.cut(rel.cluster_size, [0, 1, 3, 10, 50, 1e6], labels=["1", "2-3", "4-10", "11-50", ">50"]).astype(str)
def err(g):
    r = {"n": len(g)}
    for c in CH:
        n = "y2" if "_2_" in c else "y24"; r[c] = f"{100*(g[c+'|having']!=g[n]).mean():.2f} / {100*(g[c+'|lacking']!=g[n]).mean():.2f}"
    return pd.Series(r)
for cols in ("name", "dataset", "having", "level", "category", "suspect"):
    t = rel.groupby(cols)[rel.columns.tolist()].apply(err); output["errors_with_without_by_" + cols] = t.to_dict("index"); print("\nErrors % (seen / not seen) by", cols); print(t.to_string())
t = rel.groupby(["dataset", "name"])[rel.columns.tolist()].apply(err); print(t.to_string())
output["error_type"] = {}
for c in ("r18_24_aug", "cnx_24_aug"):
    for s in ("having", "lacking"):
        p = rel[f"{c}|{s}"]; wrong_produce, mislabelled = p // 2 != rel.y24 // 2, p % 2 != rel.y2; output["error_type"][f"{c}|{s}"] = {"only_produce_wrong": round(100 * float((wrong_produce & ~mislabelled).mean()), 3), "only_freshness_wrong": round(100 * float((~wrong_produce & mislabelled).mean()), 3), "wrong_in_both": round(100 * float((wrong_produce & mislabelled).mean()), 3)}
print(json.dumps(output["error_type"], indent=1))

# resamples clusters and split pairs, written separately, without the analysis code
rng = np.random.default_rng(7); old, D["ic"] = np.unique(D.cluster, return_inverse=True)[0], np.unique(D.cluster, return_inverse=True)[1]; W = np.stack([np.bincount(rng.integers(0, len(old), len(old)), minlength=len(old)) for _ in range(REP)]).astype(np.float32); W = np.r_[np.ones((1, len(old)), np.float32), W]; Wc = np.r_[np.ones((1, 10)), rng.multinomial(10, [.1] * 10, REP)]
def f1b(g, p, y, w, C, cls):
    M = np.zeros((len(g), 3 * C), np.float32); i = np.arange(len(g)); M[i, p] += w; M[i, C + y] += w; d = p == y; M[i[d], 2 * C + y[d]] += w[d]; T = W[:, g.ic.values] @ M; a = T[:, :C][:, cls]; b = T[:, C:2 * C][:, cls]; t = T[:, 2 * C:][:, cls]; return 100 * 2 * t / np.maximum(a + b, 1e-9)
def rise(loc, c, pooled=False, each_class=False):
    """Gain in Macro-F1 (bootstrap range), keeping only the related images selected by the filter; control images unchanged."""
    r = []
    for k, g in D[loc | (D.level == "without")].groupby("pair"):
        dc = (g.level == "without").values; a = g[~dc]; b = g[dc]; h = pd.concat([a, b, b]); C, y = (2, h.y2.values) if "_2_" in c or pooled else (24, h.y24.values); w = np.r_[a.w, np.full(2 * len(b), .5)].astype(np.float32); u = [0, 1] if C == 2 else CLS; v = []
        for s in ("having", "lacking"):
            p = np.r_[a[f"{c}|{s}"], b[f"{c}|1"], b[f"{c}|2"]].astype(int); v.append(f1b(h, p % 2 if pooled else p, y, w, C, u))
        r.append(v[0] - v[1])
    r = np.einsum('kbl,bk->bl', np.array(r), Wc) / Wc.sum(1)[:, None]; return r if each_class else r.mean(1)
def brief(v):
    return [round(float(v[0]), 3), *[round(float(x), 3) for x in np.percentile(v[1:], [2.5, 97.5])]]
all_done = pd.Series(True, D.index); ML = {c: rise(all_done, c, each_class=True) for c in CH}; M = {c: v.mean(1) for c, v in ML.items()}; G = {c: rise(all_done, c, True) for c in ("r18_24_aug", "cnx_24_aug")}
output["rewritten_check"] = {c: brief(v) for c, v in M.items()}; output["rewritten_check"]["AVG24"] = brief((M["r18_24_aug"] + M["cnx_24_aug"]) / 2)
output["same_freshness_measure"] = {"r18 24 classes merged into 2 classes": brief(G["r18_24_aug"]), "r18 2 cls": brief(M["r18_2_aug"]), "diff": brief(G["r18_24_aug"] - M["r18_2_aug"])}
output["drop_each_produce_AVG24"] = {}
for i, t in enumerate(L12):
    l = [j for j, x in enumerate(CLS) if x // 2 != i]
    if len(l) < len(CLS):
        output["drop_each_produce_AVG24"][t] = brief((ML["r18_24_aug"][:, l].mean(1) + ML["cnx_24_aug"][:, l].mean(1)) / 2)
output["weight_of_related_images_%"] = round(100 * float(np.mean([g.w[g.level != "without"].sum() / g.w.sum() for _, g in D.groupby("pair")])), 1); output["n_scored_images_per_pair"] = {m: [int(x) for x in np.array([[(g.level != "without").sum() if m == "related" else (g.level == "without").sum()] for _, g in D.groupby("pair")]).ravel()[[0]]] + [int(min((g.level != "without").sum() if m == "related" else (g.level == "without").sum() for _, g in D.groupby("pair"))), int(max((g.level != "without").sum() if m == "related" else (g.level == "without").sum() for _, g in D.groupby("pair")))] for m in ("related", "control")}
output["drop_big_clusters_AVG24_with_clusters<=10"] = brief((rise(D.cluster_size <= 10, "r18_24_aug") + rise(D.cluster_size <= 10, "cnx_24_aug")) / 2)
print(json.dumps({k: output[k] for k in ("rewritten_check", "same_freshness_measure", "drop_each_produce_AVG24", "drop_big_clusters_AVG24_with_clusters<=10", "weight_of_related_images_%", "n_scored_images_per_pair")}, ensure_ascii=False, indent=1))
(R / "exploratory_stage_cd.json").write_text(json.dumps(output, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
