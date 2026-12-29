# DG37 - additional calculations to examine two reviews of draft v9. EXPLORATORY, written after all results were known. No training, no images needed.
# Run: python -B further_checks_v9.py  ->  3_results/numbers_further_checks_v9.json
# Divides the related images (with relatives in the training set that "has seen" them) into three groups by the certainty of the link:
#   name : an image with the same original name is in that training set (independent of any detector)
#   sscd : no image with the same name, but SSCD finds a match (cosine >= 0.75, same kind of produce) in that training set
#   rest : neither; only hashes (experiment 1) or the stage E detector (experiment 3)
# Measured in ACCURACY (percentage of correct images), because every group has few and different kinds of produce, so the Macro-F1 of the groups cannot be compared.
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True; O = Path(__file__).resolve().parents[2]; R = O / "3_results"; sys.path.insert(0, str(Path(__file__).parent))
import dg37_stage_cd as cd

REP, SEED_ID, T = 10000, 20261226, 7500; D = np.load(R / "stage_F" / "sscd_similarity.npz"); nd = pd.read_csv(R / "notebook_3" / "images.csv", dtype=str); output = {"note": "Exploratory, written after all results were known. 95% interval: resamples the clusters (jointly for the ten splits) and the splits."}


def get(c, a, b, k_):
    x, y = (np.empty(len(c), int) for _ in range(2))
    for k in range(10):
        i = np.flatnonzero(c.pair.values == k); p = {u: n for n, u in enumerate(D[f"{k_}_{k}_pos"].astype(int))}; r = [p[u] for u in c.pos.values[i].astype(int)]; x[i], y[i] = D[f"{k_}_{k}_{a}"][r], D[f"{k_}_{k}_{b}"][r]
    return x, y


def draw(cluster, pair, g, dataset_, seed_id=SEED_ID):
    """groups_: {name: (with, without)}, each (image, configuration) right/wrong with / without relatives in training. Returns the gain in accuracy (points) and the share of errors removed, with intervals. All groups_ share the same resamples."""
    i = np.flatnonzero(g); _, m = np.unique(cluster[i], return_inverse=True); C = m.max() + 1; e = m * 10 + pair[i]; tally = lambda x: np.stack([np.bincount(e, x[i][:, z].astype(float), C * 10).reshape(C, 10) for z in range(x.shape[1])], 2)
    n = np.bincount(e, minlength=C * 10).reshape(C, 10).astype(np.float32); AB = {t: (tally(a).astype(np.float32), tally(b).astype(np.float32)) for t, (a, b) in dataset_.items()}; rng = np.random.default_rng(seed_id); V, E = {t: [] for t in dataset_}, {t: [] for t in dataset_}
    for s in range(0, REP + 1, 500):
        q = min(500, REP + 1 - s); W = np.bincount((rng.integers(0, C, (q, C)) + np.arange(q)[:, None] * C).ravel(), minlength=q * C).reshape(q, C).astype(np.float32); S = rng.integers(0, 10, (q, 10)); h = np.arange(q)[:, None]
        if s == 0:
            W[0], S[0] = 1, np.arange(10)
        N = (W @ n)[h, S]
        for t, (a, b) in AB.items():
            A, B = (np.stack([(W @ x[..., z])[h, S] for z in range(x.shape[2])], 2) for x in (a, b)); V[t].append(100 * ((A - B) / N[..., None]).mean((1, 2))); e0, e1 = (N[..., None] - B).sum((1, 2)), (N[..., None] - A).sum((1, 2)); E[t].append(100 * (e0 - e1) / e0)
    f = lambda v: [round(float(z), 3) for z in (v[0], *np.nanpercentile(v[1:], [2.5, 97.5]))]; N0 = n.sum(0)[:, None]
    return {t: {"scored_run": int(len(i)), "cluster": int(C), "right_with_%": round(100 * float((a.sum(0) / N0).mean()), 2), "right_without_%": round(100 * float((b.sum(0) / N0).mean()), 2), "gain_points_%": f(np.concatenate(V[t])), "errors_removed_%": f(np.concatenate(E[t])), "n_errors_without_any": [int(z) for z in n.sum() - b.sum((0, 1))], "n_errors_having": [int(z) for z in n.sum() - a.sum((0, 1))]} for t, (a, b) in AB.items()}


y2, y24 = (nd.label == "Rotten").astype(int).values, cd.class_label(nd, 24); KIND = nd.category.values; dataset = np.where(nd.datasets.str.contains("sriramr"), "A", np.where(nd.datasets.str.contains("swoyam"), "B", "C"))
# ================= experiment 1 =================
q = pd.read_csv(R / "notebook_3" / "scored.csv", keep_default_na=False); q = q[q.group == "abc"].reset_index(drop=True); pos, pair = q.pos.values.astype(int), q.pair.values.astype(int); cluster = nd.cluster.values[pos]; leaky, sa = get(q, "leaky", "clean", "exp1"); w = q.weights.values.astype(float)
CH = [("DINOv2", "frozen"), ("DINOv2", "finetune"), ("ResNet18", "frozen"), ("ResNet18", "finetune"), ("ResNet18", "full_network")]; joined = np.full(len(nd), -1); th = np.load(R / "notebook_4" / "image_order.npy"); joined[th] = np.arange(len(th)); assert (joined[pos] >= 0).all()
right = {b: np.stack([np.concatenate([np.load(R / "notebook_4" / f"abc__{k:02d}__{b}__{m}__{z}" / "predictions.npy")[joined[pos[pair == k]]] >= .5 for k in range(10)]) for m, z in CH], 1) for b in ("leaky", "clean")}; assert (np.diff(pair) >= 0).all(); right = {b: v == y2[pos][:, None] for b, v in right.items()}
name, rel = (q.level == "same_original").values, (q.level != "without").values; N1 = {"name": name, "sscd": rel & ~name & (leaky >= T), "rest": rel & ~name & (leaky < T), "all_related": rel, "control": ~rel, "control_sscd_not_found_in_both": ~rel & (leaky < T) & (sa < T), "control_sscd_found_in_both": ~rel & (leaky >= T) & (sa >= T), "name_and_none_left_in_clean_train": name & (sa < T), "sscd_and_none_left_in_clean_train": rel & ~name & (leaky >= T) & (sa < T)}
output["experiment_1"] = {k: {**draw(cluster, pair, g, {"four_configs": (right["leaky"][:, :4], right["clean"][:, :4]), "resnet18_full_network": (right["leaky"][:, 4:], right["clean"][:, 4:])}), "dataset_%": {b: round(100 * float((dataset[pos[g]] == b).mean()), 1) for b in "ABC"}} for k, g in N1.items()}
# ================= experiment 3 =================
c = pd.read_csv(O / "1_data" / "stage_cd" / "scored_cd.csv"); Z = np.load(O / "1_data" / "stage_cd" / "split_cd.npz"); pos, pair, m = c.pos.values.astype(int), c.pair.values.astype(int), c.level.values; cluster = Z["cluster"][pos]; a, b = get(c, "train1", "train2", "exp3"); already, not_yet = np.where(m == "X", b, a), np.where(m == "X", a, b); rel, name = m != "without", (c.same_name.values == 1) & (m != "without"); assert (np.diff(pair) >= 0).all()
C4 = ("r18_2_plain", "r18_2_aug", "r18_24_aug", "cnx_24_aug"); P = {}
for h in C4:
    p1, p2 = (np.concatenate([np.load(R / "stage_cd" / f"pair{k:02d}__{h}__train{z}" / "predictions.npz")["predicted"].astype(int)[np.searchsorted(Z[f"{k:02d}__test"], pos[pair == k])] for k in range(10)]) for z in (1, 2)); y = y24[pos] if "_24_" in h else y2[pos]; P[h] = np.where(m == "X", p2, p1) == y, np.where(m == "X", p1, p2) == y, p1, p2, y
assert all((np.diff(Z[f"{k:02d}__test"]) > 0).all() for k in range(10)); N3 = {"name": name, "sscd": rel & ~name & (already >= T), "rest": rel & ~name & (already < T), "all_related": rel, "name_and_none_left_in_other_train": name & (not_yet < T), "sscd_and_none_left_in_other_train": rel & ~name & (already >= T) & (not_yet < T)}
S = lambda ds, i: np.stack([P[h][i] for h in ds], 1)
output["experiment_3"] = {k: {**draw(cluster, pair, g, {"two_nets_24_classes": (S(C4[2:], 0), S(C4[2:], 1)), **{h: (S([h], 0), S([h], 1)) for h in C4}}), "dataset_%": {z: round(100 * float((dataset[pos[g]] == z).mean()), 1) for z in "ABC"}, "n_produce": int(len(set(KIND[pos[g]])))} for k, g in N3.items()}
# within dataset A the name group cannot be compared with the others (all images of A have names); the rest: datasets B and C by group sscd / rest
# ================= ranking of the networks: does any split reverse it =================
K = json.loads((R / "stage_cd" / "results_stage_cd.json").read_text(encoding="utf-8")); F = {}
from sklearn.metrics import f1_score
cls = sorted(set.intersection(*[set(y24[pos[pair == k]]) for k in range(10)])); wt = c.weights.values
for h in C4[2:]:
    for t in (0, 1):
        cell = []
        for k in range(10):
            i = np.flatnonzero(pair == k); dc = ~rel[i]; p1, p2, Y, X = P[h][2][i], P[h][3][i], P[h][4][i], m[i]; s = np.where(X == "X", p2, p1) if t == 0 else np.where(X == "X", p1, p2); cell.append(100 * f1_score(np.r_[Y[~dc], Y[dc], Y[dc]], np.r_[s[~dc], p1[dc], p2[dc]], labels=cls, average="macro", zero_division=0, sample_weight=np.r_[wt[i][~dc], np.full(2 * dc.sum(), .5)]))
        F[h, t] = np.array(cell)
assert abs(F["r18_24_aug", 0].mean() - K["score"]["main|r18_24_aug"][0]) < .01 and abs(F["cnx_24_aug", 1].mean() - K["score"]["main|cnx_24_aug"][1]) < .01
r, x = "r18_24_aug", "cnx_24_aug"; output["rank_24_classes"] = {"convnext_over_resnet_both_without_%pair": int((F[x, 1] > F[r, 1]).sum()), "convnext_over_resnet_both_with_%pair": int((F[x, 0] > F[r, 0]).sum()), "resnet_with_relatives_minus_convnext_without": [round(float((F[r, 0] - F[x, 1]).mean()), 3), int((F[r, 0] > F[x, 1]).sum())]}
# ================= number of images corrected =================
output["n_more_right_images_per_pair_exp3"] = {h: round(float((P[h][0][rel].sum() - P[h][1][rel].sum()) / 10), 1) for h in C4}; output["n_related_images_per_pair_exp3"] = round(rel.sum() / 10, 1)
(R / "numbers_further_checks_v9.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
for exp, ch in (("experiment_1", "four_configs"), ("experiment_1", "resnet18_full_network"), ("experiment_3", "two_nets_24_classes"), ("experiment_3", "r18_24_aug"), ("experiment_3", "cnx_24_aug"), ("experiment_3", "r18_2_plain"), ("experiment_3", "r18_2_aug")):
    print("==", exp, ch)
    for k, v in output[exp].items():
        z = v[ch]; print(f"  {k:38s} scorings {z['scored_run']:6d} clusters {z['cluster']:5d} | correct {z['right_without_%']:6.2f} -> {z['right_with_%']:6.2f} | gain {z['gain_points_%']} | errors removed {z['errors_removed_%']} | dataset {v['dataset_%']}")
print(output["rank_24_classes"], output["n_more_right_images_per_pair_exp3"], output["n_related_images_per_pair_exp3"])
