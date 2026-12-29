# DG37, stage G - INDEPENDENT CHECK, written after the results were known: recomputes the mean values with sklearn, without the code of analysis_stage_G.py. No confidence intervals.
# Run: python -B check_stage_G.py  ->  3_results/stage_G/check_stage_G.json      (under one minute)
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True; O = Path(__file__).resolve().parents[2]; R = O / "3_results"; sys.path.insert(0, str(Path(__file__).parent))
import dg37_stage_cd as cd

nd = pd.read_csv(R / "notebook_3" / "images.csv", dtype=str); n = len(nd); y2 = (nd.label == "Rotten").astype(int).values; y24 = cd.class_label(nd, 24); G = R / "stage_G"; output = {"note": "Independent check with sklearn, mean values only."}; avg = lambda v: round(float(np.mean(v)), 4)
# ---- a. experiment 1
Z = np.load(R / "notebook_3" / "split.npz"); q = pd.read_csv(R / "notebook_3" / "scored.csv", keep_default_na=False); q = q[q.group == "abc"]; cluster = nd.cluster.values; CH = [("DINOv2", "frozen"), ("DINOv2", "finetune"), ("ResNet18", "frozen"), ("ResNet18", "finetune"), ("ResNet18", "full_network")]; B = {}
for k in range(10):
    te = Z[f"test__{k:02d}"].astype(int); tr = np.setdiff1d(np.arange(n), te); outside = ~np.isin(cluster[te], cluster[tr]); leaky, sa = (np.isin(cluster[te], cluster[Z[f"abc__{k:02d}__{b}"].astype(int)]) for b in ("leaky", "clean")); unit = ~pd.Series(cluster[te]).duplicated().values; g = q[q.pair == k]; pos = g.pos.values.astype(int); w = g.weights.values.astype(float); rel = (g.level != "without").values; index_of = {u: i for i, u in enumerate(te)}; j = [index_of[u] for u in pos]; Y = y2[te]
    for c in CH:
        x = np.load(G / f"G1__{k:02d}__{c[0]}__{c[1]}__ordinary" / "predictions.npz")["predicted"].astype(int); a, b = ((np.load(R / "notebook_4" / f"abc__{k:02d}__{s}__{c[0]}__{c[1]}" / "predictions.npy") > .5).astype(int) for s in ("leaky", "clean")); gh = np.where(sa & ~leaky, b[te], a[te]); f = lambda t, p, s=None: 100 * f1_score(t, p, sample_weight=s, average="macro")
        r = {"image": f(Y, x), "cluster": f(Y[unit], x[unit]), "scored": f(y2[pos], x[j], w), "without_relatives": f(Y[outside], x[outside]), "paired": f(Y, gh), "clean": f(y2[pos], b[pos], w), "leaky": f(y2[pos], a[pos], w), "rel": f(y2[pos][rel], x[j][rel]), "rel_clean": f(y2[pos][rel], b[pos][rel]), "rel_leaky": f(y2[pos][rel], a[pos][rel]), "dc": f(y2[pos][~rel], x[j][~rel]), "dc_clean": f(y2[pos][~rel], b[pos][~rel]), "dc_leaky": f(y2[pos][~rel], a[pos][~rel]), "with_relatives": 100 * (1 - outside.mean())}
        for t, v in r.items():
            B.setdefault((c, t), []).append(v)
A = {t: {"AVG4": avg([B[c, t] for c in CH[:4]]), "ResNet18 full_network": avg(B[CH[4], t])} for t in r}; h = lambda a, b: {m: round(A[a][m] - A[b][m], 4) for m in A[a]}
output["a"] = {"score": A, "direct_minus_combined": h("image", "paired"), "G": h("image", "clean"), "R": h("image", "cluster"), "M": h("cluster", "scored"), "Delta_ordinary": h("scored", "clean"), "Delta_old": h("leaky", "clean"), "Delta_ordinary_control": h("dc", "dc_clean"), "Delta_ordinary_related": h("rel", "rel_clean"), "Delta_old_related": h("rel_leaky", "rel_clean"), "delete_from_test": h("image", "without_relatives")}
# ---- b, c, d. experiment 3
Z = np.load(O / "1_data" / "stage_cd" / "split_cd.npz"); c = pd.read_csv(O / "1_data" / "stage_cd" / "scored_cd.csv"); cls = sorted(set.intersection(*[set(y24[c.pos[c.pair == k]]) for k in range(10)])); cluster3 = Z["cluster"]


def scored(get):
    """get(k, train) = predictions on the test part. Returns (10, 2): Macro-F1 with / without related images."""
    cell, err = [], []
    for k in range(10):
        te = Z[f"{k:02d}__test"].astype(int); index_of = {u: i for i, u in enumerate(te)}; g = c[c.pair == k]; j = [index_of[u] for u in g.pos]; m = g.level.values; w = g.weights.values.astype(float); d = m == "without"; Y = y24[g.pos.values]; a, b = get(k, 1)[j], get(k, 2)[j]; having, wo = np.where(m == "T", a, b), np.where(m == "T", b, a); f = lambda p: 100 * f1_score(np.r_[Y[~d], Y[d], Y[d]], np.r_[p[~d], a[d], b[d]], sample_weight=np.r_[w[~d], np.full(2 * d.sum(), .5)], labels=cls, average="macro", zero_division=0); cell.append((f(having), f(wo))); err.append(((having != Y)[~d].mean(), (wo != Y)[~d].mean()))
    return np.array(cell), np.array(err)


new = lambda p, ch, e="predicted": (lambda k, b: np.load(G / f"{p}__{k:02d}__{ch}__train{b}" / "predictions.npz")[e].astype(int)); old = lambda ch: (lambda k, b: np.load(R / "stage_cd" / f"pair{k:02d}__{ch}__train{b}" / "predictions.npz")["predicted"].astype(int)); X, L = {}, {}
for t, v in {"MobileNetV2": new("G3", "mbv2_24_aug"), "ResNet18 seed_id new": new("G4", "r18_24_aug"), "ResNet18": old("r18_24_aug"), "ConvNeXt-Tiny": old("cnx_24_aug"), **{f"{t} ep{e}": new(p, ch, f"predicted_ep{e:02d}") for t, p, ch in (("MobileNetV2", "G3", "mbv2_24_aug"), ("ResNet18 seed_id new", "G4", "r18_24_aug")) for e in (1, 2, 3, 5, 8, 11)}}.items():
    X[t], L[t] = scored(v)
output["n_classes"] = len(cls); output["bcd"] = {t: {"having": avg(v[:, 0]), "without": avg(v[:, 1]), "gain": avg(v[:, 0] - v[:, 1]), "errors_removed": round(float(100 * (1 - L[t][:, 0].mean() / L[t][:, 1].mean())), 2), "n_pairs_positive": int((v[:, 0] > v[:, 1]).sum())} for t, v in X.items()}
d1, d2 = X["ResNet18"][:, 0] - X["ResNet18"][:, 1], X["ResNet18 seed_id new"][:, 0] - X["ResNet18 seed_id new"][:, 1]; output["seed"] = {"diff": avg(d2 - d1), "sd_due_to_seed": round(float((d2 - d1).std(ddof=1) / 2 ** .5), 4), "mean_two_seeds": avg((d1 + d2) / 2)}
output["rank"] = {f"{a} - {b}": {z: [avg(X[a][:, i] - X[b][:, i]), int((X[a][:, i] > X[b][:, i]).sum())] for i, z in enumerate(("having", "without"))} for a, b in (("ConvNeXt-Tiny", "ResNet18"), ("ConvNeXt-Tiny", "MobileNetV2"), ("ResNet18", "MobileNetV2"), ("ResNet18 seed_id new", "MobileNetV2"))}
cell = []
for k in range(10):
    te = Z[f"{k:02d}__test"].astype(int); tr = np.setdiff1d(np.arange(n), te); x = np.load(G / f"G2__{k:02d}__r18_24_aug__ordinary" / "predictions.npz")["predicted"].astype(int); ng = ~np.isin(cluster3[te], cluster3[tr]); f = lambda m: 100 * f1_score(y24[te][m], x[m], labels=cls, average="macro", zero_division=0); cell.append((f(np.ones(len(te), bool)), f(ng), 100 * ng.mean()))
cell = np.array(cell); output["d"] = {"image": avg(cell[:, 0]), "minus_score_without": avg(cell[:, 0] - X["ResNet18"][:, 1]), "delete_from_test": avg(cell[:, 0] - cell[:, 1]), "percent_test_remaining": avg(cell[:, 2])}
(G / "check_stage_G.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(output, ensure_ascii=False, indent=None))
