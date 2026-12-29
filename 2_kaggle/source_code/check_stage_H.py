# DG37, stage H - INDEPENDENT CHECK, written after the results were known: recomputes the mean values with sklearn, without the code of analysis_stage_H.py. No confidence intervals.
# Run: python -B check_stage_H.py  ->  3_results/stage_H/check_stage_H.json
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True; O = Path(__file__).resolve().parents[2]; G = O / "3_results" / "stage_H"; sys.path.insert(0, str(Path(__file__).parent))
import dg37_stage_cd as cd

nd = pd.read_csv(O / "3_results" / "notebook_3" / "images.csv", dtype=str); y24 = cd.class_label(nd, 24); H = np.load(O / "1_data" / "stage_h" / "split_h.npz"); C = pd.read_csv(O / "1_data" / "stage_h" / "scored_h.csv"); output = {"note": "Independent check with sklearn, mean values only."}; avg = lambda v: round(float(np.mean(v)), 4); NET = ("ResNet18", "MobileNetV2")
predicted = lambda b, r, m, t: np.load(G / f"H1__{b}{r:02d}__{m}__{'orig' if t == 'orig' else 'train' + t}" / "predictions.npz")["predicted"].astype(int)
for b in "BA":
    tr, file = H[f"{b}__orig_train_file"], H[f"{b}__orig_test_file"]; cls = np.unique(y24[tr]); te = np.unique(file); repeat = np.bincount(file, minlength=len(nd))[te]; dup = np.isin(te, tr); Y = np.searchsorted(cls, y24[te]); R = {}
    for r in range(5):
        q = C[(C.dataset == b) & (C.repeat == r)]; j = np.searchsorted(te, q.pos.values); T = q.level.values == "T"; w = q.weights.values; y = Y[j]; L = np.unique(y)
        for m in NET:
            a, c, g = (predicted(b, r, m, t) for t in ("1", "2", "orig")); having, wo = np.where(T, a[j], c[j]), np.where(T, c[j], a[j]); f = lambda t, p, s: 100 * f1_score(t, p, sample_weight=s, labels=np.unique(t), average="macro", zero_division=0); acc = lambda t, p, s: 100 * np.average(t == p, weights=s); rotten = cls % 2
            x = {"f1_having": f(y, having, w), "f1_without": f(y, wo, w), "acc_having": acc(y, having, w), "acc_without": acc(y, wo, w), "f1_ordinary_files": f(Y, g, repeat), "acc_ordinary_files": acc(Y, g, repeat), "f1_ordinary_scoring": f(y, g[j], w), "2class_with": f(rotten[y], rotten[having], w), "2class_without": f(rotten[y], rotten[wo], w), "errors_with": w[having != y].sum(), "errors_without": w[wo != y].sum()}
            if dup.any():
                x["acc_after_deletion"] = acc(Y[~dup], g[~dup], repeat[~dup])
            for k in ("byte", "name"):
                s = q.variant.values == k
                if s.any():
                    x[f"acc_having|{k}"], x[f"acc_without|{k}"] = acc(y[s], having[s], None), acc(y[s], wo[s], None)
            for t, v in x.items():
                R.setdefault(t, {n: [] for n in NET})[m].append(v)
    D = {t: {**{m: avg(v[m]) for m in NET}, "AVG2": avg([v[m] for m in NET])} for t, v in R.items()}; h = lambda a, c: {m: round(D[a][m] - D[c][m], 4) for m in D[a]}; cell = {"n_scored_classes": len(L), "score": D, "DELTA_f1": h("f1_having", "f1_without"), "DELTA_acc": h("acc_having", "acc_without"), "DELTA_2class": h("2class_with", "2class_without"), "total_deviation_f1": h("f1_ordinary_files", "f1_without"), "n_reps_pos": {m: int(sum(np.array(R["f1_having"][m]) > np.array(R["f1_without"][m]))) for m in NET}, "errors_removed": {m: round(100 * (1 - sum(R["errors_with"][m]) / sum(R["errors_without"][m])), 2) for m in NET}}
    cell["DELTA_acc_by_variant"] = {k: h(f"acc_having|{k}", f"acc_without|{k}") for k in ("byte", "name") if f"acc_having|{k}" in D}
    if dup.any():
        cell["drop_on_deletion"] = h("acc_ordinary_files", "acc_after_deletion"); cell["drop_minus_DELTA"] = {m: round(cell["drop_on_deletion"][m] - cell["DELTA_acc"][m], 4) for m in D["acc_having"]}; cell["left_after_delete"] = int(repeat[~dup].sum())
    output[f"H1_{b}"] = cell
Z = np.load(O / "1_data" / "stage_cd" / "split_cd.npz"); c3 = pd.read_csv(O / "1_data" / "stage_cd" / "scored_cd.csv"); L = sorted(set.intersection(*[set(y24[c3.pos[c3.pair == k]]) for k in range(10)])); K = {t: [] for t in ("best", "last", "old15")}; E = {t: [] for t in K}
for k in range(10):
    g = c3[c3.pair == k].sort_values("pos"); pos = g.pos.values; m = g.level.values; w = g.weights.values.astype(float); d = m == "without"; Y = y24[pos]; X = [np.load(G / f"H2__EXP3{k:02d}__ResNet18__train{t}" / "predictions.npz") for t in (1, 2)]; te = Z[f"{k:02d}__test"]; index_of = {u: i for i, u in enumerate(te)}; old = [np.load(O / "3_results" / "stage_cd" / f"pair{k:02d}__r18_24_aug__train{t}" / "predictions.npz")["predicted"][[index_of[u] for u in pos]] for t in (1, 2)]
    for t, (a, b) in {"best": [x["predicted_epoch"][int(np.argmax(x["val"]))] for x in X], "last": [x["predicted_epoch"][-1] for x in X], "old15": old}.items():
        having, wo = np.where(m == "T", a, b), np.where(m == "T", b, a); f = lambda p: 100 * f1_score(np.r_[Y[~d], Y[d], Y[d]], np.r_[p[~d], a[d], b[d]], sample_weight=np.r_[w[~d], np.full(2 * d.sum(), .5)], labels=L, average="macro", zero_division=0); K[t].append((f(having), f(wo))); E[t].append(((having != Y)[~d].sum(), (wo != Y)[~d].sum()))
output["H2"] = {t: {"having": avg(np.array(v)[:, 0]), "without": avg(np.array(v)[:, 1]), "gain": avg(np.array(v)[:, 0] - np.array(v)[:, 1]), "n_pairs_positive": int((np.array(v)[:, 0] > np.array(v)[:, 1]).sum()), "errors_removed": round(float(100 * (1 - np.array(E[t])[:, 0].sum() / np.array(E[t])[:, 1].sum())), 2)} for t, v in K.items()}
(G / "check_stage_H.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(output, ensure_ascii=False))
