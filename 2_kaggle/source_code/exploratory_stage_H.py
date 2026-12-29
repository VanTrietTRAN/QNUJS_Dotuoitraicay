# DG37, stage H - EXPLORATORY, written AFTER the results were known: where the gain on dataset B comes from (by class), and how much is due to images that are predicted wrongly in EVERY run without relatives (possibly wrong labels).
# Run: python -B exploratory_stage_H.py  ->  3_results/stage_H/exploratory_stage_H.json
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True; O = Path(__file__).resolve().parents[2]; G = O / "3_results" / "stage_H"; sys.path.insert(0, str(Path(__file__).parent))
import dg37_stage_cd as cd

nd = pd.read_csv(O / "3_results" / "notebook_3" / "images.csv", dtype=str); y24 = cd.class_label(nd, 24); H = np.load(O / "1_data" / "stage_h" / "split_h.npz"); C = pd.read_csv(O / "1_data" / "stage_h" / "scored_h.csv"); cluster = np.load(O / "1_data" / "stage_cd" / "split_cd.npz")["cluster"]; name = (nd.label + " " + nd.category).values; output = {"note": "Exploratory, made after the results were known. No confidence intervals."}
for b in "BA":
    cls = np.unique(y24[H[f"{b}__orig_train_file"]]); te = np.unique(H[f"{b}__orig_test_file"]); D = []
    for r in range(5):
        q = C[(C.dataset == b) & (C.repeat == r)]; j = np.searchsorted(te, q.pos.values); T = q.level.values == "T"
        for m in ("ResNet18", "MobileNetV2"):
            p1, p2 = (cls[np.load(G / f"H1__{b}{r:02d}__{m}__train{t}" / "predictions.npz")["predicted"].astype(int)[j]] for t in (1, 2)); D.append(pd.DataFrame({"repeat": r, "net": m, "pos": q.pos.values, "cluster": cluster[q.pos.values], "w": q.weights.values, "variant": q.variant.values, "having": np.where(T, p1, p2), "wo": np.where(T, p2, p1), "y": y24[q.pos.values]}))
    D = pd.concat(D, ignore_index=True); D["sk"], D["sc"] = D.wo != D.y, D.having != D.y; n = D.groupby("pos").sk.agg(["mean", "size"]); bad = n.index[(n["mean"] == 1) & (n["size"] == 10)]; f = lambda g, c: 100 * f1_score(g.y, g[c], sample_weight=g.w, labels=np.unique(g.y), average="macro", zero_division=0); acc = lambda g, c: 100 * np.average(g[c] == g.y, weights=g.w)
    rise = lambda X: [round(float(np.mean([h(g, "having") - h(g, "wo") for _, g in X.groupby(["repeat", "net"])])), 3) for h in (f, acc)]; Dx = D[D.pos.isin(bad)]
    output[b] = {"GAIN_[macro_f1,accuracy]": rise(D), "wrong_images_per_run": len(bad), "share_of_%_n_errors_when_without": round(100 * D.sk[D.pos.isin(bad)].sum() / max(D.sk.sum(), 1), 1), "right_with_relatives_%": round(100 * float((~Dx.sc).mean()), 1) if len(Dx) else None, "only_freshness_confused_%": round(100 * float((Dx.wo // 2 == Dx.y // 2).mean()), 1) if len(Dx) else None, "by_class": pd.Series(name[bad]).value_counts().to_dict(), "gain_without_those_images": rise(D[~D.pos.isin(bad)]),
             "gain_accuracy_by_class": {k: round(float(100 * (g.sk.mean() - g.sc.mean())), 2) for k, g in D.groupby(D.pos.map(dict(enumerate(name))))}, "gain_drop_each_produce": {l: rise(D[~D.pos.map(dict(enumerate(nd.category))).eq(l)])[0] for l in sorted(set(nd.category.values[D.pos]))}, "share_of_train_images_per_half": round(len(H[f"{b}0__1"]) / len(np.unique(H[f"{b}__orig_train_file"])), 3)}
(G / "exploratory_stage_H.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(output, ensure_ascii=False))
