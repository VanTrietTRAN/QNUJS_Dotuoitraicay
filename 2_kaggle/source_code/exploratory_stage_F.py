# DG37, stage F - EXPLORATORY, written AFTER the results were known. Does not use the code of analysis_stage_F.py: recomputes the main numbers with sklearn, and shows how much of the additional gain comes from the new weights of the related images.
# Run: python -B exploratory_stage_F.py  ->  3_results/stage_F/exploratory_stage_F.json
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True; O = Path(__file__).resolve().parents[2]; R = O / "3_results"; sys.path.insert(0, str(Path(__file__).parent))
import dg37_stage_cd as cd

D = np.load(R / "stage_F" / "sscd_similarity.npz"); nd = pd.read_csv(R / "notebook_3" / "images.csv", dtype=str); T = 7500; output = {"note": "Exploratory, made after the results were known. Mean values only, no confidence intervals."}


def get(scored, a, b, k_):
    """Largest similarity in the two training sets, in the row order of scored."""
    x, y = (np.empty(len(scored), int) for _ in range(2))
    for k in range(10):
        i = np.flatnonzero(scored.pair.values == k); p = {u: n for n, u in enumerate(D[f"{k_}_{k}_pos"].astype(int))}; r = [p[u] for u in scored.pos.values[i].astype(int)]; x[i], y[i] = D[f"{k_}_{k}_{a}"][r], D[f"{k_}_{k}_{b}"][r]
    return x, y


def share_adjusted(w, rel, pair, target):
    """Multiplies the weights of the related images in every pair so that they make up exactly the share `target` (pair by pair)."""
    w = w.copy()
    for k in range(10):
        q = (pair == k) & rel; d = (pair == k) & ~rel; w[q] *= target[k] * w[d].sum() / ((1 - target[k]) * w[q].sum())
    return w


rel_part = lambda w, rel, pair: np.array([w[(pair == k) & rel].sum() / w[pair == k].sum() for k in range(10)])
# ---- experiment 1
q = pd.read_csv(R / "notebook_3" / "scored.csv", keep_default_na=False); q = q[q.group == "abc"].reset_index(drop=True); y = (nd.label == "Rotten").astype(int).values; pos, pair, w = q.pos.values.astype(int), q.pair.values, q.weights.values.astype(float); rel = (q.level != "without").values; leaky, sa = get(q, "leaky", "clean", "exp1")
CH = [("DINOv2", "frozen"), ("DINOv2", "finetune"), ("ResNet18", "frozen"), ("ResNet18", "finetune")]; P = {(k, b, c): np.load(R / "notebook_4" / f"abc__{k:02d}__{b}__{c[0]}__{c[1]}" / "predictions.npy") >= .5 for k in range(10) for b in ("leaky", "clean") for c in CH}


def t1(g, w):
    f = lambda k, b, c, i: 100 * f1_score(y[pos[i]], P[k, b, c][pos[i]], sample_weight=w[i], average="macro"); return float(np.mean([f(k, "leaky", c, i) - f(k, "clean", c, i) for k in range(10) for i in [np.flatnonzero((pair == k) & g)] for c in CH]))


g = np.where(rel, (leaky >= T) & (sa < T), (leaky < T) & (sa < T)); w2 = np.where(g, w, 0.0); orig = rel_part(w, rel, pair)
output["experiment_1"] = {"all_items_image": round(t1(np.ones(len(q), bool), w), 4), "checked_images_old_weight": round(t1(g, w), 4), "share_related_before": round(100 * orig.mean(), 1), "share_related_after_filter": round(100 * rel_part(w2, rel, pair).mean(), 1), "checked_images_same_share_as_before": round(t1(g, share_adjusted(w2, rel, pair, orig)), 4), "only_drop_missed_related_images": round(t1(~(rel & (sa >= T)), w), 4)}
# ---- experiment 3
c = pd.read_csv(O / "1_data" / "stage_cd" / "scored_cd.csv"); Z = np.load(O / "1_data" / "stage_cd" / "split_cd.npz"); m, pair, pos, w = c.level.values, c.pair.values, c.pos.values.astype(int), c.weights.values.astype(float); rel = m != "without"; a, b = get(c, "train1", "train2", "exp3"); already, not_yet = np.where(m == "X", b, a), np.where(m == "X", a, b); y24 = cd.class_label(nd, 24); NET = ("r18_24_aug", "cnx_24_aug")
Q = {(k, h, z): np.load(R / "stage_cd" / f"pair{k:02d}__{h}__train{z}" / "predictions.npz")["predicted"].astype(int) for k in range(10) for h in NET for z in (1, 2)}; place = {k: {u: n for n, u in enumerate(Z[f"{k:02d}__test"].tolist())} for k in range(10)}


def t3(g, w):
    cls = sorted(set.intersection(*[set(y24[pos[(pair == k) & g]]) for k in range(10)])); cell = []
    for k in range(10):
        i = np.flatnonzero((pair == k) & g); j = [place[k][u] for u in pos[i]]; dc = ~rel[i]; Y, W = y24[pos[i]], w[i]
        for h in NET:
            p1, p2 = Q[k, h, 1][j], Q[k, h, 2][j]; having, wo = np.where(m[i] == "T", p1, p2), np.where(m[i] == "T", p2, p1); f = lambda p: 100 * f1_score(np.r_[Y[~dc], Y[dc], Y[dc]], np.r_[p[~dc], p1[dc], p2[dc]], sample_weight=np.r_[W[~dc], .5 * W[dc], .5 * W[dc]], labels=cls, average="macro", zero_division=0); cell.append(f(having) - f(wo))
    return float(np.mean(cell))


g = np.where(rel, (already >= T) & (not_yet < T), (already < T) & (not_yet < T)); w2 = np.where(g, w, 0.0); orig = rel_part(w, rel, pair)
output["experiment_3"] = {"all_items_image": round(t3(np.ones(len(c), bool), w), 4), "checked_images_old_weight": round(t3(g, w), 4), "share_related_before": round(100 * orig.mean(), 1), "share_related_after_filter": round(100 * rel_part(w2, rel, pair).mean(), 1), "checked_images_same_share_as_before": round(t3(g, share_adjusted(w2, rel, pair, orig)), 4), "only_drop_missed_related_images": round(t3(~(rel & (not_yet >= T)), w), 4)}
(R / "stage_F" / "exploratory_stage_F.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(output, ensure_ascii=False, indent=1))
