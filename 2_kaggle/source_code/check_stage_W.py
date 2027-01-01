# DG37, stage W - computes the gain in accuracy, the drop after deletion (D) and D - gain a second time, image by image and without the code of analysis_stage_W.py, and the gain in Macro-F1 with scikit-learn.
# Run: python -B check_stage_W.py <folder with images_W.csv> <folder with split_W.npz, scored_W.csv> <folder with the unpacked runs> <folder with hash_pairs_*.csv.gz> <results json>
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

KINDS = {"F": ["Apple", "Banana", "Guava", "Lime", "Orange", "Pomegranate"], "S": ["Apple", "Banana", "Grape", "Guava", "Jujube", "Orange", "Pomegranate", "Strawberry"]}
I, C, R, H = map(Path, sys.argv[1:5]); res = json.loads(Path(sys.argv[5]).read_text()); nd = pd.read_csv(I / "images_W.csv", dtype=str); Z = np.load(C / "split_W.npz"); scored = pd.read_csv(C / "scored_W.csv"); worst = 0.0
for b in "FS":
    lab = {i: 2 * KINDS[b].index(k) + (l == "Rotten") for i, k, l in zip(nd.index, nd.category, nd.label) if nd.dataset[i] == b}; number = {h: i for i, h in zip(nd.index, nd.sha256) if nd.dataset[i] == b}; mates = {}
    for u, v in pd.read_csv(H / f"hash_pairs_{b}.csv.gz")[["sha_a", "sha_b"]].itertuples(index=False):
        if u in number and v in number and nd.category[number[u]] == nd.category[number[v]]:
            mates.setdefault(number[u], set()).add(number[v]); mates.setdefault(number[v], set()).add(number[u])
    s = scored[scored.dataset == b]; pairs = [k for k in sorted(s.pair.unique()) if all((R / f"pair{k:02d}__{n}_{b}__train{t}" / "predictions.npz").is_file() for n in ("r18", "cnx") for t in (1, 2))]; always = set.intersection(*[{lab[p] for p in s.pos[s.pair == k]} for k in pairs])
    for n in ("r18", "cnx"):
        rows = []
        for k in pairs:
            test = Z[f"{b}__{k:02d}__test"].tolist(); p = {t: dict(zip(test, np.load(R / f"pair{k:02d}__{n}_{b}__train{t}" / "predictions.npz")["predicted"].tolist())) for t in (1, 2)}; train = {t: set(Z[f"{b}__{k:02d}__{t}"].tolist()) for t in (1, 2)}; tot = dict.fromkeys(("w", "with", "without", "w_con", "con", "w_keep", "keep"), 0.0); Y, P1, P0, W = [], [], [], []
            for q in s[s.pair == k].itertuples():
                y = lab[q.pos]
                if q.level == "without":
                    a = z = ((p[1][q.pos] == y) + (p[2][q.pos] == y)) / 2; hit = False; tot["w_con"] += q.weights; tot["con"] += q.weights * a; Y += [y, y]; P1 += [p[1][q.pos], p[2][q.pos]]; P0 += [p[1][q.pos], p[2][q.pos]]; W += [q.weights / 2] * 2
                else:
                    t = 1 if q.level == "T" else 2; a, z = float(p[t][q.pos] == y), float(p[3 - t][q.pos] == y); hit = bool(mates.get(q.pos, set()) & train[t]); Y.append(y); P1.append(p[t][q.pos]); P0.append(p[3 - t][q.pos]); W.append(q.weights)
                tot["w"] += q.weights; tot["with"] += q.weights * a; tot["without"] += q.weights * z
                if not hit:
                    tot["w_keep"] += q.weights; tot["keep"] += q.weights * a
            f = [100 * f1_score(Y, x, sample_weight=W, labels=sorted(always), average="macro", zero_division=0) for x in (P1, P0)]; before, without, all_, hash_ = (100 * tot[u] / tot[v] if tot[v] else np.nan for u, v in (("with", "w"), ("without", "w"), ("con", "w_con"), ("keep", "w_keep"))); rows.append((before - without, before - all_, before - hash_, f[0] - f[1]))
        g, da, dh, f1 = np.mean(rows, 0); mine = {"gain": g, "drop_all": da, "error_all": da - g, "drop_hash": dh, "error_hash": dh - g, "f1_gain": f1}
        for name, v in mine.items():
            o = res[b][n].get(name)
            if o is not None:
                diff = abs(o["value"][0] - v); worst = max(worst, diff); print(b, n, name, round(float(v), 3), "analysis:", o["value"][0], "" if diff < .002 else "  <-- DIFFERENT")
print("largest difference", round(float(worst), 5))
