# DG37, stage W - exploratory, written after the results were known: how many predictions and how many different images lie behind the gains.
# Run: python -B count_errors_stage_W.py <folder with images_W.csv> <folder with split_W.npz, scored_W.csv> <folder with the unpacked runs> <folder with hash_pairs_*.csv.gz> <output json>
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

import analysis_stage_W as a

nd, Z, y, S = a.load(sys.argv[1], sys.argv[2], sys.argv[4]); P, out = {}, {}
for f in Path(sys.argv[3]).glob("pair*/metrics.json"):
    h = json.loads(f.read_text())["config"]; P[h["config"], h["pair"], h["train"]] = np.load(f.parent / "predictions.npz", allow_pickle=False)["predicted"].astype(int)
for b in "FS":
    rows = []
    for k, g in S[b][0].groupby("pair"):
        at = {v: i for i, v in enumerate(Z[f"{b}__{k:02d}__test"].tolist())}; i = [at[v] for v in g.pos]; true = y[g.pos.values]
        for n in a.NET:
            one, two = (P[f"{n}_{b}", k, t][i] != true for t in (1, 2)); first = g.level.values == "T"
            rows.append(pd.DataFrame({"network": n, "pair": k, "pos": g.pos.values, "cluster": g.cluster.values, "related": g.level.values != "without", "wrong_with": np.where(first, one, two), "wrong_without": np.where(first, two, one)}))
    r = pd.concat(rows); r = r[r.related]; e = r[r.wrong_without]
    out[b] = {"predictions": len(r), "wrong_without_relatives": len(e), "different_images": int(e.pos.nunique()), "different_clusters": int(e.cluster.nunique()), "wrong_with_relatives": int(r.wrong_with.sum()), "wrong_without_by_network": e.groupby("network").size().to_dict()}
Path(sys.argv[5]).write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n"); print(json.dumps(out))
