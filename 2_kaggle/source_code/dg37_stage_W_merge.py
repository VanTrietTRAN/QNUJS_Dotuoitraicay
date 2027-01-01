# DG37, stage W - joins the outputs of the divided data sessions (F in two halves, S, X) into one folder, as if one session had done all the work.
# Run: python -B dg37_stage_W_merge.py <output folder> <folder of session 1> <folder of session 2> ...
import json, shutil, sys
from pathlib import Path

import pandas as pd

O, D = Path(sys.argv[1]), [Path(x) for x in sys.argv[2:]]; O.mkdir(parents=True, exist_ok=True); S = [json.loads((d / "summary_W_data.json").read_text()) for d in D]
for key in ("image_list_hash", "detector_hash", "files", "distinct_images"):
    assert len({json.dumps(s[key], sort_keys=True) for s in S}) == 1, f"the sessions differ in {key}"
assert len({(d / "images_W.csv").read_bytes() for d in D}) == 1, "the sessions list different images"
x = pd.concat([pd.read_csv(d / "compared_pairs_W.csv.gz") for d in D], ignore_index=True); g = x.groupby(["a", "b"]); spread = float((g.score.max() - g.score.min()).max()); assert spread < 1e-3, f"a pair compared twice has two scores ({spread})"
bits = pd.concat([x[["a", "b"]], *[((x.having & h) > 0).rename(h) for h in (1, 2, 16, 64)]], axis=1).groupby(["a", "b"])[[1, 2, 16, 64]].any(); having = sum(bits[h].astype(int) * h for h in bits.columns); m = g.first().drop(columns="having"); m.insert(0, "having", having); m = m.reset_index()
m.to_csv(O / "compared_pairs_W.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}); shutil.copyfile(D[0] / "images_W.csv", O / "images_W.csv"); out = {}
for s in S:
    out.update({k: v for k, v in s.items() if k not in ("part", "minutes")})
nd = pd.read_csv(O / "images_W.csv", usecols=["dataset"]).dataset.values; near = m.score.where(m.common_part >= .35, 0); first = pd.Series(nd[m.a.values], index=m.index)          # shares and counts over all pairs, because F was compared in two sessions
for b in "FS":
    for h, name in ((16, "other_kind"), (64, "self_made"), (2, "nearest_in_A_B_C")):
        g = near[(first == b) & ((m.having & h) > 0)]; out[f"{b}_{name}"] = {"pairs": len(g), **{f"share_from_{c}": round(float((g >= c).mean()), 5) for c in (.5, .8, .92)}}
    for lo, hi in ((.8, 1.1), (.65, .8), (.5, .65), (.35, .5)):
        out[f"{b}_pairs_{lo}"] = int(((first == b) & ((m.having & 1) > 0) & (near >= lo) & (near < hi)).sum())
t = pd.concat([pd.read_csv(d / "self_made_W.csv") for d in D], ignore_index=True)
if "found_original" in t:
    t = t[t.found_original.notna()].drop_duplicates("pos").sort_values("pos"); t.to_csv(O / "self_made_W.csv", index=False); out["found_original"] = t.groupby("dataset").found_original.mean().round(4).to_dict()
out["sessions"] = [{"part": s["part"], "minutes": s["minutes"]} for s in S]; out["pairs_compared"] = len(m); (O / "summary_W_data.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)); print("pairs listed", len(x), "distinct", len(m))
