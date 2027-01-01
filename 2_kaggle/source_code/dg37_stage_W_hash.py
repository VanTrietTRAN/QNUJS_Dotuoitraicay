# DG37, stage W, hash step: pHash and dHash of the two new datasets with the functions and limits of the hash experiment (pHash at most 5 bits, dHash at most 8 bits, eight orientations). Only used to ask what a study would delete if it searched with hashes. No training, no GPU.
import json, os
from pathlib import Path

import numpy as np
import pandas as pd

import dg37_data as du
from concurrent.futures import ProcessPoolExecutor

INP, OUT = Path(os.environ.get("DG37_INP", "/kaggle/input")), Path(os.environ.get("DG37_OUT", "/kaggle/working")) / "stage_W_hash"


def one(p):
    return du.sha256_file(p), du.read_hash_image(p)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); s = {}
    for b, name in (("F", "Processed Images_Fruits"), ("S", "Augmented Image")):
        root = next(Path(d) / name for d, ds, _ in os.walk(INP) if name in ds); P = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png") and "Mixed" not in str(p.relative_to(root)))
        with ProcessPoolExecutor(os.cpu_count()) as ex:
            r = list(ex.map(one, map(str, P), chunksize=50))
        bad = [str(p) for p, (_, h) in zip(P, r) if isinstance(h, str)]; t = pd.DataFrame({"sha256": [x[0] for x in r], "h": [x[1] for x in r]}); t = t[[not isinstance(h, str) for h in t.h]].drop_duplicates("sha256").reset_index(drop=True)
        x = du.pair_near_duplicate(np.array(t.h.tolist(), dtype=np.uint64)); x["sha_a"], x["sha_b"] = t.sha256.values[x.i.values], t.sha256.values[x.j.values]; x.drop(columns=["i", "j"]).to_csv(OUT / f"hash_pairs_{b}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        s[b] = {"files": len(P), "distinct": len(t), "unreadable": len(bad), "pairs": len(x), "images_with_a_hash_match": int(len(set(x.sha_a) | set(x.sha_b)))}; print(s[b], flush=True)
    (OUT / "summary_W_hash.json").write_text(json.dumps(s, indent=1)); print("STAGE W HASH DONE")
