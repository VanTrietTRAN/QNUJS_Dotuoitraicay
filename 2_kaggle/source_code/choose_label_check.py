# DG37 - builds the image list for the label check page (29 Dec 2026). No training.
# 83 images that all four 24-class models predict wrongly without relatives in training, mixed with 40 control images of a similar mix of labels that all four predict correctly.
# Run: python -B choose_label_check.py  ->  1_data/label_check_list.csv (without labels, goes into notebook 11) and 1_data/label_check_key.csv (do not open before the viewing is finished)
import csv, hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd
from original_hash import original_hash
sys.stdout.reconfigure(encoding="utf-8"); O = Path(__file__).resolve().parents[2]; R, L = O / "3_results", O / "1_data"; SEED_ID, N_CONTROLS = 20261229, 40


def load():
    """Table of the 12,538 scorings of related and control images of experiment 2, with the predictions of the four models: _with = has seen relatives, _without = has not."""
    nd = pd.read_csv(R / "notebook_3" / "images.csv", dtype=str); Z = np.load(L / "stage_cd" / "split_cd.npz"); ch = pd.read_csv(L / "stage_cd" / "scored_cd.csv"); category = sorted(nd.category.unique()); assert len(category) == 12
    y = 2 * nd.category.map({t: i for i, t in enumerate(category)}).to_numpy(int) + (nd.label == "Rotten").to_numpy(int); T = []
    M = dict(r18="stage_cd/pair{k:02d}__r18_24_aug__train{t}", cnx="stage_cd/pair{k:02d}__cnx_24_aug__train{t}", mbv2="stage_G/G3__{k:02d}__mbv2_24_aug__train{t}", r18b="stage_G/G4__{k:02d}__r18_24_aug__train{t}")
    for k in range(10):
        te = Z[f"{k:02d}__test"].astype(int); g = ch[ch.pair == k]; j = pd.Series(np.arange(len(te)), te)[g.pos].to_numpy(); X = (g.level == "X").to_numpy(); d = dict(pair=k, pos=g.pos.to_numpy(), level=g.level.to_numpy(), w=np.where(g.level == "without", 1., g.weights), y=y[g.pos])
        for m, p in M.items():
            a, b = (np.load(R / p.format(k=k, t=t) / "predictions.npz")["predicted"].astype(int)[j] for t in (1, 2)); d |= {m + "_1": a, m + "_2": b, m + "_wo": np.where(X, a, b), m + "_having": np.where(X, b, a)}
        T.append(pd.DataFrame(d))
    return nd, Z["cluster"], category, y, pd.concat(T, ignore_index=True), list(M)


if __name__ == "__main__":
    nd, cluster, category, y, D, M = load(); q = D[D.level != "without"]; wo = q[[m + "_wo" for m in M]].to_numpy(); s = (wo != q.y.to_numpy()[:, None]); wrong = np.unique(q.pos[s.all(1)]); assert (int(s.all(1).sum()), len(wrong)) == (94, 83)
    right = np.setdiff1d(np.unique(q.pos[~s.any(1)]), np.unique(q.pos[s.any(1)])); right = right[~np.isin(cluster[right], cluster[wrong])]; rng = np.random.default_rng(SEED_ID)   # control: never predicted wrongly by any model in any split, and no cluster shared with the 83 images
    ty = np.bincount(y[wrong], minlength=24) * N_CONTROLS / len(wrong); n = np.floor(ty).astype(int); n[np.argsort(-(ty - n), kind="stable")[:N_CONTROLS - n.sum()]] += 1; dc = np.concatenate([rng.choice(right[y[right] == c], n[c], replace=False) for c in range(24) if n[c]]); assert len(dc) == N_CONTROLS and len(np.unique(cluster[dc])) == N_CONTROLS
    v = np.r_[wrong, dc]; v = v[rng.permutation(len(v))]; code = [f"N{i + 1:03d}" for i in range(len(v))]; T = nd.loc[v]
    pd.DataFrame(dict(code=code, sha256=T.sha256.values, dataset=T.dataset.values, file=T.file.values)).to_csv(L / "label_check_list.csv", index=False, encoding="utf-8", lineterminator="\n")
    pd.DataFrame(dict(code=code, pos=v, group=np.where(np.isin(v, wrong), "always_wrong", "control"), category=T.category.values, label=T.label.values)).to_csv(L / "label_check_key.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(len(v), "image:", len(wrong), "always wrong,", len(dc), "control | list hash", original_hash(L / "label_check_list.csv"), "| by dataset", T.dataset.value_counts().to_dict())
