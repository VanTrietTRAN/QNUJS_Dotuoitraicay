# DG37 - calculations to examine three reviews of draft v18 (29 Dec 2026). EXPLORATORY, written after all results were known. No training, no images needed.
# Run: python -B further_checks_v18.py  ->  3_results/numbers_further_checks_v18.json      (a few minutes, several parts in parallel)
# bitter_gourd: why the two bitter gourd classes are not scored. Counts the original photographs by FILE NAME, without a detector.
# clean_control: deletion against gain as in further_checks_v17, but also without the control images for which SSCD finds a similar image in at least one training set (weights rebalanced by kind x label).
# certain: certain copies only. The six classes of dataset A (apple, banana, orange), related images linked by FILE NAME, control images from the same six classes. No detector is used to select the related images.
# label: how much gain is left if the images misclassified by one to three networks also had wrong labels at the rate of the 83 checked images. Assumes that the correct label is the class predicted by most networks WITHOUT relatives.
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; CODE = Path(__file__).resolve().parent; sys.path.insert(0, str(CODE))
import further_checks_v17 as k17
from choose_label_check import L, R

T, r2, M4 = 7500, lambda v: round(float(v), 3), ("r18", "cnx", "mbv2", "vit")


def bitter_gourd(_):
    nd = pd.read_csv(R / "notebook_3" / "images.csv", dtype=str); cluster = np.load(L / "stage_cd" / "split_cd.npz")["cluster"]; b = (nd.category == "BitterGourd").to_numpy(); output = {"image": int(b.sum())}
    for n in ("Fresh", "Rotten"):
        s = b & (nd.label == n).to_numpy(); t = nd.cluster_name[s].value_counts(); c = pd.Series(cluster[s]).value_counts(); dup = pd.DataFrame({"t": nd.cluster_name[s].to_numpy(), "c": cluster[s]}).drop_duplicates(); output[n] = {"image": int(s.sum()), "original_by_name": len(t), "copies_per_original": [int(t.min()), int(t.max())], "cluster": len(c), "one_original_per_cluster": bool(len(dup) == len(t) == len(c)), "smallest_cluster_%": r2(100 * c.min() / s.sum())}
    output["original_images"] = sum(output[n]["original_by_name"] for n in ("Fresh", "Rotten")); return output


def delete(D, cluster, m, cls, ti, r, w):
    """Drop and gain on the paired models, in accuracy and Macro-F1; w is the weight of every row."""
    pair = sorted(D.pair.unique()); dc = [(m + "_1", .5 * w * ~r), (m + "_2", .5 * w * ~r)]; f = lambda cols, variant: k17.tally(D, cluster, pair, cols, variant); output = {"related_and_control_images_per_pair": [r2(sum((r & (w > 0) & (D.pair == k)).sum() for k in pair) / len(pair)), r2(sum((~r & (w > 0) & (D.pair == k)).sum() for k in pair) / len(pair))]}
    for name, variant in (("macro_f1", cls), ("accuracy", "acc")):
        a, b, c = f([(m + "_having", w * r), *dc], variant), f([(m + "_wo", w * r), *dc], variant), f(dc, variant); g, t = a - c, a - b; output[name] = {"before_deletion": r2(a[0].mean()), "after_deletion": r2(c[0].mean()), "drop": k17.brief(g), "gain": k17.brief(t, ti), "drop_minus_gain": k17.brief(g - t, ti), "quotient": r2(g[0].mean() / t[0].mean())}
    output["right_on_related_images_when_unseen"] = r2(f([(m + "_wo", w * r)], "acc")[0].mean()); output["right_on_control_images"] = r2(f(dc, "acc")[0].mean()); return output


def get(m):
    nd, cluster, D, cls, ti = k17.tables(); D = D[D.pair.isin(range(5 if m == "vit" else 10))].reset_index(drop=True); return nd, cluster, D, cls, ti, (D.level != "without").to_numpy(), D.w.to_numpy(float)


def dc_clean(m):
    nd, cluster, D, cls, ti, r, w = get(m); S = np.load(R / "stage_F" / "sscd_similarity.npz"); match = np.zeros(len(D), bool); group = D.y.to_numpy(); w2 = w.copy()
    for k in D.pair.unique():
        s = np.flatnonzero(D.pair == k); i = np.searchsorted(S[f"exp3_{k}_pos"], D.pos.to_numpy()[s]); assert (S[f"exp3_{k}_pos"][i] == D.pos.to_numpy()[s]).all(); match[s] = (S[f"exp3_{k}_train1"][i] >= T) | (S[f"exp3_{k}_train2"][i] >= T); d = s[~r[s]]; keep = d[~match[d]]; a, b = np.bincount(group[d], w[d], 24), np.bincount(group[keep], w[keep], 24); w2[d] = 0; w2[keep] = w[keep] * (a / np.maximum(b, 1e-9))[group[keep]]; assert (b[a > 0] > 0).all()
    return {"control_matched_by_SSCD_%": r2(100 * match[~r].mean()), **delete(D, cluster, m, cls, ti, r, w2)}


def certain(m):
    nd, cluster, D, cls, ti, r, w = get(m); category = sorted(nd.category.unique()); after = [2 * category.index(q) + i for q in ("Apple", "Banana", "Orange") for i in (0, 1)]; ch = pd.read_csv(L / "stage_cd" / "scored_cd.csv"); name = pd.Series(ch.same_name.to_numpy(), pd.MultiIndex.from_arrays([ch.pair, ch.pos])).loc[list(zip(D.pair, D.pos))].to_numpy() == 1
    s = np.isin(D.y.to_numpy(), after) & (name | ~r); D, r, w = D[s].reset_index(drop=True), r[s], w[s]; return delete(D, cluster, m, np.array(after), ti, r, w)


def label(_):
    nd, cluster, D, cls, ti = k17.tables(); r = (D.level != "without").to_numpy(); w = D.w.to_numpy(float); y = D.y.to_numpy(); K = D.pair.to_numpy(); pos = D.pos.to_numpy(); P = np.stack([D[m + "_wo"].to_numpy() for m in ("r18", "cnx", "mbv2", "r18b")], 1); wrong = (P != y[:, None]).sum(1) * r; wo = pd.read_csv(L / "label_check_key.csv"); view = [pd.read_csv(R / "label_check" / f"label_check_{n}.csv").set_index("code").loc[wo.code] for n in ("person_1", "person_2")]
    a, b = view; category = sorted(nd.category.unique()); cols_q = [c for c in a.columns if "category" in c][0]; certain_ = (a.state.to_numpy() == b.state.to_numpy()) & (a[cols_q].to_numpy() == b[cols_q].to_numpy()) & (a.state.to_numpy() != "Unsure"); new = {}
    for i in np.flatnonzero(certain_):
        q, t = a[cols_q].iloc[i], a.state.iloc[i]
        if q in category and t in ("Fresh", "Rotten") and (q, t) != (wo.category[i], wo.label[i]):
            new[int(wo.pos[i])] = 2 * category.index(q) + (t == "Rotten")

    def rise(yy):
        output = []
        for k in range(10):
            s = K == k; F = []
            for m in ("r18", "cnx"):
                for name in ("_having", "_wo"):
                    tp, sample = np.zeros(24), np.zeros(24)
                    for c, h in ((m + name, w * r), (m + "_1", .5 * w * ~r), (m + "_2", .5 * w * ~r)):
                        p = D[c].to_numpy()[s]; h = h[s]; tp += np.bincount(yy[s], h * (p == yy[s]), 24); sample += np.bincount(yy[s], h, 24) + np.bincount(p, h, 24)
                    F.append(200 * np.mean((tp / np.maximum(sample, 1e-9))[cls]))
            output.append((F[0] - F[1] + F[2] - F[3]) / 2)
        return float(np.mean(output))

    y1 = y.copy()
    for v, c in new.items():
        y1[pos == v] = c
    cand = np.unique(pos[(wrong >= 1) & (wrong <= 3) & ~np.isin(pos, wo.pos)]); predicted_class = {}
    for v in cand:
        z = P[(pos == v) & r].ravel(); z = z[z != y[pos == v][0]]; predicted_class[v] = np.bincount(z, minlength=24).argmax()
    rng = np.random.default_rng(20270101); output = {"label_corrected_by_two_viewers": len(new), "orig": r2(rise(y)), "fix_viewed_images": r2(rise(y1)), "images_1_to_3_nets_wrong_unviewed": len(cand)}
    for name, ratio in (("share_as_viewed_group_19_of_83", 19 / 83), ("with_unclear_images_37_of_83", 37 / 83)):
        v_ = []
        for _ in range(int(os.environ.get("DG37_REPEAT", 100))):
            y2 = y1.copy(); choose = set(cand[rng.random(len(cand)) < ratio]); g = np.isin(pos, list(choose)); y2[g] = [predicted_class[v] for v in pos[g]]; v_.append(rise(y2))
        output[name] = [r2(np.mean(v_)), r2(np.min(v_)), r2(np.max(v_))]
    return output


def work(v):
    return globals()[v[0]](v[1])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); V = [("bitter_gourd", None), ("label", None)] + [(t, m) for t in ("dc_clean", "certain") for m in M4]
    with ProcessPoolExecutor(4) as ex:
        results_dir = dict(zip(V, ex.map(work, V)))
    output = {"note": "Exploratory, written after all results were known. [estimate, lower, upper limit of the 95% interval], percentage points.", "bitter_gourd": results_dir["bitter_gourd", None], "label": results_dir["label", None], **{t: {m: results_dir[t, m] for m in M4} for t in ("dc_clean", "certain")}}
    if k17.REP == 10000:
        (R / "numbers_further_checks_v18.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(output["bitter_gourd"], ensure_ascii=False)); print(json.dumps(output["label"], ensure_ascii=False))
    for t in ("dc_clean", "certain"):
        for m in M4:
            x = output[t][m]; print(t, m, {k: v for k, v in x.items() if not isinstance(v, dict)}); [print("   ", z, x[z]) for z in ("macro_f1", "accuracy")]
