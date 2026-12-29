# DG37 - calculations to examine three reviews of draft v17 (29 Dec 2026). EXPLORATORY, written after all results were known. No training, no images needed.
# Run: python -B further_checks_v17.py  ->  3_results/numbers_further_checks_v17.json      (a few minutes, several parts in parallel)
# delete_paired: drop when images with relatives are deleted, computed ON THE TWO PAIRED TRAINING SETS (not on ordinary models trained on more images), for every 24-class network.
#   Score as under a random split = related images scored by the model that HAS seen relatives, control images by the mean of the two models. Deletion = only the control images are left.
#   In accuracy: drop - gain = w x (accuracy on related images WITHOUT relatives seen - accuracy on control images), where w is the weight of the related images. This identity is exact; the code checks it.
#   General case (the remaining images may still have relatives): drop - gain = w x (a_deleted - a_rest) - gain left on the images not deleted; a is computed with models that have NOT seen relatives. dataset_B uses this form (only identical files are deleted).
# dataset_B: supplied split of dataset B, computed on the paired models. paper_34: applies the identity to the published numbers of Kesimal and Ozcan (Section 4.1 of their paper, reference model, seed 42).
# some_networks: share of the gain that comes from images misclassified by 0, 1, 2, 3 or all 4 networks without relatives (the label check covers only the group of all 4).
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; CODE = Path(__file__).resolve().parent; sys.path.insert(0, str(CODE))
from choose_label_check import L, R, load
from dg37_stage1_analysis import t_corrected

REP, SEED_ID = int(os.environ.get("DG37_REP", 10000)), 20261231; r2 = lambda v: round(float(v), 3); NET = ("r18", "cnx", "mbv2", "r18b", "vit")


def tables():
    nd, cluster, category, y, D, M = load(); cls = np.array(sorted(set.intersection(*[set(g.y) for _, g in D.groupby("pair")]))); Z = np.load(L / "stage_cd" / "split_cd.npz"); X = (D.level == "X").to_numpy()
    for t in "12":
        D["vit_" + t] = -1
    for k in range(5):                                                           # stage V has only five splits
        s = np.flatnonzero((D.pair == k).to_numpy()); te = Z[f"{k:02d}__test"].astype(int); j = pd.Series(np.arange(len(te)), te)[D.pos.to_numpy()[s]].to_numpy()
        for t in "12":
            D.loc[D.index[s], "vit_" + t] = np.load(R / "stage_V" / f"pair{k:02d}__vit_24_aug__train{t}" / "predictions.npz")["predicted"].astype(int)[j]
    D["vit_wo"], D["vit_having"] = np.where(X, D.vit_1, D.vit_2), np.where(X, D.vit_2, D.vit_1); ti = float(np.mean([len(Z[f"{k:02d}__test"]) / len(Z[f"{k:02d}__1"]) for k in range(10)])); return nd, cluster, D, cls, ti


def tally(D, cluster, pair, cols, variant):
    """cols: list of (column name, weight of every row). Returns (resamples + 1, pairs): Macro-F1 (over the given classes) or accuracy (%)."""
    _, code = np.unique(cluster[D.pos.to_numpy()], return_inverse=True); C = code.max() + 1; rng = np.random.default_rng(SEED_ID); y = D.y.to_numpy(); K = D.pair.to_numpy(); T = []; output = np.zeros((REP + 1, len(pair)), np.float32)
    for k in pair:
        s = np.flatnonzero(K == k); i = np.arange(len(s)); tp, th, measure = (np.zeros((len(s), 24), np.float32) for _ in range(3))
        for name, h in cols:
            p, hh = D[name].to_numpy()[s], h[s]; np.add.at(tp, (i, y[s]), hh * (p == y[s])); np.add.at(th, (i, y[s]), hh); np.add.at(measure, (i, p), hh)
        T.append((code[s], tp, th, measure))
    for a in range(0, REP + 1, 500):
        b = min(REP + 1, a + 500); W = np.bincount((rng.integers(0, C, (b - a, C)) + np.arange(b - a)[:, None] * C).ravel(), minlength=(b - a) * C).reshape(b - a, C).astype(np.float32)
        if a == 0:
            W[0] = 1
        for j, (m, tp, th, measure) in enumerate(T):
            w = W[:, m]; x, t = w @ tp, w @ th
            if isinstance(variant, str):
                output[a:b, j] = 100 * x.sum(1) / t.sum(1)
            else:
                g = t + w @ measure; output[a:b, j] = 200 * np.divide(x, g, out=np.zeros_like(x), where=g > 0)[:, variant].mean(1)
    return output


def brief(v, ti=None):
    n = v.shape[1]; i = np.random.default_rng(SEED_ID + 1).integers(0, n, (len(v) - 1, n)); q = np.percentile(np.take_along_axis(v[1:], i, 1).mean(1), [2.5, 97.5]); output = [r2(v[0].mean()), r2(q[0]), r2(q[1])]; return {"est": output, "t": t_corrected(v[0].astype(float), ti), "n_pairs_positive": int((v[0] > 0).sum())} if ti else output


def delete_paired(m):
    nd, cluster, D, cls, ti = tables(); pair = list(range(5 if m == "vit" else 10)); D = D[D.pair.isin(pair)].reset_index(drop=True); r = (D.level != "without").to_numpy(); w = D.w.to_numpy(float); dc = [(m + "_1", .5 * w * ~r), (m + "_2", .5 * w * ~r)]; output = {"n_splits": len(pair), "share_related_%": r2(100 * np.mean([w[r & (D.pair == k)].sum() / w[D.pair == k].sum() for k in pair]))}
    for name, variant in (("macro_f1", cls), ("accuracy", "acc")):
        f = lambda cols: tally(D, cluster, pair, cols, variant); before, clean, after = f([(m + "_having", w * r), *dc]), f([(m + "_wo", w * r), *dc]), f(dc); g, t = before - after, before - clean
        output[name] = {"before_deletion": r2(before[0].mean()), "after_deletion": r2(after[0].mean()), "without_relatives": r2(clean[0].mean()), "drop": brief(g, ti), "gain": brief(t, ti), "drop_minus_gain": brief(g - t, ti), "quotient": r2(g[0].mean() / t[0].mean())}
    rel, acc = tally(D, cluster, pair, [(m + "_wo", w * r)], "acc"), tally(D, cluster, pair, dc, "acc"); d = rel - acc; ti_w = np.array([w[r & (D.pair == k)].sum() / w[D.pair == k].sum() for k in pair]); output["right_on_related_images_when_unseen"], output["right_on_control_images"], output["difficulty_gap"] = r2(rel[0].mean()), r2(acc[0].mean()), brief(d, ti)
    a = f([(m + "_having", w * r), *dc])[0] - f(dc)[0]; b = f([(m + "_having", w * r), *dc])[0] - f([(m + "_wo", w * r), *dc])[0]; assert np.abs((a - b) - ti_w * d[0]).max() < 1e-3, "the identity does not hold"
    ok = nd.category.to_numpy()[D.pos] != "Okra"; E = D[ok].reset_index(drop=True); re, we = (E.level != "without").to_numpy(), E.w.to_numpy(float); easy = [(m + "_1", .5 * we * ~re), (m + "_2", .5 * we * ~re)]; okra = sorted(nd.category.unique()).index("Okra"); g20 = lambda cols, variant: tally(E, cluster, pair, cols, variant)[0].mean(); output["drop_okra_ratio"] = {}
    for name, variant in (("macro_f1", np.array([c for c in cls if c // 2 != okra])), ("accuracy", "acc")):
        t0 = g20([(m + "_having", we * re), *easy], variant); output["drop_okra_ratio"][name] = [r2(t0 - g20(easy, variant)), r2(t0 - g20([(m + "_wo", we * re), *easy], variant)), r2((t0 - g20(easy, variant)) / (t0 - g20([(m + "_wo", we * re), *easy], variant)))]
    y = D.y.to_numpy(); s_having, s_wo = (D[m + "_having"].to_numpy() != y), (D[m + "_wo"].to_numpy() != y); s_dc = ((D[m + "_1"].to_numpy() != y) * 1. + (D[m + "_2"].to_numpy() != y)) / 2; total_without, total_with = (w * np.where(r, z, s_dc) for z in (s_wo, s_having)); output["masked_errors_%"] = {"above_related_images": r2(100 * (1 - s_having[r].sum() / s_wo[r].sum())), "per_scored_image": r2(100 * (1 - total_with.sum() / total_without.sum()))}; return output


def some_networks(_):
    """Two reviews say that only the labels of images missed by all four networks were checked. This measures the share of the gain that comes from images misclassified by 1, 2, 3 or 4 networks without relatives (mean of ResNet18 and ConvNeXt-Tiny, by number of corrected errors)."""
    nd, cluster, D, cls, ti = tables(); q = D[D.level != "without"]; y = q.y.to_numpy(); n = sum((q[m + "_wo"].to_numpy() != y).astype(int) for m in ("r18", "cnx", "mbv2", "r18b")); w = q.w.to_numpy(float); s = sum(((q[m + "_having"].to_numpy() == y) * 1. - (q[m + "_wo"].to_numpy() == y)) for m in ("r18", "cnx")) / 2; output = {}
    for k in range(5):
        i = n == k; output[f"{k}_net_wrong"] = {"run": int(i.sum()), "image": int(q.pos[i].nunique()), "contribution_accuracy_gain_%": r2(100 * (w * s)[i].sum() / (w * s).sum())}
    return output


def dataset_B(_):
    """Deletes identical files from the supplied test folder of dataset B, computed on the paired models (five halvings x two networks)."""
    import dg37_stage_H as gh
    nd = pd.read_csv(R / "notebook_3" / "images.csv", dtype=str); cluster = np.load(L / "stage_cd" / "split_cd.npz")["cluster"]; H = np.load(L / "stage_h" / "split_h.npz"); q = pd.read_csv(L / "stage_h" / "scored_h.csv"); q = q[q.dataset == "B"]; te = np.unique(H["B__orig_test_file"]); y = gh.label(nd, H, ("H1", "B", 0, "", ""))[0][te]; _, cm = np.unique(cluster[te], return_inverse=True); C = cm.max() + 1; rng = np.random.default_rng(SEED_ID); W = np.bincount((rng.integers(0, C, (REP + 1, C)) + np.arange(REP + 1)[:, None] * C).ravel(), minlength=(REP + 1) * C).reshape(REP + 1, C).astype(np.float32); W[0] = 1; S = {}
    for r in range(gh.N_CHANGED):
        g = q[q.repeat == r]; j = np.searchsorted(te, g.pos.values); w = g.weights.values.astype(float); X = g.level.values == "X"; by = g.variant.values == "byte"
        for m in gh.NET:
            a, b = (np.load(R / "stage_H" / gh.run_name("H1", "B", r, m, t) / "predictions.npz")["predicted"].astype(int)[j] for t in "12"); d = {"having": np.where(X, b, a) == y[j], "wo": np.where(X, a, b) == y[j]}
            for n, s in (("delete", by), ("rest", ~by), ("all_done", by | True)):
                u = W @ np.bincount(cm[j], w * s, C).astype(np.float32); S.setdefault((n, "w"), []).append(u)
                for t in d:
                    S.setdefault((n, t), []).append(100 * (W @ np.bincount(cm[j], w * s * d[t], C).astype(np.float32)) / u)
    S = {k: np.stack(v, 1).reshape(REP + 1, gh.N_CHANGED, 2).mean(2) for k, v in S.items()}; w = S["delete", "w"] / S["all_done", "w"]; g, t = S["all_done", "having"] - S["rest", "having"], S["all_done", "having"] - S["all_done", "wo"]; store, rest = S["delete", "wo"] - S["rest", "wo"], S["rest", "having"] - S["rest", "wo"]; assert abs((g - t - w * store + rest)[0]).max() < .02, "the identity does not hold"
    return {"share_deleted_%": r2(100 * w[0].mean()), "right_on_deleted_images_when_unseen": r2(S["delete", "wo"][0].mean()), "right_on_remaining_images_when_unseen": r2(S["rest", "wo"][0].mean()), "difficulty_gap": brief(store), "gain_left_on_remaining_images": brief(rest), "before_deletion": r2(S["all_done", "having"][0].mean()), "after_deletion": r2(S["rest", "having"][0].mean()), "drop": brief(g), "gain": brief(t), "drop_minus_gain": brief(g - t), "drop_if_remaining_images_lose_relatives": brief(S["all_done", "having"] - S["rest", "wo"])}


def skin_lesion_study():
    n1, n2, a1, a0, c1, c0 = 614, 390, 91.9, 72.3, 87.7, 88.7; w = n1 / (n1 + n2); before, clean = w * a1 + (1 - w) * c1, w * a0 + (1 - w) * c0; return {"share_deleted_%": r2(100 * w), "before_deletion": r2(before), "after_deletion": c1, "without_relatives": r2(clean), "drop": r2(before - c1), "gain": r2(before - clean), "drop_minus_gain": r2(clean - c1), "from_identity": r2(w * (a0 - c0) - (c1 - c0)), "difficulty_gap": r2(a0 - c0), "gain_left_on_remaining_images": r2(c1 - c0)}


def work(v):
    return globals()[v[0]](v[1])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); V = [("delete_paired", m) for m in NET] + [("some_networks", None), ("dataset_B", None)]
    with ProcessPoolExecutor(3) as ex:
        results_dir = list(ex.map(work, V))
    output = {"note": "Exploratory, written after all results were known. Second experiment, 24 classes. [estimate, lower, upper limit of the 95% interval], percentage points.", "delete_paired": dict(zip(NET, results_dir[:5])), "some_networks": results_dir[5], "dataset_B": results_dir[6], "skin_lesion_study": skin_lesion_study()}
    if REP == 10000:
        (R / "numbers_further_checks_v17.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    for m in NET:
        x = output["delete_paired"][m]; print(m, x["share_related_%"], x["right_on_related_images_when_unseen"], x["right_on_control_images"], x["difficulty_gap"], x["masked_errors_%"], x["drop_okra_ratio"]); [print("   ", t, x[t]) for t in ("macro_f1", "accuracy")]
    [print(t, json.dumps(output[t], ensure_ascii=False)) for t in ("some_networks", "dataset_B", "skin_lesion_study")]
