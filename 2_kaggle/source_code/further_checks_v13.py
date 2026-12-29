# DG37 - calculations to examine two reviews of draft v13. EXPLORATORY, written after all results were known. No training, no images needed.
# Run: python -B further_checks_v13.py  ->  3_results/numbers_further_checks_v13.json      (a few minutes, three parts in parallel)
# a: deletes images from the test set, measured in the SAME UNIT as the gain (one image per cluster, same weights). b: drops the control images with an SSCD match, keeping the total weight of every group (kind, label).
# c: checks the two halves of the supplied splits with SSCD. d: images that every network gets wrong without relatives (upper limit for the share of wrong labels).
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; CODE = Path(__file__).resolve().parent; sys.path.insert(0, str(CODE))
import dg37_stage1_analysis as pt, dg37_stage_cd as cd, dg37_stage_H as gh, analysis_stage_cd as pc, analysis_stage_G as pg
from dg37_stage1_analysis import pooled_pairs, t_corrected, brief

O = CODE.parents[1]; R = O / "3_results"; REP, SEED_ID, T = int(os.environ.get("DG37_REP", 10000)), 20261228, 7500; r3 = lambda v: round(float(v), 3)


def offset(w, keep, group):
    """Drops the rows not kept and scales the weights of the others so that the total weight of every group stays the same. A group with no rows left is lost (the lost share of the weight is returned as well)."""
    a, b = np.bincount(group, w), np.bincount(group, w * keep, len(np.bincount(group, w))); return w * keep * np.divide(a, b, out=np.zeros_like(a), where=b > 0)[group], 100 * a[b == 0].sum() / a.sum()


def draw(B, code, pair, cls, C):
    """B[t][k] = (row -> image in ma[k], sparse matrix). Returns {t: (resamples + 1, pairs, 2: Macro-F1 and accuracy)}. The clusters are drawn jointly for all pairs."""
    rng = np.random.default_rng(SEED_ID); F = {t: np.zeros((REP + 1, len(pair), 2), np.float32) for t in B}
    for a0 in range(0, REP + 1, 500):
        s = min(500, REP + 1 - a0); W = np.bincount((rng.integers(0, C, (s, C)) + np.arange(s)[:, None] * C).ravel(), minlength=s * C).reshape(s, C).astype(np.float32)
        if a0 == 0:
            W[0] = 1
        for j, k in enumerate(pair):
            Wk = W[:, code[k]].T
            for t in B:
                x = (B[t][k].T @ Wk).T; L = x.shape[1] // 3; F[t][a0:a0 + s, j, 0] = pc.macro(x, cls[t] if isinstance(cls, dict) else cls); F[t][a0:a0 + s, j, 1] = 100 * x[:, :L].sum(1) / np.maximum(x[:, 2 * L:].sum(1), 1e-9)
    return F


def short(v, ti=None):
    """v (resamples + 1, pair)."""
    return {"est": brief(pooled_pairs(v[:, :, None], SEED_ID + 1)[:, 0]), **({"t": t_corrected(v[0].astype(float), ti)} if ti else {})}


def exp3():
    nd, cluster, Z, scored, _ = pc.load(); P, pair, _ = pc.read(R / "stage_cd"); G, _, _ = pg.read(R / "stage_G"); S = np.load(R / "stage_F" / "sscd_similarity.npz"); y24 = cd.class_label(nd, 24); _, code = np.unique(cluster, return_inverse=True); C = code.max() + 1; cls = np.array(sorted(set.intersection(*[set(y24[scored.pos[scored.pair == k]]) for k in pair])))
    B, M, tally, loss, classes_left, wrong = {}, {}, {"related": [], "control": []}, [], [], []
    for k in pair:
        te = Z[f"{k:02d}__test"].astype(int); M[k] = code[te]; g = scored[scored.pair == k]; j = np.searchsorted(te, g.pos.values); assert (te[j] == g.pos.values).all(); m, w = g.level.values, g.weights.values.astype(float); dc = m == "without"; X = m == "X"; y = y24[te]; nh = y[j]
        i = np.searchsorted(S[f"exp3_{k}_pos"], g.pos.values); u, v = S[f"exp3_{k}_train1"][i] >= T, S[f"exp3_{k}_train2"][i] >= T; not_yet = np.where(X, u, v); tally["related"].append(not_yet[~dc].mean()); tally["control"].append((u | v)[dc].mean()); g_dc, g_rel = ~(u | v), ~not_yet
        w1 = np.zeros(len(g)); w1[dc], q = offset(np.ones(dc.sum()), g_dc[dc], nh[dc]); loss.append(q); w2 = np.zeros(len(g)); w2[~dc], q2 = offset(w[~dc], g_rel[~dc], nh[~dc]); orig = np.where(dc, 1., w)
        ct = set(cluster[np.setdiff1d(np.arange(len(nd)), te)].tolist()); rel_file = np.array([c in ct for c in cluster[te].tolist()]); cell = G["G2", k, "r18_24_aug", "ordinary"]["predicted"]; al = np.arange(len(te)); classes_left.append(len(set(y[~rel_file]) & set(cls)))
        added = lambda t, part: B.setdefault(t, {}).update({k: pc.tables(y, part, 24)})
        added("ordinary|file", [(al, cell, np.ones(len(te)))]); added("ordinary|file_delete", [(al[~rel_file], cell[~rel_file], np.ones((~rel_file).sum()))]); added("ordinary|cluster", [(j, cell[j], orig)]); added("ordinary|cluster_delete", [(j[dc], cell[j[dc]], orig[dc])])
        H4 = {"r18": (P[k, "r18_24_aug", 1], P[k, "r18_24_aug", 2]), "cnx": (P[k, "cnx_24_aug", 1], P[k, "cnx_24_aug", 2]), "mbv2": (G["G3", k, "mbv2_24_aug", 1]["predicted"], G["G3", k, "mbv2_24_aug", 2]["predicted"]), "r18b": (G["G4", k, "r18_24_aug", 1]["predicted"], G["G4", k, "r18_24_aug", 2]["predicted"])}
        wo = {t: np.where(X, a[j], b[j]) for t, (a, b) in H4.items()}; having = {t: np.where(X, b[j], a[j]) for t, (a, b) in H4.items()}; all_done = ~dc & np.all([wo[t] != nh for t in wo], 0); wrong.append([all_done.sum(), (~dc).sum(), *[(wo[t] != nh)[~dc].sum() for t in wo]]); w4 = np.where(dc, 0, w * ~all_done)
        for t in ("r18", "cnx"):
            a, b = (p[j] for p in H4[t])
            for name, wl, wd in (("orig", np.where(dc, 0, w), dc * 1.), ("drop_controls", np.where(dc, 0, w), w1), ("drop_both", w2, w1), ("drop_always_wrong", w4, dc * 1.)):
                for z, p in (("having", having[t]), ("without", wo[t])):
                    added(f"{t}|{name}|{z}", [(j[~dc], p[~dc], wl[~dc]), (j[dc], a[dc], .5 * wd[dc]), (j[dc], b[dc], .5 * wd[dc])])
            for name, s in (("dc_match", dc & ~g_dc), ("dc_unmatched", dc & g_dc)):
                added(f"{t}|{name}|1", [(j[s], a[s], np.ones(s.sum()))]); added(f"{t}|{name}|2", [(j[s], b[s], np.ones(s.sum()))])
    F = draw(B, M, pair, cls, C); ti = float(np.mean([len(Z[f"{k:02d}__test"]) / len(Z[f"{k:02d}__1"]) for k in pair])); D = lambda t, n, i=0: F[f"{t}|{n}|having"][..., i] - F[f"{t}|{n}|without"][..., i]; DEV = lambda n: (D("r18", n) + D("cnx", n)) / 2
    f = lambda a, i=0: F["ordinary|" + a][..., i]; output = {"check_orig": short(DEV("orig"), ti), "delete": {}}
    for i, t in ((0, "macro_f1"), (1, "accuracy")):
        d1, d2, dl = f("file", i) - f("file_delete", i), f("cluster", i) - f("cluster_delete", i), D("r18", "orig", i); output["delete"][t] = {"drop_by_file": short(d1), "drop_by_cluster": short(d2), "gain": short(dl), "file_minus_gain": short(d1 - dl), "cluster_minus_gain": short(d2 - dl), "score_[file,file_delete,cluster,cluster_delete]": [r3(f(a, i)[0].mean()) for a in ("file", "file_delete", "cluster", "cluster_delete")]}
    output |= {"n_classes_left_after_deletion": classes_left, "n_classes": len(cls), "percent_match_SSCD": {"related_in_other_set": r3(100 * np.mean(tally["related"])), "control_in_at_least_one_set": r3(100 * np.mean(tally["control"]))}, "drop_matched_controls": {"AVG24": short(DEV("drop_controls"), ti), "r18": short(D("r18", "drop_controls"), ti), "cnx": short(D("cnx", "drop_controls"), ti), "lost_weight_%": r3(np.mean(loss))}, "drop_both": {"AVG24": short(DEV("drop_both"), ti)}, "drop_images_every_net_wrong": {"AVG24": short(DEV("drop_always_wrong"), ti), "total_[image,scored_run,errors_each_net]": np.sum(wrong, 0).tolist()},
           "control_gap_between_sets_accuracy": {n: short((F[f"r18|{n}|1"][..., 1] - F[f"r18|{n}|2"][..., 1] + F[f"cnx|{n}|1"][..., 1] - F[f"cnx|{n}|2"][..., 1]) / 2) for n in ("dc_match", "dc_unmatched")}}
    return output


def exp1():
    nd, y, joined, P, X_ = pt.read_results(R / "notebook_3", R / "notebook_4"); q = X_["abc"][0].reset_index(drop=True); G, _, _ = pg.read(R / "stage_G"); S = np.load(R / "stage_F" / "sscd_similarity.npz"); Z = np.load(R / "notebook_3" / "split.npz"); _, code = np.unique(nd.cluster.values, return_inverse=True); C = code.max() + 1; pair = list(range(10)); B, M, loss, tally = {}, {}, [], []; lm = nd.category.astype("category").cat.codes.values * 2 + y
    for k in pair:
        g = q[q.pair == k]; pos, w, dc = g.pos.values.astype(int), g.weights.values.astype(float), (g.level == "without").values; M[k] = code[pos]; te = Z[f"test__{k:02d}"].astype(int); s = np.argsort(te); j = s[np.searchsorted(te[s], pos)]; assert (te[j] == pos).all(); s = np.argsort(S[f"exp1_{k}_pos"], kind="stable"); i = s[np.searchsorted(S[f"exp1_{k}_pos"][s], pos)]; assert (S[f"exp1_{k}_pos"][i] == pos).all()
        u, v = S[f"exp1_{k}_leaky"][i] >= T, S[f"exp1_{k}_clean"][i] >= T; g_dc = ~(u | v); tally.append([(u | v)[dc].mean(), v[~dc].mean()]); w1 = w.copy(); w1[dc], z = offset(w[dc], g_dc[dc], lm[pos][dc]); loss.append(z); w2 = w1.copy(); w2[~dc], _ = offset(w[~dc], ~v[~dc], lm[pos][~dc]); al = np.arange(len(pos))
        for c in pt.CH5:
            cell = G["G1", k, c.replace(" ", "__"), "ordinary"]["predicted"][j]; leaky, sa = P["abc", k, "leaky", c][joined[pos]], P["abc", k, "clean", c][joined[pos]]
            for t, p, x in (("ordinary", cell, w), ("ordinary_delete", cell, w * dc), ("orig|leaky", leaky, w), ("orig|clean", sa, w), ("drop_controls|leaky", leaky, w1), ("drop_controls|clean", sa, w1), ("drop_both|leaky", leaky, w2), ("drop_both|clean", sa, w2)):
                B.setdefault(f"{c}|{t}", {})[k] = pc.tables(y[pos], [(al, p, x)], 2)
    F = draw(B, M, pair, np.arange(2), C); T4 = lambda t: np.mean([F[f"{c}|{t}"][..., 0] for c in pt.CH5[:4]], 0); T5 = lambda t: F[f"{pt.CH5[4]}|{t}"][..., 0]; ti = json.loads((R / "notebook_4" / "results_stage1.json").read_text(encoding="utf-8"))["abc"]["ratio_test_train"]; output = {"percent_match_SSCD_[control_at_least_one_set,related_clean_set]": [r3(100 * z) for z in np.mean(tally, 0)], "lost_control_weight_%": r3(np.mean(loss))}
    for n, f in (("AVG4", T4), ("full_network", T5)):
        d, x = f("orig|leaky") - f("orig|clean"), f("ordinary") - f("ordinary_delete"); output[n] = {"gain": short(d, ti), "drop_by_cluster": short(x), "cluster_minus_gain": short(x - d), "drop_matched_controls": short(f("drop_controls|leaky") - f("drop_controls|clean"), ti), "drop_both": short(f("drop_both|leaky") - f("drop_both|clean"), ti)}
    return output


def stage_h():
    nd, cluster, Z, scored3, _ = pc.load(); S = np.load(R / "stage_F" / "sscd_similarity.npz"); a, b, d = (S[t].astype(int) for t in ("sscd_a", "sscd_b", "sscd")); category = nd.category.values; g = (d >= T) & (category[a] == category[b]); a, b = np.r_[a[g], b[g]], np.r_[b[g], a[g]]; n = len(nd); match = lambda tr: np.isin(np.arange(n), a[np.isin(b, tr)])
    # checks the way of counting against the known number of experiment 3 (11.39%)
    m3 = [];
    for k in range(10):
        q = scored3[(scored3.pair == k) & (scored3.level != "without")]; k1, k2 = match(Z[f"{k:02d}__1"]), match(Z[f"{k:02d}__2"]); X = q.level.values == "X"; m3.append(np.where(X, k1[q.pos.values], k2[q.pos.values]))
    output = {"check_exp3_%": r3(100 * np.concatenate(m3).mean())}; H = np.load(O / "1_data" / "stage_h" / "split_h.npz"); scored = pd.read_csv(O / "1_data" / "stage_h" / "scored_h.csv")
    for dataset in "BA":
        te = np.unique(H[f"{dataset}__orig_test_file"]); y_, K = gh.label(nd, H, ("H1", dataset, 0, "", "")); y = y_[te]; q = scored[scored.dataset == dataset]; L = np.array(sorted(set(y_[q.pos]))); _, cm = np.unique(cluster[te], return_inverse=True); B, tl = {}, []; loss = []
        for r in range(gh.N_CHANGED):
            g = q[q.repeat == r]; j = np.searchsorted(te, g.pos.values); w = g.weights.values.astype(float); X = g.level.values == "X"; k1, k2 = (match(H[f"{dataset}{r}__{z}"])[g.pos.values] for z in "12"); not_yet, already = np.where(X, k1, k2), np.where(X, k2, k1); tl.append([already.mean(), not_yet.mean()]); ws, z = offset(w, ~not_yet, y[j]); loss.append(z); by = g.variant.values == "byte"
            for m in gh.NET:
                p1, p2, pg_ = (np.load(R / "stage_H" / gh.run_name("H1", dataset, r, m, t) / "predictions.npz")["predicted"].astype(int)[j] for t in ("1", "2", "orig")); having, wo = np.where(X, p2, p1), np.where(X, p1, p2)
                for t, p, x in (("having", having, w), ("without", wo, w), ("having|clean", having, ws), ("without|clean", wo, ws), ("ordinary", pg_, w), ("ordinary_delete", pg_, w * ~by)):
                    B.setdefault(f"{m}|{t}", {})[r] = pc.tables(y, [(j, p, x)], K)
        F = draw(B, {r: cm for r in range(gh.N_CHANGED)}, range(gh.N_CHANGED), L, cm.max() + 1); avg = lambda t, i: np.mean([F[f"{m}|{t}"][..., i] for m in gh.NET], 0)
        output[dataset] = {"match_SSCD_%_[set_with,set_without]": [r3(100 * z) for z in np.mean(tl, 0)], "gain": short(avg("having", 0) - avg("without", 0)), "gain_unmatched_images": short(avg("having|clean", 0) - avg("without|clean", 0)), "score_without_unmatched_images": r3(avg("without|clean", 0)[0].mean()), "lost_weight_%": r3(np.mean(loss))}
        if dataset == "B":
            x, d = avg("ordinary", 1) - avg("ordinary_delete", 1), avg("having", 1) - avg("without", 1); output[dataset] |= {"delete_by_cluster_accuracy": short(x), "gain_accuracy": short(d), "cluster_minus_gain": short(x - d)}
    return output


def work(t):
    return globals()[t]()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); V = ("exp1", "exp3", "stage_h")
    with ProcessPoolExecutor(3) as ex:
        output = {"note": "Exploratory, written after all results were known. [estimate, lower, upper limit of the 95% interval], percentage points.", **dict(zip(V, ex.map(work, V)))}
    if REP == 10000:
        (R / "numbers_further_checks_v13.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=0))
