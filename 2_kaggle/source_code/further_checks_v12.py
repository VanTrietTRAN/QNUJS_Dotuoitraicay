# DG37 - additional calculations to examine two reviews of draft v12. EXPLORATORY, written after all results were known. No training, no images needed.
# Run: python -B further_checks_v12.py [a] [b] [c] [d]   (nothing = all four parts)  ->  3_results/numbers_further_checks_v12.json
#   a: Table 2 recomputed for three ways of identifying relatives    b: supplied splits of datasets A and B    c: gain on the six classes of dataset A alone, linked by file name    d: noise of Experiment 1, Delta_o against Delta, upper limit of the gain
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True; O = Path(__file__).resolve().parents[2]; R = O / "3_results"; sys.path.insert(0, str(Path(__file__).parent))
import dg37_stage_cd as cd, analysis_stage_cd as pc
from dg37_stage1_analysis import pooled_pairs, t_corrected, brief

OUT = R / "numbers_further_checks_v12.json"; output = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"note": "Exploratory, written after all results were known."}; PH = sys.argv[1:] or list("abcd")
nd = pd.read_csv(R / "notebook_3" / "images.csv", dtype=str); n = len(nd); index_of = {s: i for i, s in enumerate(nd.sha256)}; code = lambda x: pd.factorize(x)[0]; NAME, CLUSTER = code(nd.cluster_name.values), code(nd.cluster.values)
E = pd.read_csv(R / "stage_E" / "compared_pairs.csv.gz"); F = np.load(R / "stage_F" / "sscd_similarity.npz"); KIND = nd.category.values; NH = code(nd.category.values + "|" + nd.label.values)
GF = np.load(O / "1_data" / "stage_f" / "stage_f.npz"); assert len(F["pairs_stage_e"]) == len(GF["a"]) and len(F["hash_a"]) == len(F["digest"])
ok = (E.b < n).values; ab = lambda g: np.c_[E.a.values[g], E.b.values[g]]; same = lambda c: c[KIND[c[:, 0]] == KIND[c[:, 1]]]
score = np.where(E.common_part >= .35, E.score, 0); C_E = same(ab(ok & (score >= .8))); S_ = np.r_[np.c_[GF["a"], GF["b"]][F["pairs_stage_e"] >= 7500].astype(int), np.c_[F["hash_a"], F["hash_b"]][F["digest"] >= 7500].astype(int)]; C_S = same(S_)
print("detector pairs of at least 0.80:", len(C_E), "| SSCD pairs of at least 0.75 in the scored list:", len(C_S))


def original_files():
    t = pd.read_csv(R / "notebook_1" / "hashes_three_public_sets.csv"); t["i"] = t.sha256.map(index_of); t = t.dropna(subset=["i"]).copy(); t["i"] = t.i.astype(int); t["test"] = t.file.str.contains(r"(?i)(?:^|/)test/"); return t


if "a" in PH:
    T = original_files(); rng = np.random.default_rng(20261227); results_dir = {}
    for dataset, choose in (("A", ["sriramr"]), ("B", ["swoyam2609"]), ("C", ["muhriddin"]), ("ABC", ["sriramr", "swoyam2609", "muhriddin"])):
        t = T[T.dataset.isin(choose)]; image = np.unique(t.i.values); inside = np.zeros(n, bool); inside[image] = True; ce, cs = (c[inside[c[:, 0]] & inside[c[:, 1]]] for c in (C_E, C_S))
        def execute(i, group, repeat):                                                   # i: image of every unit that is split (file or image); 80:20 split within every kind and label
            cell = []
            for _ in range(repeat):
                u = rng.random(len(i)); r = pd.Series(u).groupby(group).rank(method="first").values; te = r <= np.round(.2 * np.bincount(group)[group]); m = np.zeros(n, bool); m[i[~te]] = True; q = np.unique(i[te])
                having = lambda c: np.isin(c[q], np.unique(c[i[~te]])); name, digest = having(NAME) , having(CLUSTER); e, s = (np.zeros(n, bool) for _ in range(2))
                for c, x in ((ce, e), (cs, s)):
                    x[c[:, 0][m[c[:, 1]]]] = True; x[c[:, 1][m[c[:, 0]]]] = True
                y = m[q]; cell.append([y.mean(), (name | y).mean(), (digest | y).mean(), (name | y | e[q]).mean(), (name | y | s[q]).mean()])
            return np.round(100 * np.mean(cell, 0), 1).tolist()
        repeat = 60 if dataset == "ABC" else 100; cols = ["byte_identical", "by_file_name", "hash_clusters", "name_or_detector_0.80", "name_or_SSCD_0.75_in_scored_pairs"]
        results_dir[dataset] = {"per_file": dict(zip(cols, execute(t.i.values, NH[t.i.values], repeat))), "drop_byte_identical": dict(zip(cols, execute(image, NH[image], repeat)))}; print(dataset, results_dir[dataset], flush=True)
    output["a_table_2"] = results_dir

if "b" in PH:
    T = original_files(); Z = np.load(O / "1_data" / "stage_cd" / "split_cd.npz"); C3 = Z["cluster"]; results_dir = {}
    for dataset, code_ in (("A", "sriramr"), ("B", "swoyam2609")):
        t = T[T.dataset == code_]; te, tr = (np.unique(t.i.values[t.test.values == x]) for x in (True, False)); byte = np.isin(te, tr); q = {"train_files": int((~t.test).sum()), "test_files": int(t.test.sum()), "train_images": len(tr), "test_images": len(te), "test_images_byte_identical_%": round(100 * float(byte.mean()), 1)}
        for name, c in (("name", NAME), ("detector_clusters_2", C3)):
            rel = np.isin(c[te], c[tr]); ct, cr = np.unique(c[te]), np.unique(c[tr]); clean = ~np.isin(c[tr], ct); q[name] = {"test_images_with_relatives_%": round(100 * float(rel.mean()), 1), "test_groups": len(ct), "train_groups": len(cr), "train_images_unrelated_to_test": int(clean.sum()), "train_groups_unrelated_to_test": len(np.unique(c[tr][clean]))}
        x = pd.DataFrame({"l": KIND[tr], "r": nd.label.values[tr], "s": ~np.isin(C3[tr], np.unique(C3[te]))}); q["train_by_species"] = {f"{a}|{b}": [int(len(g)), int(g.s.sum())] for (a, b), g in x.groupby(["l", "r"])}
        # two halves: each half of the test clusters keeps its relatives in one training set; the training part unrelated to the test images is in both sets
        cc, m = np.unique(C3[tr][np.isin(C3[tr], C3[te])], return_counts=True); q["estimated_train_per_half"] = int(clean.sum() + m.sum() / 2); results_dir[dataset] = q; print(dataset, json.dumps(q, ensure_ascii=False), flush=True)
    output["b_original_split"] = results_dir

if "c" in PH:
    nd_, cluster, Z, scored, tt = pc.load(); P, pair, _ = pc.read(R / "stage_cd"); G = R / "stage_G"; MB = {(k, b): np.load(G / f"G3__{k:02d}__mbv2_24_aug__train{b}" / "predictions.npz")["predicted"].astype(int) for k in pair for b in (1, 2)}
    n24 = cd.class_label(nd, 24); inA = np.isin(KIND, ["Apple", "Banana", "Orange"]); K6 = np.array(sorted(set(n24[inA]))); assert len(K6) == 6; u, mc = np.unique(cluster, return_inverse=True); C = len(u); REP = 10000; rng = np.random.default_rng(53); B = {}; CH = ("r18_24_aug", "cnx_24_aug", "mbv2_24_aug")
    for k in pair:
        g = scored[scored.pair == k].reset_index(drop=True); j = np.searchsorted(Z[f"{k:02d}__test"], g.pos.values); m = g.level.values; al = np.arange(len(g)); a_ = inA[g.pos.values]; L, D = al[(m != "without") & (g.same_name.values == 1) & a_], al[(m == "without") & a_]; w = g.weights.values.astype(float); y = n24[g.pos.values]
        for c in CH:
            p = [(MB[k, b] if c[0] == "m" else P[k, c, b])[j] for b in (1, 2)]; d_, h_ = np.where(m == "T", *p), np.where(m == "T", p[1], p[0]); dc = [(D, p[0][D], np.full(len(D), .5)), (D, p[1][D], np.full(len(D), .5))]
            B[c, "has_control", k] = [pc.tables(y, [(L, x[L], w[L]), *dc], 24) for x in (d_, h_)]; B[c, "only_related", k] = [pc.tables(y, [(L, x[L], np.ones(len(L)))], 24) for x in (d_, h_)]; B["n", k] = mc[g.pos.values], len(L), len(D)
    H = {(c, t): np.zeros((REP + 1, len(pair), 2), np.float32) for c in CH for t in ("has_control", "only_related")}; X = {c: np.zeros((REP + 1, len(pair), 2)) for c in CH}
    for a0 in range(0, REP + 1, 1000):
        s = min(1000, REP + 1 - a0); W = np.bincount((rng.integers(0, C, (s, C)) + np.arange(s)[:, None] * C).ravel(), minlength=s * C).reshape(s, C).astype(np.float32)
        if a0 == 0:
            W[0] = 1
        for i, k in enumerate(pair):
            Wk = W[:, B["n", k][0]].T
            for (c, t), h in H.items():
                r = [(M.T @ Wk).T for M in B[c, t, k]]; h[a0:a0 + s, i] = np.stack([pc.macro(x, K6) for x in r], 1)
                if t == "only_related":
                    X[c][a0:a0 + s, i] = np.stack([x[:, 48:].sum(1) - x[:, :24].sum(1) for x in r], 1)
    ti = float(np.mean([len(Z[f"{k:02d}__test"]) / len(Z[f"{k:02d}__1"]) for k in pair])); results_dir = {"related_images_per_pair": round(float(np.mean([B["n", k][1] for k in pair])), 1), "control_images_per_pair": round(float(np.mean([B["n", k][2] for k in pair])), 1)}
    for t in ("has_control", "only_related"):
        d = {c: H[c, t][..., 0] - H[c, t][..., 1] for c in CH}; d["two_nets_24_classes"] = (d["r18_24_aug"] + d["cnx_24_aug"]) / 2
        results_dir[t] = {c: {"score_with_without": [round(float(z), 2) for z in H[c, t][0].mean(0)] if c in CH else None, "gain": brief(pooled_pairs(v[:, :, None], 54)[:, 0]), "t_corrected": t_corrected(v[0].astype(float), ti), "by_pair": [round(float(z), 2) for z in v[0]]} for c, v in d.items()}
    results_dir["errors_removed_%"] = {c: brief(100 * (1 - pooled_pairs(X[c], 54)[:, 0] / np.maximum(pooled_pairs(X[c], 54)[:, 1], 1e-9))) for c in CH}; output["c_six_classes_dataset_A"] = results_dir; print(json.dumps(results_dir, ensure_ascii=False, indent=1))

if "d" in PH:
    y2 = (nd.label == "Rotten").astype(int).values; Z1 = np.load(R / "notebook_3" / "split.npz"); q = pd.read_csv(R / "notebook_3" / "scored.csv", keep_default_na=False); q = q[q.group == "abc"].reset_index(drop=True); th = np.load(R / "notebook_4" / "image_order.npy"); joined = np.full(n, -1); joined[th] = np.arange(len(th)); CH = [("DINOv2", "frozen"), ("DINOv2", "finetune"), ("ResNet18", "frozen"), ("ResNet18", "finetune"), ("ResNet18", "full_network")]
    f = lambda y, p, w: 100 * f1_score(y, p, average="macro", sample_weight=w); cell = {}; rng = np.random.default_rng(1); inside, split_parts = [], []
    for k in range(10):
        g = q[q.pair == k]; pos = g.pos.values.astype(int); w = g.weights.values.astype(float); rel = (g.level != "without").values; te = Z1[f"test__{k:02d}"].astype(int); j = np.searchsorted(te, pos); y = y2[pos]
        for m, z in CH:
            a, b = ((np.load(R / "notebook_4" / f"abc__{k:02d}__{s}__{m}__{z}" / "predictions.npy")[joined[pos]] >= .5).astype(int) for s in ("leaky", "clean")); x = np.load(R / "stage_G" / f"G1__{k:02d}__{m}__{z}__ordinary" / "predictions.npz")["predicted"].astype(int)[j]
            for t, s in (("common", np.ones(len(g), bool)), ("related", rel), ("control", ~rel)):
                W = w if t == "common" else np.ones(len(g)); r = [f(y[s], v[s], W[s]) for v in (a, b, x)]; cell.setdefault((m + "|" + z, t), []).append((r[0] - r[1], r[2] - r[1], r[2] - r[0]))
            if z == "full_network":                                                   # variation from drawing images within ONE split (resamples the scored images, one image per cluster)
                split_parts.append([round(f(y, np.where(s_, a, b), w) - f(y, b, w), 2) for s_ in (rel, ~rel)])       # exchanges only the predictions on related images / only those on control images
                v = [f(y[i], a[i], w[i]) - f(y[i], b[i], w[i]) for i in (rng.integers(0, len(g), len(g)) for _ in range(200))]; inside.append((float(np.std(v)), int(((a == y) & (b != y) & rel).sum()), int(((a != y) & (b == y) & rel).sum()), int(((a == y) & (b != y) & ~rel).sum()), int(((a != y) & (b == y) & ~rel).sum())))
    ti = float(np.mean([len(Z1[f"test__{k:02d}"]) / len(Z1[f"abc__{k:02d}__leaky"]) for k in range(10)])); avg = lambda t, i: np.mean([np.array(cell[m + "|" + z, t])[:, i] for m, z in CH[:4]], 0); results_dir = {"ratio_test_train": round(ti, 4)}
    results_dir["Delta_by_pair_full_network"] = [round(v[0], 2) for v in cell["ResNet18|full_network", "common"]]; results_dir["sd_between_pairs"] = {m + "|" + z: round(float(np.std([v[0] for v in cell[m + "|" + z, "common"]], ddof=1)), 2) for m, z in CH}; results_dir["full_network_sd_due_to_image_draw_by_pair"] = [round(v[0], 2) for v in inside]; results_dir["full_network_split_[due_to_related_images,due_to_control_images]"] = split_parts; results_dir["full_network_right_wrong_flips_[rel_gained,rel_loss,dc_gained,dc_loss]"] = [v[1:] for v in inside]
    for name, get in (("AVG4", avg), ("full_network", lambda t, i: np.array(cell["ResNet18|full_network", t])[:, i])):
        results_dir[f"ordinary_minus_leaky|{name}"] = {t: t_corrected(get(t, 2), ti) for t in ("common", "related", "control")}
    # upper limit of the gain in Experiment 3: if all related images were predicted correctly once seen
    nd_, cluster, Z, scored, tt = pc.load(); P, pair, _ = pc.read(R / "stage_cd"); n24 = cd.class_label(nd, 24); K = np.array(sorted(set.intersection(*[set(n24[scored.pos[scored.pair == k]]) for k in pair]))); tr = {}
    for c in ("r18_24_aug", "cnx_24_aug"):
        v = []
        for k in pair:
            g = scored[scored.pair == k]; j = np.searchsorted(Z[f"{k:02d}__test"], g.pos.values); m = g.level.values; w = g.weights.values.astype(float); y = n24[g.pos.values]; p1, p2 = P[k, c, 1][j], P[k, c, 2][j]; rel = m != "without"; h = np.where(m == "T", p2, p1); d = np.where(m == "T", p1, p2); al = np.arange(len(g)); dc = [(al[~rel], p1[~rel], np.full((~rel).sum(), .5)), (al[~rel], p2[~rel], np.full((~rel).sum(), .5))]
            v.append([float(pc.macro(np.asarray(pc.tables(y, [(al[rel], x[rel], w[rel]), *dc], 24).sum(0)).ravel(), K)) for x in (d, h, y)])
        v = np.mean(v, 0); tr[c] = {"seen": round(v[0], 2), "unseen": round(v[1], 2), "gain": round(v[0] - v[1], 2), "ceiling_if_no_errors_left": round(v[2] - v[1], 2)}
    results_dir["ceiling_gain_exp3"] = tr; output["d_noise_and_ceiling"] = results_dir; print(json.dumps(results_dir, ensure_ascii=False, indent=1))

old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}; old.update({k: v for k, v in output.items() if k == "note" or k[0] in PH}); OUT.write_text(json.dumps(dict(sorted(old.items(), key=lambda x: (x[0] != "note", x[0]))), ensure_ascii=False, indent=1), encoding="utf-8")
