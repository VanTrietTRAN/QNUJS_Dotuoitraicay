# DG37 - calculations to examine two reviews of draft v14. EXPLORATORY, written after all results were known. No training, no images needed.
# Run: python -B further_checks_v14.py  ->  3_results/numbers_further_checks_v14.json      (part a needs the internet; about two minutes)
# a: scores both detectors with the published manual labels of another group (240 image pairs of dataset A, MIT licence); only read online, no file is stored.
# b: supplied folders of dataset B, separated by type of link; scores on the 2,698 images left after deleting identical files.
# c: second experiment, group with SSCD only: gain by similarity.
import csv, io, json, os, sys, urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; CODE = Path(__file__).resolve().parent; sys.path.insert(0, str(CODE))
import dg37_detector as dt, dg37_stage_cd as cd, dg37_stage_H as gh, analysis_stage_cd as pc
from dg37_stage1_analysis import pooled_pairs, brief

O = CODE.parents[1]; R = O / "3_results"; REP, SEED_ID = int(os.environ.get("DG37_REP", 10000)), 20261229; r2 = lambda v: round(float(v), 2)
URL = "https://raw.githubusercontent.com/ahmadfshalaldeh-cut_down/fruit-freshness-vgg16-benchmark/89d0b1b/v3/results/audit_verdicts/"


def outer_label(nd):
    t = pd.read_csv(R / "notebook_1" / "hashes_three_public_sets.csv", dtype=str); t = t[t.dataset == "sriramr"]; sha = dict(zip(t.file, t.sha256)); index_of = {s: i for i, s in enumerate(nd.sha256)}; name = nd.cluster_name.values
    x = pd.read_csv(R / "stage_E" / "compared_pairs.csv.gz"); x = x[(x.b < len(nd)) & (x.common_part >= .35)]; g = pd.DataFrame({"a": np.minimum(name[x.a], name[x.b]), "b": np.maximum(name[x.a], name[x.b]), "d": x.score.values}).groupby(["a", "b"]).d.max().to_dict()
    D = np.load(R / "stage_F" / "sscd_similarity.npz"); a, b, s = (D[k].astype(int) for k in ("sscd_a", "sscd_b", "sscd")); q = pd.DataFrame({"a": np.minimum(name[a], name[b]), "b": np.maximum(name[a], name[b]), "s": s / 1e4}).groupby(["a", "b"]).s.max().to_dict(); image = {(min(i, j), max(i, j)): v / 1e4 for i, j, v in zip(a, b, s)}; output, pair = {}, {}; hour = dt.capture_time(nd)
    for f in ("band_pairs_audit.csv", "top100_pairs_audit.csv"):
        with urllib.request.urlopen(URL + f, timeout=60) as h:
            L = list(csv.DictReader(io.StringIO(h.read().decode("utf-8"))))
        cols = next(c for c in L[0] if c.startswith("verdict")); cell = []
        for l in L:
            i, j = (index_of[sha[l[k]]] for k in ("file_a", "file_b")); assert name[i] != name[j]; k = (min(name[i], name[j]), max(name[i], name[j])); cell.append({"label": l[cols].strip()[0], "agree": l["author_check (agree / change)"], "pair": k, "measure": g.get(k, 0.0), "sscd": q.get(k, 0.0), "sscd_image": image.get((min(i, j), max(i, j)), 0.0), "band": l.get("band", "top"), "seconds_gap": abs(hour[i] - hour[j]), "same_group": nd.category[i] == nd.category[j] and nd.label[i] == nd.label[j]})
        pair[f[:4]] = pd.DataFrame(cell)
    T = pd.concat(pair.values(), ignore_index=True); T1 = T.drop_duplicates("pair"); output["n_pairs"], output["n_distinct_name_group_pairs"] = len(T), len(T1); output["author_changed_label"] = int((T.agree != "agree").sum())
    for name_, X in (*pair.items(), ("pooled_each_group_pair_once", T1)):
        output[name_] = {"label": X.label.value_counts().sort_index().to_dict()}
        for c, ng in (("measure", .8), ("measure", .5), ("measure", .92), ("sscd", .75), ("sscd", .7), ("sscd_image", .75)):
            m = X[c] >= ng; output[name_][f"{c}>={ng}"] = {"joined": int(m.sum()), "by_label": {n: [int((m & (X.label == n)).sum()), int((X.label == n).sum())] for n in "abc"}}
    whole = T1[(T1["measure"] >= .8) & (T1.sscd >= .75)]; output["both_detector_[joined,same_image]"] = [len(whole), int((whole.label == "a").sum())]; assert T.groupby("pair").label.nunique().max() == 1
    x = T1[T1.label == "a"]; assert x.seconds_gap.notna().all(); output["same_image_reshot"] = {"n_pairs": len(x), "above_10_minutes": int((x.seconds_gap > 600).sum()), "inside_60s": int((x.seconds_gap <= 60).sum()), "med_seconds": r2(x.seconds_gap.median())}; output["by_band"] = {b: {"label": v.label.value_counts().to_dict(), "measure>=0.8": int((v.measure >= .8).sum()), "sscd>=0.75": int((v.sscd >= .75).sum())} for b, v in pair["band"].groupby("band")}; return output


def dataset_b(nd):
    _, _, Z, _, _ = pc.load(); cluster = Z["cluster"]; H = np.load(O / "1_data" / "stage_h" / "split_h.npz"); scored = pd.read_csv(O / "1_data" / "stage_h" / "scored_h.csv"); te = np.unique(H["B__orig_test_file"]); y_, K = gh.label(nd, H, ("H1", "B", 0, "", "")); y = y_[te]; q = scored[scored.dataset == "B"]; _, cm = np.unique(cluster[te], return_inverse=True); rng = np.random.default_rng(SEED_ID); S = {}; category = nd.category.values; kind_by = {}
    group = {"all_items": lambda g: np.ones(len(g), bool), "byte": lambda g: g.variant.values == "byte", "other": lambda g: g.variant.values != "byte", "byte|build_forbidden_strings": lambda g: (g.variant.values == "byte") & np.isin(category[g.pos], ["Apple", "Banana", "Orange"]), "other|build_forbidden_strings": lambda g: (g.variant.values != "byte") & np.isin(category[g.pos], ["Apple", "Banana", "Orange"]), "byte|other_kind": lambda g: (g.variant.values == "byte") & ~np.isin(category[g.pos], ["Apple", "Banana", "Orange"])}
    W = np.bincount((rng.integers(0, cm.max() + 1, (REP + 1, cm.max() + 1)) + np.arange(REP + 1)[:, None] * (cm.max() + 1)).ravel(), minlength=(REP + 1) * (cm.max() + 1)).reshape(REP + 1, -1).astype(np.float32); W[0] = 1
    for r in range(gh.N_CHANGED):
        g = q[q.repeat == r]; j = np.searchsorted(te, g.pos.values); w = g.weights.values.astype(float); X = g.level.values == "X"
        for m in gh.NET:
            p1, p2, pg = (np.load(R / "stage_H" / gh.run_name("H1", "B", r, m, t) / "predictions.npz")["predicted"].astype(int)[j] for t in ("1", "2", "orig")); D = {"having": np.where(X, p2, p1) == y[j], "without": np.where(X, p1, p2) == y[j], "ordinary": pg == y[j]}
            for n, f in group.items():
                s = f(g); u = np.bincount(cm[j], w * s, cm.max() + 1); sample = W @ u
                for t, d in D.items():
                    S.setdefault((n, t), np.zeros((REP + 1, gh.N_CHANGED, 2)))[:, r, gh.NET.index(m)] = 100 * (W @ np.bincount(cm[j], w * s * d, cm.max() + 1)) / np.maximum(sample, 1e-9)
                S.setdefault((n, "share"), np.zeros((REP + 1, gh.N_CHANGED, 2)))[:, r, gh.NET.index(m)] = 100 * sample / np.maximum(W @ np.bincount(cm[j], w, cm.max() + 1), 1e-9)
        kind_by = {n: g[f(g)].pos.map(lambda v: category[v]).value_counts().to_dict() for n, f in group.items() if "|" not in n}
    short = lambda v: brief(pooled_pairs(v, SEED_ID + 1).mean(1)); dev = lambda v: r2(v[0].mean()); output = {"produce_per_group": kind_by}
    for n in group:
        output[n] = {"share_%": dev(S[n, "share"]), "right_with_%": dev(S[n, "having"]), "right_without_%": dev(S[n, "without"]), "ordinary_model_right_%": dev(S[n, "ordinary"]), "gain": short(S[n, "having"] - S[n, "without"])}
    pooled = lambda n: S[n, "share"] / 100 * (S[n, "having"] - S[n, "without"]); output["contribution_common_gain"] = {n: short(pooled(n)) for n in ("byte", "other")}
    output["drop_if_remaining_images_fully_clean"] = short(S["all_items", "ordinary"] - S["other", "without"]); output["true_drop_on_deletion"] = short(S["all_items", "ordinary"] - S["other", "ordinary"]); return output


def group_sscd(nd):
    c = pd.read_csv(O / "1_data" / "stage_cd" / "scored_cd.csv"); Z = np.load(O / "1_data" / "stage_cd" / "split_cd.npz"); S = np.load(R / "stage_F" / "sscd_similarity.npz"); y = cd.class_label(nd, 24); c = c[c.level != "without"].reset_index(drop=True); pos, pair, X = c.pos.values.astype(int), c.pair.values, c.level.values == "X"; already, having, wo = np.empty(len(c)), np.empty((len(c), 2), bool), np.empty((len(c), 2), bool)
    for k in range(10):
        i = np.flatnonzero(pair == k); j = np.searchsorted(S[f"exp3_{k}_pos"], pos[i]); x = X[i]; already[i] = np.where(x, S[f"exp3_{k}_train2"][j], S[f"exp3_{k}_train1"][j]) / 1e4; t = np.searchsorted(Z[f"{k:02d}__test"], pos[i])
        for h, m in enumerate(("r18_24_aug", "cnx_24_aug")):
            p1, p2 = (np.load(R / "stage_cd" / f"pair{k:02d}__{m}__train{z}" / "predictions.npz")["predicted"].astype(int)[t] for z in (1, 2)); having[i, h], wo[i, h] = np.where(x, p2, p1) == y[pos[i]], np.where(x, p1, p2) == y[pos[i]]
    s = (c.same_name.values == 0) & (already >= .75); _, cm = np.unique(Z["cluster"][pos], return_inverse=True); rng = np.random.default_rng(SEED_ID + 2); C = cm.max() + 1; output = {"scored_run": int(s.sum())}
    W = np.bincount((rng.integers(0, C, (REP + 1, C)) + np.arange(REP + 1)[:, None] * C).ravel(), minlength=(REP + 1) * C).reshape(REP + 1, C).astype(np.float32); W[0] = 1; Q = rng.multinomial(10, np.full(10, .1), size=REP + 1).astype(np.float32); Q[0] = 1
    for n, m in {"0.75-0.80": (.75, .8), "0.80-0.85": (.8, .85), "0.85-0.90": (.85, .9), "0.90-0.95": (.9, .95), "0.95-1.00": (.95, 1.01), "from_0.90": (.9, 1.01), "below_0.90": (.75, .9)}.items():
        z = s & (already >= m[0]) & (already < m[1]); e = cm[z] * 10 + pair[z]; tally = lambda v: np.bincount(e, v, C * 10).reshape(C, 10).astype(np.float32); N, A, B = (np.einsum("bk,bk->b", W @ tally(v), Q) for v in (np.ones(z.sum()), having[z].mean(1), wo[z].mean(1))); output[n] = {"scored_run": int(z.sum()), "right_without_%": r2(100 * B[0] / N[0]), "right_with_%": r2(100 * A[0] / N[0]), "gain": brief(100 * (A - B) / N), "errors_removed_%": brief(100 * (A - B) / np.maximum(N - B, 1e-9))}
    return output


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); nd = pd.read_csv(R / "notebook_3" / "images.csv", dtype=str); old = R / "numbers_further_checks_v14.json"
    try:
        a = outer_label(nd)
    except OSError as e:                                                     # no internet: keep the stored result of part a
        print("The labels cannot be read online, keeping the stored result of part a:", e, file=sys.stderr); a = json.loads(old.read_text(encoding="utf-8"))["a_hand_checked_labels_of_another_team"]
    output = {"note": "Exploratory, written after all results were known. [estimate, lower, upper limit of the 95% interval], percentage points.", "a_hand_checked_labels_of_another_team": a, "b_dataset_B_by_link_type": dataset_b(nd), "c_group_only_sscd": group_sscd(nd)}
    if REP == 10000:
        old.write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False))
