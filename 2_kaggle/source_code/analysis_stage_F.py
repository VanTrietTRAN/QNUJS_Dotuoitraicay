# DG37, stage F - computes the results by 1_data/PLAN_STAGE_F.md. Written and tested on simulated results BEFORE notebook 8 was run.
# Reads 3_results/stage_F (unpacked dg37_stage_F.zip) and the old predictions of notebooks 4 and 7. No training, no images needed. Writes 3_results/stage_F/results_stage_F.json.
# CORRECTED on 26 Dec 2026, AFTER the results were known: stage_f.npz stores negative scores as uint16, so 520 pairs with negative scores were counted by mistake in the group "from_0.8" (86.39% -> 88.84%). Now read as int16, and the group "below_0.3" includes negative scores. Only these two places were changed. Old version: results_stage_F_before_correction.json
# Run: python -B analysis_stage_F.py [folder with the stage F results]      (about two minutes; the thresholds run in parallel)
import hashlib, json, math, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; CODE = Path(__file__).resolve().parent; sys.path.insert(0, str(CODE))
import dg37_detector as dt
import dg37_stage1_analysis as pt
import dg37_stage_F as gf
import analysis_stage_cd as pc
from original_hash import original_hash

O = CODE.parents[1]; R = O / "3_results"; F_ = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "stage_F"; REP = 10000
part = lambda ok, m=None: (lambda v: [round(100 * float(v.mean()), 2) if len(v) else None, int(len(v))])(ok if m is None else ok[m])


def load():
    nd = pd.read_csv(R / "notebook_3" / "images.csv", dtype=str); return nd, dict(np.load(F_ / "sscd_similarity.npz"))


def threshold(nd, D):
    """max(0.75; lowest threshold at which at most 0.1% of the other-kind pairs of half 0 pass). Unit 10000 x cosine."""
    h = dt.half(nd.cluster_name.values)[D["neg"]] == 0; u = np.sort(D["neg_other_kind"][h].astype(int))[::-1]; return max(7500, int(u[math.floor(.001 * len(u))]) + 1), int(h.sum())


def check_exp3(D, scored, t):
    """For every scored image of experiment 3: is there an image with SSCD >= t in the training set that has / has not seen relatives (control: training 1 / training 2)."""
    a, b = np.zeros(len(scored), bool), np.zeros(len(scored), bool)
    for k in range(10):
        i = np.flatnonzero(scored.pair.values == k); j = np.searchsorted(D[f"exp3_{k}_pos"], scored.pos.values[i]); assert (D[f"exp3_{k}_pos"][j] == scored.pos.values[i]).all(); u, v = D[f"exp3_{k}_train1"][j] >= t, D[f"exp3_{k}_train2"][j] >= t; x = scored.level.values[i] == "X"; a[i], b[i] = np.where(x, v, u), np.where(x, u, v)
    return a, b


def gain_exp3(jobs):
    t, repeat = jobs; nd, D = load(); nd, cluster, Z, scored, _ = pc.load(); P, pair, _ = pc.read(R / "stage_cd"); assert len(pair) == 10; a, b = check_exp3(D, scored, t); rel = scored.level.values != "without"; keep = np.where(rel, a & ~b, ~a & ~b)
    r = pc.compute(nd, cluster, Z, scored[keep].reset_index(drop=True), P, pair, repeat); m = r["gain"]; g = lambda v: {"gap": v["gap"], "p": v["p"], "t_corrected": v["t_corrected"], "by_pair": v["by_pair"]}
    return t, {"kept_images": {"related": part(keep, rel), "control": part(keep, ~rel)}, "n_classes_in_f1": r["n_classes_in_f1"], "score": {k: v for k, v in r["score"].items()}, "main": {k: g(v) for k, v in m["main"].items()}, "related": {k: g(v) for k, v in m["related"].items()}, "percent_errors_removed": r["percent_errors_removed"]}


def exp1(nd, D, ds, repeat=REP):
    """Gain of experiment 1 on the checked images, resampling the old clusters and the split pairs as for the main number of the paper."""
    _, y, _, _, X_ = pt.read_results(R / "notebook_3", R / "notebook_4"); q, yy, X = X_["abc"]; q = q.reset_index(drop=True); leaky, sa = np.empty(len(q), int), np.empty(len(q), int)
    for k in range(10):
        i = np.flatnonzero(q.pair.values == k); s = np.argsort(D[f"exp1_{k}_pos"], kind="stable"); j = s[np.searchsorted(D[f"exp1_{k}_pos"][s], q.pos.values[i])]; assert (D[f"exp1_{k}_pos"][j] == q.pos.values[i]).all(); leaky[i], sa[i] = D[f"exp1_{k}_leaky"][j], D[f"exp1_{k}_clean"][j]
    rel = (q.level != "without").values; group = {"all_items": lambda v: v.weights.values}; q["rel"] = rel
    for t in ds:
        q[f"g{t}"] = np.where(rel, (leaky >= t) & (sa < t), (leaky < t) & (sa < t)); group[f"checked|{t}"] = lambda v, t=t: v.weights.values * v[f"g{t}"].values; group[f"related|{t}"] = lambda v, t=t: (v.rel & v[f"g{t}"]).values
    H, _ = pt.draw_abc(q, sorted(X), yy, X, group, repeat); G = {k: pt.pooled_pairs(h) for k, h in H.items()}; short = lambda v: {"AVG4": pt.brief(v[:, :4].mean(1)), **{c: pt.brief(v[:, i]) for i, c in enumerate(pt.CH5)}}; assert abs(short(G["all_items"])["AVG4"][0] - .6375) < 1e-3
    tl = {t: {"related_in_leaky_train": part(leaky >= t, rel), "related_in_clean_train": part(sa >= t, rel), "control_in_leaky_train": part(leaky >= t, ~rel), "control_in_clean_train": part(sa >= t, ~rel), "keep_related": part(q[f"g{t}"].values, rel), "keep_control": part(q[f"g{t}"].values, ~rel)} for t in ds}
    return tl, {t: {"common": short(G[f"checked|{t}"]), "related": short(G[f"related|{t}"])} for t in ds}


def rate(nd, D, t):
    name, category, label = nd.cluster_name.values, nd.category.values, nd.label.values; h1 = dt.half(name) == 1; file = nd.file.str.split("/").str[-1]; output = {}
    variant = file.str.extract(r"^((?:rotated_by_\d+|translation|vertical_flip|saltandpepper))")[0].fillna("?").values[D["setA_copies"]]; h = h1[D["setA_orig"]]; ok = D["setA"] >= t; bt = gf.datasets_abc(nd)[D["make_orig"]]; ht = h1[D["make_orig"]]; ha = h1[D["neg"]]; having = D["neg_opposite_label_j"] >= 0
    output["scored_sscd"] = {"dataset_A_each_style": {k: part(ok, h & (variant == k)) for k in sorted(set(variant))}, "dataset_A_rotation_and_shift": part(ok, h & np.isin(variant, [f"rotated_by_{g}" for g in (15, 30, 45, 60, 75)] + ["translation"])), "self_distorted": {b: part(D["make"] >= t, ht & (bt == b)) for b in "BC"}, "confused_other_produce": part(D["neg_other_kind"] >= t, ha), "confused_opposite_label": part(D["neg_opposite_label"] >= t, ha & having)}
    g = np.load(O / "1_data" / "stage_f" / "stage_f.npz"); a, b, d = g["a"].astype(int), g["b"].astype(int), g["d"].astype(np.int16).astype(int); cl, cn = category[a] == category[b], label[a] == label[b]; ok = D["pairs_stage_e"] >= t; k = lambda lo, hi: (d >= lo) & (d < hi)
    output["compare_stage_e"] = {t_: {"same_produce": part(ok, k(*v) & cl), "same_kind_opposite_label": part(ok, k(*v) & cl & ~cn)} for t_, v in {"from_0.8": (8000, 99999), "0.5_upto_0.8": (5000, 8000), "0.3_upto_0.5": (3000, 5000), "below_0.3": (-10001, 3000)}.items()}
    a, b = D["hash_a"].astype(int), D["hash_b"].astype(int); cl, cn = category[a] == category[b], label[a] == label[b]; ok = D["digest"] >= t; output["hash_link_confirmed"] = {"all_items": part(ok), "same_kind_same_label": part(ok, cl & cn), "same_kind_opposite_label": part(ok, cl & ~cn), "other_produce": part(ok, ~cl)}
    scored = pd.read_csv(O / "1_data" / "stage_cd" / "scored_cd.csv"); u, v = check_exp3(D, scored, t); rel = scored.level.values != "without"; ct = scored.same_name.values == 1; output["exp3"] = {"related_in_train_seen": part(u, rel), "of_which_only_by_detector": part(u, rel & ~ct), "related_in_train_unseen": part(v, rel), "control_in_train_1": part(u, ~rel), "control_in_train_2": part(v, ~rel)}
    output["random_test_with_copy"] = part(np.concatenate([D[f"test_{k}"] >= t for k in range(10)])); return output


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); trial = bool(os.environ.get("DG37_TRIAL")); nd, D = load(); tt = json.loads((F_ / "summary_stage_F.json").read_text(encoding="utf-8")); gg = json.loads((O / "1_data" / "stage_f" / "summary_stage_f.json").read_text(encoding="utf-8")); mk = original_hash(O / "1_data" / "PLAN_STAGE_F.md")
    assert tt["plan_hash"] == mk and tt["package_hash"] == "bd1ea6036a60c50c" and tt["package_hash_f"] == gg["package_hash_f"] and tt["source_hash"] == original_hash(CODE / "dg37_stage_F.py") and tt["source_hash_stage_e"] == original_hash(CODE / "dg37_detector.py") and (trial or (tt["edge"], tt["n_directions"]) == (320, 24)), "the results belong to another plan, list or code"
    old = pd.read_csv(R / "stage_E" / "self_made_images.csv"); assert (old.orig_pos.values == D["make_orig"]).all(), "the distorted images differ from stage E"
    T, m0 = threshold(nd, D); ds = sorted({T, 7500, T - 1000, T + 1000}); repeat = int(os.environ.get("DG37_REP", REP)); output = {"note": "By the plan of stage F. T is the main threshold; the others are descriptive. Rates: [percent, number of images or pairs].", "plan_hash": mk, "sha256_sscd": tt["sha256_sscd"], "threshold_T": T / 10000, "n_pairs_reaching_threshold": m0, "tally_pair": json.loads((F_ / "tally_pair.json").read_text(encoding="utf-8"))}
    output["rate"] = {str(t / 10000): rate(nd, D, t) for t in ds}; tl, g1 = exp1(nd, D, ds, repeat); output["exp1_rate"] = {str(t / 10000): v for t, v in tl.items()}; output["exp1_gain"] = {str(t / 10000): v for t, v in g1.items()}
    with ProcessPoolExecutor(2) as ex:
        output["exp3_gain"] = {str(t / 10000): v for t, v in ex.map(gain_exp3, [(t, repeat if t == T else min(repeat, 2000)) for t in sorted(ds, key=lambda t: t != T)])}
    c, k = output["rate"][str(T / 10000)], output["exp3_gain"][str(T / 10000)]; xn, missed = c["compare_stage_e"]["from_0.8"]["same_produce"][0], c["exp3"]["related_in_train_unseen"][0]; h = k["main"]["AVG24"]
    output["conclusion"] = {"sscd_meets_requirement": bool(c["scored_sscd"]["dataset_A_rotation_and_shift"][0] >= 90 and min(v[0] for v in c["scored_sscd"]["self_distorted"].values()) >= 80), "agree_with_link_from_0.8": "agrees" if xn >= 90 else "agrees with most links" if xn >= 70 else "many links are not confirmed", "train_unseen": "almost clean according to both tools" if missed <= 5 else "part is left" if missed <= 20 else "much is left", "main_number": h["gap"], "interval_95_contains_0": bool(h["gap"][1] <= 0 <= h["gap"][2]), "interval_t_contains_0": bool(h["t_corrected"][1] <= 0 <= h["t_corrected"][2])}
    (F_ / "results_stage_F.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8"); print("Threshold", T / 10000, json.dumps(output["conclusion"], ensure_ascii=False, indent=1)); print(json.dumps(c, ensure_ascii=False, indent=1)); print({t: (v["main"]["AVG24"]["gap"], v["n_classes_in_f1"], v["kept_images"]) for t, v in output["exp3_gain"].items()}); print({t: v["common"]["AVG4"] for t, v in output["exp1_gain"].items()})
