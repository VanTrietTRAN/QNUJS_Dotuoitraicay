# DG37, stage G - computes the results by 1_data/PLAN_STAGE_G.md. Written and tested on simulated predictions BEFORE notebook 9 was run.
# Reads 3_results/stage_G (unpacked dg37_stage_G.zip) and the old predictions of notebooks 4 and 7. No training, no images needed. Writes 3_results/stage_G/results_stage_G.json
# Run: python -B analysis_stage_G.py [folder with the stage G results]      (about three minutes; the parts run in parallel)
import hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; CODE = Path(__file__).resolve().parent; sys.path.insert(0, str(CODE))
import dg37_stage1_analysis as pt
import dg37_stage_G as gg
import analysis_stage_cd as pc
from original_hash import original_hash

O = CODE.parents[1]; R = O / "3_results"; REP = int(os.environ.get("DG37_REP", 10000)); C5 = pt.CH5; R18, CNX, MB = "r18_24_aug", "cnx_24_aug", "mbv2_24_aug"


def read(F_, trial=False):
    """D[part, pair, configuration, train] = {'predicted': predicted classes on the test part, epoch: ...}. Uses only parts with all ten splits."""
    D, H = {}, []
    for f in sorted(Path(F_).glob("G*/metrics.json")):
        h = json.loads(f.read_text(encoding="utf-8"))["config"]; z = np.load(f.parent / "predictions.npz"); D[h["part"], h["pair"], h["config"], h["train"]] = {"predicted": z["predicted"].astype(int), **{int(t[-2:]): z[t].astype(int) for t in z.files if t.startswith("predicted_ep")}}; H.append(h)
    needed = {p: [x for x in gg.ds_run(gg.N_PAIRS) if x[0] == p] for p in ("G1", "G2", "G3", "G4")}; full = [p for p, v in needed.items() if all(x in D for x in v)]
    if not trial:
        mk = original_hash(O / "1_data" / "PLAN_STAGE_G.md"); assert H and all(h["plan_hash"] == mk and h["package_hash"] == "bd1ea6036a60c50c" and h["split_hash"] == "5758812ea28d52e7" and h["source_hash"] == original_hash(CODE / "dg37_stage_G.py") and h["epochs"] == 15 and h["batch"] == 32 for h in H), "the results belong to another plan, split or code"
    return D, full, len(H)


# ================= a. usual score measured directly, experiment 1 =================
def part_a(F_, trial):
    D, full, _ = read(F_, trial)
    if "G1" not in full:
        return None
    nd, y, joined, P, X_ = pt.read_results(R / "notebook_3", R / "notebook_4"); q = X_["abc"][0]; T = np.load(R / "notebook_3" / "split.npz"); cluster = nd.cluster.values; name, code = np.unique(cluster, return_inverse=True); C = len(name); pair = list(range(10)); n = len(nd); pr = lambda b, k, pos: np.stack([P["abc", k, b, c][joined[pos]] for c in C5], 1); B = {}

    def added(t, k, pos, x, w):
        B.setdefault(t, {})[k] = (pos, x, np.asarray(w, float))
    for k in pair:
        v = T[f"test__{k:02d}"].astype(int); c = cluster[v]; leaky, sa, tr = (set(cluster[z]) for z in (T[f"abc__{k:02d}__leaky"], T[f"abc__{k:02d}__clean"], np.setdiff1d(np.arange(n), v))); i_leaky, i_sa, i_tr = (np.array([z in s for z in c]) for s in (leaky, sa, tr)); only_sa = i_sa & ~i_leaky; unit = ~pd.Series(c).duplicated().values; one = np.ones(len(v))
        xo = np.stack([D["G1", k, z.replace(" ", "__"), "ordinary"]["predicted"] for z in C5], 1); assert len(xo) == len(v); xg = np.where(only_sa[:, None], pr("clean", k, v), pr("leaky", k, v))
        g = q[q.pair == k]; pos, w, rel = g.pos.values.astype(int), g.weights.values, (g.level != "without").values; place = np.full(n, -1); place[v] = np.arange(len(v)); assert (place[pos] >= 0).all(); xc = xo[place[pos]]
        added("image", k, v, xo, one); added("cluster", k, v, xo, unit); added("scored", k, pos, xc, w); added("rel", k, pos, xc, rel); added("dc", k, pos, xc, ~rel); added("without_relatives", k, v, xo, ~i_tr); added("paired_image", k, v, xg, one); added("paired_cluster", k, v, xg, unit)
        for b in ("leaky", "clean"):
            x = pr(b, k, pos); added("scored_" + b, k, pos, x, w); added("rel_" + b, k, pos, x, rel); added("dc_" + b, k, pos, x, ~rel)
    rng = np.random.default_rng(pt.SEED_ID + 9); M, S = {}, {t: np.zeros((REP + 1, len(pair), 30), np.float32) for t in B}            # clusters drawn jointly for all quantities, as in further_checks_v4.py
    for t, by in B.items():
        for j, k in enumerate(pair):
            pos, x, w = by[k]; u, z = np.unique(code[pos], return_inverse=True); cell = np.zeros((len(u), 30), np.float32); np.add.at(cell, z, pt.count_table(y[pos], x, w).reshape(len(pos), -1)); M[t, j] = u, cell
    for a in range(0, REP + 1, 500):
        s = min(500, REP + 1 - a); W = rng.multinomial(C, np.full(C, 1 / C), size=s).astype(np.float32)
        if a == 0:
            W[0] = 1
        for (t, j), (u, cell) in M.items():
            S[t][a:a + s, j] = W[:, u] @ cell
    f0 = {t: pt.f1(s.reshape(REP + 1, len(pair), 5, 6)) for t, s in S.items()}; G = {t: pt.pooled_pairs(v) for t, v in f0.items()}; short = lambda v: {"AVG4": pt.brief(v[:, :4].mean(1)), **{c: pt.brief(v[:, i]) for i, c in enumerate(C5)}}; delta = G["scored_leaky"] - G["scored_clean"]; d_ = G["scored"] - G["scored_clean"]
    output = {"n_train_images_ordinary": [int(n - len(T[f"test__{k:02d}"])) for k in pair], "percent_test_with_relatives": round(float(np.mean([100 * (1 - B["without_relatives"][k][2].mean()) for k in pair])), 2), "score": {t: [round(float(v), 3) for v in (G[t][0, :4].mean(), *G[t][0])] for t in G}, "score_column_order": ["AVG4", *C5],
          "direct": {"G": short(G["image"] - G["scored_clean"]), "R": short(G["image"] - G["cluster"]), "M": short(G["cluster"] - G["scored"]), "Delta_ordinary": short(d_), "Delta_ordinary_on_related_images": short(G["rel"] - G["rel_clean"]), "Delta_ordinary_on_controls": short(G["dc"] - G["dc_clean"]), "delete_from_test": short(G["image"] - G["without_relatives"]), "delete_minus_Delta": short(G["image"] - G["without_relatives"] - delta), "delete_minus_Delta_ordinary": short(G["image"] - G["without_relatives"] - d_)},
          "paired": {"G": short(G["paired_image"] - G["scored_clean"]), "R": short(G["paired_image"] - G["paired_cluster"]), "M": short(G["paired_cluster"] - G["scored_leaky"]), "Delta": short(delta)}, "main_number_direct_minus_combined": short(G["image"] - G["paired_image"]), "direct_minus_combined_by_pair_AVG4": [round(float(v), 3) for v in (f0["image"][0] - f0["paired_image"][0])[:, :4].mean(1)]}
    m = output["main_number_direct_minus_combined"]["AVG4"]; output["conclusion"] = "the combined estimate is close to the direct measurement" if -.5 < m[1] and m[2] < .5 else "the combined estimate is not accurate enough"; return output


# ================= b, c. light network, seed, epoch: exactly the functions of stage C+D, only the predictions are replaced =================
def get_cd(D, replace, repeat):
    """Runs pc.compute with replaced predictions for 'r18_24_aug' and 'cnx_24_aug'. replace = {place: (part, configuration, epoch or 'predicted')} or None (keeps the old predictions)."""
    nd, cluster, Z, scored, _ = pc.load(); P, pair, _ = pc.read(R / "stage_cd"); assert len(pair) == 10
    for place, v in replace.items():
        if v:
            P.update({(k, place, b): D[v[0], k, v[1], b][v[2]] for k in pair for b in (1, 2)})
    return pc.compute(nd, cluster, Z, scored, P, pair, repeat)


def jobs_cd(v):
    F_, trial, replace, repeat = v; D, _, _ = read(F_, trial); return get_cd(D, replace, repeat)


def shortened(r, place):
    m = r["gain"]; return {"score_with_and_without": r["score"][f"main|{place}"], "score_on_related_images": r["score"][f"related|{place}"], "gain": m["main"][place], "gain_on_related_images": m["related"][place]["gap"], "pooled_to_freshness": {"score": r["score"][f"main|{place}|freshness"], "gain": m["main"][place + "|freshness"]["gap"]}, "control_train1_minus_train2": m["control_train1_minus_train2"][place]["gap"], "only_same_name": m["only_same_name"][place]["gap"], "percent_errors_removed": r["percent_errors_removed"][place], "ordinary_score_paired": r["ordinary_score"][place]}


def score_by_pair(P, scored, nd, Z, pair):
    """Macro-F1 of every split pair with / without related images, 22 classes, computed step by step (to compare the rankings)."""
    y = pc.cd.class_label(nd, 24); cls = sorted(set.intersection(*[set(y[scored.pos[scored.pair == k]]) for k in pair])); cell = []
    for k in pair:
        g = scored[scored.pair == k]; j = np.searchsorted(Z[f"{k:02d}__test"], g.pos.values); assert (Z[f"{k:02d}__test"][j] == g.pos.values).all(); m, w, Y = g.level.values, g.weights.values.astype(float), y[g.pos.values]; a, b = P[k, 1][j], P[k, 2][j]; dc = m == "without"; h = []
        for s in (np.where(m == "X", b, a), np.where(m == "X", a, b)):
            yy, pp, ww = np.r_[Y[~dc], Y[dc], Y[dc]], np.r_[s[~dc], a[dc], b[dc]], np.r_[w[~dc], np.full(2 * dc.sum(), .5)]; h.append(100 * np.mean([2 * ww[(yy == c) & (pp == c)].sum() / (ww[yy == c].sum() + ww[pp == c].sum()) for c in cls]))
        cell.append(h)
    return np.array(cell)


def rank(D):
    nd, cluster, Z, scored, _ = pc.load(); P, pair, _ = pc.read(R / "stage_cd"); X = {"ResNet18": score_by_pair({(k, b): P[k, R18, b] for k in pair for b in (1, 2)}, scored, nd, Z, pair), "ConvNeXt-Tiny": score_by_pair({(k, b): P[k, CNX, b] for k in pair for b in (1, 2)}, scored, nd, Z, pair), "MobileNetV2": score_by_pair({(k, b): D["G3", k, MB, b]["predicted"] for k in pair for b in (1, 2)}, scored, nd, Z, pair)}
    output = {"mean_score_with_without": {t: [round(float(z), 3) for z in v.mean(0)] for t, v in X.items()}, "by_pair_net": {}}
    for a, b in (("ConvNeXt-Tiny", "ResNet18"), ("ConvNeXt-Tiny", "MobileNetV2"), ("ResNet18", "MobileNetV2")):
        d = X[a] - X[b]; output["by_pair_net"][f"{a} minus {b}"] = {"has_related": [round(float(d[:, 0].mean()), 3), int((d[:, 0] > 0).sum())], "without_any": [round(float(d[:, 1].mean()), 3), int((d[:, 1] > 0).sum())], "n_split_pairs_order_swapped": int((np.sign(d[:, 0]) != np.sign(d[:, 1])).sum()), "swapped_by_mean_score": bool(d[:, 0].mean() * d[:, 1].mean() < 0), "b_with_minus_a_without": [round(float((X[b][:, 0] - X[a][:, 1]).mean()), 3), int((X[b][:, 0] > X[a][:, 1]).sum())]}
    output["note"] = "[mean difference, number of splits out of 10 in which the first network is higher]; last row: the second network with related images against the first network without."; return output


# ================= d. experiment 3, ordinary split =================
def part_d(F_, trial):
    D, full, _ = read(F_, trial)
    if "G2" not in full:
        return None
    nd, cluster, Z, scored, _ = pc.load(); P, pair, _ = pc.read(R / "stage_cd"); y = pc.cd.class_label(nd, 24); cls = sorted(set.intersection(*[set(y[scored.pos[scored.pair == k]]) for k in pair])); _, code = np.unique(cluster, return_inverse=True); C = code.max() + 1; rng = np.random.default_rng(pc.SEED_ID); clean = score_by_pair({(k, b): P[k, R18, b] for k in pair for b in (1, 2)}, scored, nd, Z, pair)[:, 1]; H = {t: np.zeros((REP + 1, 10), np.float32) for t in ("image", "paired", "clean", "delete")}; B = {}
    for k in pair:
        te = Z[f"{k:02d}__test"].astype(int); al = np.arange(len(te)); c1, c2, ct = (set(cluster[v].tolist()) for v in (Z[f"{k:02d}__1"], Z[f"{k:02d}__2"], np.setdiff1d(np.arange(len(nd)), te))); a, b, cell = (np.array([v in s for v in cluster[te].tolist()]) for s in (c1, c2, ct)); x = D["G2", k, R18, "ordinary"]["predicted"]; h = np.where(a == b, .5, 0.); w1, w2 = np.where(a & ~b, 1., h), np.where(b & ~a, 1., h); one = np.ones(len(te))
        g = scored[scored.pair == k]; j = np.searchsorted(te, g.pos.values); m, w = g.level.values, g.weights.values.astype(float); dc = m == "without"; s = np.where(m == "X", P[k, R18, 1][j], P[k, R18, 2][j]); jl, jd = j[~dc], j[dc]
        B[k] = code[te], {"image": pc.tables(y[te], [(al, x, one)], 24), "paired": pc.tables(y[te], [(al, P[k, R18, 1], w1), (al, P[k, R18, 2], w2)], 24), "delete": pc.tables(y[te], [(al[~cell], x[~cell], one[~cell])], 24), "clean": pc.tables(y[te], [(jl, s[~dc], w[~dc]), (jd, P[k, R18, 1][jd], .5 * np.ones(dc.sum())), (jd, P[k, R18, 2][jd], .5 * np.ones(dc.sum()))], 24)}
    for a0 in range(0, REP + 1, 1000):
        s = min(1000, REP + 1 - a0); W = np.bincount((rng.integers(0, C, (s, C)) + np.arange(s)[:, None] * C).ravel(), minlength=s * C).reshape(s, C).astype(np.float32)
        if a0 == 0:
            W[0] = 1
        for i, k in enumerate(pair):
            Wk = W[:, B[k][0]].T
            for t, M in B[k][1].items():
                H[t][a0:a0 + s, i] = pc.macro((M.T @ Wk).T, np.array(cls))
    assert np.abs(H["clean"][0] - clean).max() < .01; short = lambda v: pt.brief(pt.pooled_pairs(v[:, :, None])[:, 0]); return {"score": {t: round(float(v[0].mean()), 3) for t, v in H.items()}, "total_deviation_direct": short(H["image"] - H["clean"]), "total_deviation_paired": short(H["paired"] - H["clean"]), "direct_minus_combined": short(H["image"] - H["paired"]), "delete_from_test_direct": short(H["image"] - H["delete"])}


def work(v):
    return {"a": lambda: part_a(*v[1]), "d": lambda: part_d(*v[1]), "cd": lambda: jobs_cd(v[1])}[v[0]]()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); trial = bool(os.environ.get("DG37_TRIAL")); F_ = str(Path(sys.argv[1]) if len(sys.argv) > 1 else R / "stage_G"); D, full, n = read(F_, trial); print(n, "runs; parts with all ten splits:", full); V = {"a": ("a", (F_, trial)), "d": ("d", (F_, trial))}; EP = [e for e in gg.EPOCH_SAVED if e < 15]; brief = min(REP, 2000)
    having = lambda p, c, e: (p, c, e) if p in full else None
    if {"G3", "G4"} & set(full):
        V["main"] = ("cd", (F_, trial, {R18: having("G3", MB, "predicted"), CNX: having("G4", R18, "predicted")}, REP)); V |= {f"ep{e}": ("cd", (F_, trial, {R18: having("G3", MB, e), CNX: having("G4", R18, e)}, brief)) for e in EP}
    if "G4" in full:
        V["two_seeds"] = ("cd", (F_, trial, {CNX: having("G4", R18, "predicted")}, REP))
    with ProcessPoolExecutor(3) as ex:
        RESULTS_DIR = dict(zip(V, ex.map(work, V.values())))
    output = {"note": "By the plan of stage G. Macro-F1 points, [estimate, lower, upper limit of the 95% interval].", "plan_hash": original_hash(O / "1_data" / "PLAN_STAGE_G.md"), "n_runs": n, "remainder_part": full, "a_ordinary_score_exp1": RESULTS_DIR["a"], "d_ordinary_score_exp3": RESULTS_DIR["d"]}
    if "G3" in full:
        output["b_mobilenetv2"] = {**shortened(RESULTS_DIR["main"], R18), "n_classes_in_f1": RESULTS_DIR["main"]["n_classes_in_f1"]}; m = output["b_mobilenetv2"]["gain"]; output["b_mobilenetv2"]["conclusion"] = ("the light network is affected as well" + ("" if m["t_corrected"][1] > 0 else ", but the cautious interval still contains 0")) if m["gap"][1] > 0 else "no effect seen for the light network"; output["b_rank"] = rank(D)
    if "G4" in full:
        h = RESULTS_DIR["two_seeds"]["gain"]["main"]; d1, d2 = np.array(h[R18]["by_pair"]), np.array(h[CNX]["by_pair"]); output["c_seed"] = {"new_seeds": shortened(RESULTS_DIR["main"], CNX), "gain_old_seed": h[R18]["gap"], "gain_new_seeds": h[CNX]["gap"], "mean_two_seeds": h["AVG24"], "diff_two_seeds": round(float((d2 - d1).mean()), 3), "sd_due_to_seed": round(float((d2 - d1).std(ddof=1) / 2 ** .5), 3), "sd_between_splits": [round(float(d.std(ddof=1)), 3) for d in (d1, d2)]}
    if "main" in RESULTS_DIR:
        output["c_by_epoch"] = {str(e): {t: {"gain": r["gain"]["main"][c]["gap"], "score": r["score"][f"main|{c}"], "errors_removed": r["percent_errors_removed"][c]["removed"]} for t, c, p in (("MobileNetV2", R18, "G3"), ("ResNet18 new seed", CNX, "G4")) if p in full} for e in (*EP, 15) for r in [RESULTS_DIR["main" if e == 15 else f"ep{e}"]]}
    (Path(F_) / "results_stage_G.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(output, ensure_ascii=False, indent=1))
