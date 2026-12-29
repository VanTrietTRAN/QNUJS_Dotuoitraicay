# DG37 - calculations to examine three reviews of draft v16 (29 Dec 2026). EXPLORATORY, written after all results were known. No training, no images needed.
# Run: python -B further_checks_v16.py  ->  3_results/numbers_further_checks_v16.json      (about one minute, four parts in parallel)
# delete: why deleting images with relatives lowers the score by more than the gain (which classes have few images left, what happens without okra). source: which dataset the control and the related images come from, and which are easier within one dataset.
# produce: gain by kind of produce (for the figure). long: why the score without relatives is lower after 45 epochs than after 15 epochs.
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; CODE = Path(__file__).resolve().parent; sys.path.insert(0, str(CODE))
import analysis_stage_cd as pc, analysis_stage_G as pg
from choose_label_check import L, R, load

REP, SEED_ID = int(os.environ.get("DG37_REP", 10000)), 20261230; r2 = lambda v: round(float(v), 2); NET2 = ("r18", "cnx")


def draw_cluster(code, repeat):
    """Weights of the cluster resamples, row 0 is the real data. Returns a function (a, b) -> block of rows a..b."""
    C = code.max() + 1; rng = np.random.default_rng(SEED_ID)
    for a in range(0, repeat + 1, 500):
        b = min(repeat + 1, a + 500); W = np.bincount((rng.integers(0, C, (b - a, C)) + np.arange(b - a)[:, None] * C).ravel(), minlength=(b - a) * C).reshape(b - a, C).astype(np.float32)
        if a == 0:
            W[0] = 1
        yield a, b, W


def f1_cls(D, code, cols, repeat=REP, w=None):
    """F1 (%) of every class, every split pair: (resamples + 1, 10, 24). cols: list of (prediction column, weight of every row)."""
    F = np.full((repeat + 1, 10, 24), np.nan, np.float32); y = D.y.to_numpy(); pair = D.pair.to_numpy(); T = []
    for k in range(10):
        s = np.flatnonzero(pair == k); i = np.arange(len(s)); tp, sample = np.zeros((len(s), 24), np.float32), np.zeros((len(s), 24), np.float32)
        for name, h in cols:
            p, hh = D[name].to_numpy()[s], h[s]; np.add.at(tp, (i, y[s]), hh * (p == y[s])); np.add.at(sample, (i, y[s]), hh); np.add.at(sample, (i, p), hh)
        T.append((code[s], tp, sample))
    for a, b, W in draw_cluster(code, repeat):
        for k, (j, tp, sample) in enumerate(T):
            Wk = W[:, j]; m = Wk @ sample; F[a:b, k] = 200 * np.divide(Wk @ tp, m, out=np.zeros_like(m), where=m > 0)
    return F


def brief(v):
    """v (resamples + 1, 10): estimate and 95% interval from resampling both the clusters and the split pairs."""
    i = np.random.default_rng(SEED_ID + 1).integers(0, 10, (len(v) - 1, 10)); q = np.percentile(np.take_along_axis(v[1:], i, 1).mean(1), [2.5, 97.5]); return [r2(v[0].mean()), r2(q[0]), r2(q[1])]


def common():
    nd, cluster, category, y, D, M = load(); _, code = np.unique(cluster[D.pos.to_numpy()], return_inverse=True); cls = np.array(sorted(set.intersection(*[set(g.y) for _, g in D.groupby("pair")]))); r = (D.level != "without").to_numpy(); w = D.w.to_numpy(float)
    having = lambda m, z: [(f"{m}_{z}", w * r), (m + "_1", .5 * w * ~r), (m + "_2", .5 * w * ~r)]; return nd, cluster, category, D, code, cls, r, w, having


def delete():
    nd, cluster, category, D, code, cls, r, w, having = common(); Z = np.load(L / "stage_cd" / "split_cd.npz"); G, _, _ = pg.read(R / "stage_G"); D["ordinary"] = 0
    for k in range(10):
        s = D.pair == k; te = Z[f"{k:02d}__test"].astype(int); D.loc[s, "ordinary"] = G["G2", k, "r18_24_aug", "ordinary"]["predicted"].astype(int)[np.searchsorted(te, D.pos[s])]
    A, B = f1_cls(D, code, [("ordinary", w)]), f1_cls(D, code, [("ordinary", w * ~r)]); C, K = f1_cls(D, code, having("r18", "having")), f1_cls(D, code, having("r18", "wo")); output = {}; name = lambda c: f"{category[c // 2]}|{'rotten' if c % 2 else 'fresh'}"
    n = np.array([[((D.pair == k) & (D.y == c) & ~r).sum() for c in cls] for k in range(10)]); output["remaining_images_per_split_[average,at_least]"] = {name(c): [r2(n[:, i].mean()), int(n[:, i].min())] for i, c in enumerate(cls)}
    g = (A[0] - B[0]).mean(0)[cls]; output["contribution_old_drop_%"] = {name(c): r2(100 * v / g.sum()) for c, v in sorted(zip(cls, g), key=lambda z: -z[1])}
    for t, X in (("22_cls", cls), ("drop_okra", np.array([c for c in cls if category[c // 2] != "Okra"]))):
        m = lambda F: F[..., X].mean(-1); d, u = m(A) - m(B), m(C) - m(K); output[t] = {"drop": brief(d), "gain": brief(u), "drop_minus_gain": brief(d - u), "quotient": r2(d[0].mean() / u[0].mean())}
    g_ = (D.y // 2 != category.index("Okra")).to_numpy(); X = np.array([c for c in cls if category[c // 2] != "Okra"]); f = lambda cols: f1_cls(D, code, [(t, h * g_) for t, h in cols])[..., X].mean(-1); d, u = f([("ordinary", w)]) - f([("ordinary", w * ~r)]), f(having("r18", "having")) - f(having("r18", "wo")); output["drop_okra_images_entirely"] = {"drop": brief(d), "gain": brief(u), "drop_minus_gain": brief(d - u), "quotient": r2(d[0].mean() / u[0].mean())}
    v13 = json.loads((R / "numbers_further_checks_v13.json").read_text(encoding="utf-8"))["exp3"]["delete"]; output["accuracy_(v13)"] = {"drop": v13["accuracy"]["drop_by_cluster"]["est"], "gain": v13["accuracy"]["gain"]["est"], "quotient": r2(v13["accuracy"]["drop_by_cluster"]["est"][0] / v13["accuracy"]["gain"]["est"][0])}; return output


def source():
    """Dataset A is entirely contained in dataset B, so images of A are counted as A; images found only in B or C are counted for that dataset."""
    nd, cluster, category, D, code, cls, r, w, having = common(); t = pd.read_csv(R / "notebook_1" / "hashes_three_public_sets.csv", dtype=str); S = {b: set(g.sha256) for b, g in t.groupby("dataset")}; sh = nd.sha256.to_numpy()[D.pos]; a, b, c = (np.array([x in S[k] for x in sh]) for k in ("sriramr", "swoyam2609", "muhriddin")); dataset = np.where(a, "A", np.where(b, "B", "C")); output = {}
    output["ratio_%"] = {n: {x: r2(100 * (dataset[m] == x).mean()) for x in "ABC"} for n, m in (("related", r), ("control", ~r))}; y = D.y.to_numpy(); pair = D.pair.to_numpy()
    right = np.mean([np.where(r, D[m + "_wo"] == y, ((D[m + "_1"] == y).astype(float) + (D[m + "_2"] == y)) / 2) for m in NET2], 0)          # models that have not seen relatives
    output["right_without_relatives_%"] = {}
    for x in ("all", "A", "B", "C"):
        s = np.ones(len(D), bool) if x == "all" else dataset == x; output["right_without_relatives_%"][x] = {"related": [r2(100 * right[s & r].mean()), int((s & r).sum())], "control": [r2(100 * right[s & ~r].mean()) if (s & ~r).any() else None, int((s & ~r).sum())]}
    for x in ("B", "C"):                                                                                                                   # same dataset, balanced by kind x label: weights of the related images
        s = dataset == x; e = y; nl, nd_ = (np.bincount(e[s & q], minlength=24).astype(float) for q in (r, ~r)); common_ = (nl > 0) & (nd_ > 0); tr = nl * common_ / (nl * common_).sum(); V = np.zeros((REP + 1, 10))
        dl, dd = (np.stack([np.bincount(code[s & q] * 24 + e[s & q], v[s & q], (code.max() + 1) * 24).reshape(-1, 24) for v in (right, np.ones(len(D)))]).astype(np.float32) for q in (r, ~r)); u = []
        for a_, b_, W in draw_cluster(code, REP):
            f = lambda M: np.divide(W @ M[0], W @ M[1], out=np.full((b_ - a_, 24), np.nan, np.float32), where=(W @ M[1]) > 0); h = f(dl) - f(dd); having_ = ~np.isnan(h) & common_; u.append(100 * np.where(having_, h, 0) @ tr / np.maximum((having_ * tr).sum(1), 1e-9))
        u = np.concatenate(u); q = np.percentile(u[1:], [2.5, 97.5]); output[f"same_dataset_{x}_balanced_by_class_related_minus_control"] = [r2(u[0]), r2(q[0]), r2(q[1])]
    return output


def produce():
    nd, cluster, category, D, code, cls, r, w, having = common(); U = np.mean([f1_cls(D, code, having(m, "having")) - f1_cls(D, code, having(m, "wo")) for m in NET2], 0); K = np.mean([f1_cls(D, code, having(m, "wo"), 1) for m in NET2], 0)[0].mean(0); y = D.y.to_numpy(); wo = pd.read_csv(L / "label_check_key.csv").set_index("code"); a, b = (pd.read_csv(R / "label_check" / f"label_check_{n}.csv").set_index("code").loc[wo.index] for n in ("person_1", "person_2")); ls = wo.group == "always_wrong"; ng = (a.state == b.state) & (a.state != "Unsure") & (a.state != wo.label)
    scored = pd.read_csv(L / "stage_cd" / "scored_cd.csv"); name_ = pd.Series(scored.same_name.to_numpy(), pd.MultiIndex.from_arrays([scored.pair, scored.pos])); ct = name_.loc[list(zip(D.pair, D.pos))].to_numpy() == 1; output = {}; total = U[0][:, cls].mean()
    for i, q in enumerate(category):
        X = np.array([c for c in cls if c // 2 == i])
        if not len(X):
            continue
        m = r & (y // 2 == i); wrong = np.mean([D[k + "_wo"].to_numpy()[m] != y[m] for k in NET2]); wrong_having = np.mean([D[k + "_having"].to_numpy()[m] != y[m] for k in NET2]); opposite = np.mean([(D[k + "_wo"].to_numpy()[m] != y[m]) & (D[k + "_wo"].to_numpy()[m] // 2 == i) for k in NET2]); g = nd.category.to_numpy()[D.pos] == q
        tt = {"fresh" if c % 2 == 0 else "rotten": {"errors_without_relatives_%": r2(100 * np.mean([D[k + "_wo"].to_numpy()[r & (y == c)] != c for k in NET2])), "errors_with_relatives_%": r2(100 * np.mean([D[k + "_having"].to_numpy()[r & (y == c)] != c for k in NET2])), "scored_run": int((r & (y == c)).sum()), "distinct_images": int(D.pos[r & (y == c)].nunique())} for c in X}
        output[q] = {"gain_F1": brief(U[..., X].mean(-1)), "contribution_%": r2(100 * U[0][:, X].sum() / (total * U.shape[1] * len(cls))), "F1_without_relatives": r2(K[X].mean()), "errors_without_%": r2(100 * wrong), "errors_with_%": r2(100 * wrong_having), "of_which_right_produce_opposite_freshness_%": r2(100 * opposite), "certain_by_name_%": r2(100 * ct[m].mean()), **tt, "images_in_all_three_sets": int((nd.category == q).sum()), "cluster": int(len(np.unique(cluster[(nd.category == q).to_numpy()]))), "label_check_[always_wrong,wrong_freshness_label]": [int((ls & (wo.category == q)).sum()), int((ls & ng & (wo.category == q)).sum())]}
    output["total"] = r2(total); return output


def long():
    """Runs with 45 epochs and a validation set (stage H) against 15 epochs (stage C+D), ResNet18 with 24 classes, same scored images."""
    nd, cluster, category, D, code, cls, r, w, having = common(); H = np.load(L / "stage_h" / "split_h.npz"); X = (D.level == "X").to_numpy(); output = {}; ep, val, F45 = [], [], np.zeros((10, 45, 2)); Z = np.load(L / "stage_cd" / "split_cd.npz"); cut_down = []
    for t in "12":
        for n in ("good", "last", "e15"):
            D[f"{n}_{t}"] = 0
    for k in range(10):
        s = np.flatnonzero((D.pair == k).to_numpy()); c = np.sort(D.pos.to_numpy()[s]); j = np.searchsorted(c, D.pos.to_numpy()[s]); E = {}          # predictions_epoch is sorted by increasing image position
        for t in "12":
            q = np.load(R / "stage_H" / f"H2__EXP3{k:02d}__ResNet18__train{t}" / "predictions.npz"); e = int(np.argmax(q["val"])); ep.append(e + 1); val.append([float(q["val"][e]), float(q["val"][-1])]); E[t] = q["predicted_epoch"].astype(int)[:, j]; cut_down.append(1 - len(np.setdiff1d(Z[f"{k:02d}__{t}"], H[f"val__{k:02d}"])) / len(Z[f"{k:02d}__{t}"]))
            for n, v in (("good", e), ("last", 44), ("e15", 14)):
                D.loc[D.index[s], f"{n}_{t}"] = E[t][v]
    for n in ("good", "last", "e15"):
        D[n + "_wo"], D[n + "_having"] = np.where(X, D[n + "_1"], D[n + "_2"]), np.where(X, D[n + "_2"], D[n + "_1"])
    m = lambda n, z: f1_cls(D, code, having(n, z))[..., cls].mean(-1); orig = {z: m("r18", z) for z in ("having", "wo")}; b2 = {z: m("r18b", z) for z in ("having", "wo")}; output["training_set_shrinks_%"] = r2(100 * np.mean(cut_down)); output["selected_epoch"] = {"each_run": ep, "med": float(np.median(ep)), "validation_score_best_and_last": [r2(v) for v in np.mean(val, 0)]}
    for n in ("good", "last"):
        q = {z: m(n, z) for z in ("having", "wo")}; output[n] = {"score_[having,without]": [r2(q[z][0].mean()) for z in ("having", "wo")], "without_relatives_45_minus_15": brief(q["wo"] - orig["wo"]), "with_relatives_45_minus_15": brief(q["having"] - orig["having"])}
        output[n] |= {"by_pair_without_45_minus_15": [r2(v) for v in (q["wo"] - orig["wo"])[0]]}
    output["seed_2_minus_seed_1_without_relatives"] = brief(b2["wo"] - orig["wo"]); y = D.y.to_numpy(); d = {n: [r2(100 * (D[n + "_wo"].to_numpy()[r] == y[r]).mean()), r2(50 * ((D[n + "_1"].to_numpy()[~r] == y[~r]).mean() + (D[n + "_2"].to_numpy()[~r] == y[~r]).mean()))] for n in ("r18", "good", "last")}; output["right_%_[related_without_relatives,control]"] = d; return output


def work(t):
    return globals()[t]()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); V = ("delete", "source", "produce", "long")
    with ProcessPoolExecutor(4) as ex:
        output = {"note": "Exploratory, written after all results were known. Second experiment, 24 classes. [estimate, lower, upper limit of the 95% interval], percentage points.", **dict(zip(V, ex.map(work, V)))}
    if REP == 10000:
        (R / "numbers_further_checks_v16.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in output.items():
        print(k, json.dumps(v, ensure_ascii=False) if not isinstance(v, dict) else "\n   ".join([""] + [f"{a}: {json.dumps(b, ensure_ascii=False)}" for a, b in v.items()]))
