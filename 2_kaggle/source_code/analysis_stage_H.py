# DG37, stage H - analysis by 1_data/PLAN_STAGE_H.md. Written and tested on simulated results BEFORE training.
# Reads: 3_results/stage_H/ (unpacked dg37_stage_H.zip), 1_data/stage_h/, 1_data/stage_cd/, 3_results/stage_cd/ (gain after 15 epochs). Writes 3_results/stage_H/results_stage_H.json
# Run: python -B analysis_stage_H.py [folder with the results]      (a few minutes)
import hashlib, json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; CODE = Path(__file__).resolve().parent; sys.path.insert(0, str(CODE))
import dg37_stage_cd as cd, dg37_stage_H as gh, analysis_stage_cd as pc
from dg37_stage1_analysis import pooled_pairs, p_two_sided, t_corrected, brief
from original_hash import original_hash

O = CODE.parents[1]; REP, SEED_ID, TRIAL = int(os.environ.get("DG37_REP", 10000)), 61, bool(os.environ.get("DG37_TRIAL"))


def read(R):
    """{run: (predictions, metrics)}; accepts only results of the right plan, split and source code."""
    output = {}; mk = original_hash(O / "1_data" / "PLAN_STAGE_H.md"); mc = json.loads((O / "1_data" / "stage_h" / "summary_h.json").read_text(encoding="utf-8"))["split_hash_h"]
    for f in sorted(Path(R).glob("H*/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8")); h = m["config"]; l = (h["part"], h["dataset"], h["repeat"], h["net"], h["train"]); assert f.parent.name == gh.run_name(*l)
        assert TRIAL or (h["plan_hash"] == mk and h["split_hash_h"] == mc and h["source_hash"] == original_hash(CODE / "dg37_stage_H.py") and h["epochs"] == (45 if l[0] == "H2" else 15)), f"{f.parent.name}: belongs to another plan, split or code"
        output[l] = dict(np.load(f.parent / "predictions.npz")), m
    return output, mk


def draw_cluster(cluster, rng, s, head):
    C = cluster.max() + 1; W = np.bincount((rng.integers(0, C, (s, C)) + np.arange(s)[:, None] * C).ravel(), minlength=s * C).reshape(s, C).astype(np.float32)
    if head:
        W[0] = 1
    return W[:, cluster].T                                                      # (image, resample)


def measure(Mt, Wk, K, L):
    """Macro-F1 over the classes L, and accuracy (%), for every resample."""
    T = (Mt.T @ Wk).T; return pc.macro(T, L), 100 * T[:, :K].sum(1) / np.maximum(T[:, 2 * K:].sum(1), 1e-12)


def err(Mt, Wk, K):
    T = (Mt.T @ Wk).T; return T[:, 2 * K:].sum(1) - T[:, :K].sum(1)


def part_h1(D, nd, H, cluster, scored, dataset):
    te_file = H[f"{dataset}__orig_test_file"]; te = np.unique(te_file); n_files = np.bincount(te_file, minlength=len(nd))[te].astype(float); dup = np.isin(te, H[f"{dataset}__orig_train_file"]); y_, K = gh.label(nd, H, ("H1", dataset, 0, "", "")); y = y_[te]; n24 = cd.class_label(nd, 24); rotten = np.array(sorted(set(n24[H[f"{dataset}__orig_train_file"]]))) % 2
    q = scored[scored.dataset == dataset]; L = np.array(sorted(set(y_[q.pos]))); al = np.arange(len(te)); B, tally = {}, {}; _, cm = np.unique(cluster[te], return_inverse=True); rng = np.random.default_rng(SEED_ID + ord(dataset)); NET, CHANGED = gh.NET, range(gh.N_CHANGED)
    for r in CHANGED:
        g = q[q.repeat == r]; j = np.searchsorted(te, g.pos.values); assert np.array_equal(te[j], g.pos.values); w = g.weights.values.astype(float); T = g.level.values == "T"
        for m in NET:
            for t in ("1", "2", "orig"):
                assert np.array_equal(D["H1", dataset, r, m, t][0]["image"], te)
            p1, p2, pg = (D["H1", dataset, r, m, t][0]["predicted"].astype(int) for t in ("1", "2", "orig")); having, wo = np.where(T, p1[j], p2[j]), np.where(T, p2[j], p1[j]); y2 = rotten[y]
            for name, p in (("having", having), ("without", wo), ("supplied_scored", pg[j])):
                B[name, m, r] = pc.tables(y, [(j, p, w)], K); B[name + "|freshness", m, r] = pc.tables(y2, [(j, rotten[p], w)], 2)
                for k in ("byte", "name"):
                    s = g.variant.values == k
                    if s.any():
                        B[f"{name}|{k}", m, r] = pc.tables(y, [(j[s], p[s], np.ones(s.sum()))], K)
            B["supplied_files", m, r] = pc.tables(y, [(al, pg, n_files)], K); B["supplied_files|freshness", m, r] = pc.tables(y2, [(al, rotten[pg], n_files)], 2)
            if dup.any():
                B["supplied_delete", m, r] = pc.tables(y, [(al[~dup], pg[~dup], n_files[~dup])], K)
        tally = {k: int((g.variant == k).sum()) for k in ("byte", "name", "detector")}
    F, E = {}, {}
    for a0 in range(0, REP + 1, 1000):
        s = min(1000, REP + 1 - a0); W = draw_cluster(cm, rng, s, a0 == 0)
        for (t, m, r), M in B.items():
            k2 = t.endswith("|freshness"); f, c = measure(M, W, 2 if k2 else K, np.arange(2) if k2 else L); F.setdefault(t, np.zeros((REP + 1, len(CHANGED), len(NET), 2), np.float32))[a0:a0 + s, r, NET.index(m)] = np.stack([f, c], 1)
            if t.split("|")[0] in ("having", "without") and not k2:
                E.setdefault(t, np.zeros((REP + 1, len(CHANGED), len(NET))))[a0:a0 + s, r, NET.index(m)] = err(M, W, K)
    draw = lambda v: pooled_pairs(v, SEED_ID)                                          # resamples the five halvings (seeds), jointly for all quantities

    def report(X):
        """X (resample, halving, network) -> every network and the mean of the two networks."""
        v = draw(X); output = {m: {"est": brief(v[:, i]), "each_rep": [round(float(z), 3) for z in X[0, :, i]]} for i, m in enumerate(NET)}; output["AVG2"] = {"est": brief(v.mean(1)), "p": round(p_two_sided(v.mean(1)), 4), "each_rep": [round(float(z), 3) for z in X[0].mean(1)]}; return output
    d = lambda a, b, i: report(F[a][..., i] - F[b][..., i]); score = lambda t: {m: [round(float(z), 3) for z in F[t][0, :, i].mean(0)] for i, m in enumerate(NET)}
    output = {"n_learned_classes": K, "n_scored_classes": len(L), "scored_images": len(g), "link_type": tally, "test_files": len(te_file), "test_files_byte_identical_%": round(100 * float((n_files * dup).sum() / n_files.sum()), 1), "score_[macro_f1,accuracy]": {t: score(t) for t in F if t.split("|")[-1] not in ("byte", "name") and t != "supplied_delete"}, "accuracy_[ResNet18,MobileNetV2]": {t: [v[1] for v in score(t).values()] for t in F if t.split("|")[-1] in ("byte", "name") or t == "supplied_delete"}, "DELTA_macro_f1": d("having", "without", 0), "DELTA_accuracy": d("having", "without", 1), "DELTA_pooled_to_freshness_macro_f1": d("having|freshness", "without|freshness", 0),
          "DELTA_accuracy_by_variant": {k: d(f"having|{k}", f"without|{k}", 1) for k in ("byte", "name") if f"having|{k}" in F}, "total_deviation_macro_f1": d("supplied_files", "without", 0), "total_deviation_accuracy": d("supplied_files", "without", 1), "repeat_count_and_macro_f1_component": d("supplied_files", "supplied_scored", 0), "supplied_scored_minus_without_macro_f1": d("supplied_scored", "without", 0)}
    output["errors_removed_%"] = {t: {**{m: brief(100 * (1 - draw(E[a])[:, i] / np.maximum(draw(E[b])[:, i], 1e-9))) for i, m in enumerate(NET)}, "AVG2": brief(100 * (1 - draw(E[a]).sum(1) / np.maximum(draw(E[b]).sum(1), 1e-9))), "n_errors_[having,without]": [int(E[a][0].sum()), int(E[b][0].sum())]} for t, a, b in (("common", "having", "without"), ("byte", "having|byte", "without|byte"), ("name", "having|name", "without|name")) if a in E}
    if dup.any():
        drop = F["supplied_files"][..., 1] - F["supplied_delete"][..., 1]; D_ = F["having"][..., 1] - F["without"][..., 1]; output["delete_byte_identical_from_test"] = {"remaining_files": int(n_files[~dup].sum()), "accuracy_drop": report(drop), "drop_minus_DELTA": report(drop - D_)}; v = output["delete_byte_identical_from_test"]["drop_minus_DELTA"]["AVG2"]["est"]
        output["delete_byte_identical_from_test"]["conclusion"] = "deletion lowers the score by less than the true gain" if v[2] < 0 else "deletion lowers the score by more than the true gain" if v[1] > 0 else "deletion gives a number close to the gain, no difference established"
    v = output["DELTA_macro_f1"]["AVG2"]["est"]; output["conclusion"] = "relatives raise the score on the supplied split" if v[1] > 0 else "no gain seen on the supplied split"; return output


def part_h2(D, nd, Z3, scored3, R15):
    y24 = cd.class_label(nd, 24); cluster = Z3["cluster"]; PAIR = range(gh.N_PAIRS); L = np.array(sorted(set.intersection(*[set(y24[scored3.pos[scored3.pair == k]]) for k in PAIR]))); _, cm = np.unique(cluster, return_inverse=True); B, schedule = {}, {"best_epoch": [], "val": []}; rng = np.random.default_rng(53); E = len(next(v for l, v in D.items() if l[0] == "H2")[0]["predicted_epoch"])
    P15 = {(k, b): np.load(R15 / f"pair{k:02d}__r18_24_aug__train{b}" / "predictions.npz")["predicted"].astype(int)[np.searchsorted(Z3[f"{k:02d}__test"], np.sort(scored3.pos.values[scored3.pair == k]))] for k in PAIR for b in (1, 2)}; q = {k: scored3[scored3.pair == k].sort_values("pos") for k in PAIR}
    for k in PAIR:
        g = q[k]; X = [D["H2", "EXP3", k, "ResNet18", t][0] for t in ("1", "2")]; assert all(np.array_equal(x["image"], g.pos.values) for x in X); m = g.level.values; w = g.weights.values.astype(float); y = y24[g.pos.values]; al = np.arange(len(g)); dc, rel = al[m == "without"], al[m != "without"]; e = [int(np.argmax(x["val"])) for x in X]; schedule["best_epoch"].append([z + 1 for z in e]); schedule["val"].append([round(float(x["val"][z]), 3) for x, z in zip(X, e)]); unit = np.ones(len(g))
        for t, (a, b) in {"best": [x["predicted_epoch"][z].astype(int) for x, z in zip(X, e)], "last": [x["predicted_epoch"][-1].astype(int) for x in X], "15_old_epoch": [P15[k, 1], P15[k, 2]], **{f"ep{i + 1}": [x["predicted_epoch"][i].astype(int) for x in X] for i in range(E)}}.items():
            having, wo = np.where(m == "T", a, b), np.where(m == "T", b, a); d_ = [(dc, a[dc], .5 * unit[dc]), (dc, b[dc], .5 * unit[dc])]; B[t, k] = [pc.tables(y, [(rel, p[rel], w[rel]), *d_], 24) for p in (having, wo)] + [pc.tables(y, [(rel, p[rel], unit[rel])], 24) for p in (having, wo)]
    NAME = list(dict.fromkeys(t for t, _ in B)); main = ("best", "last", "15_old_epoch"); F = {t: np.zeros(((REP if t in main else 0) + 1, len(PAIR), 2)) for t in NAME}; X = {t: np.zeros_like(F[t]) for t in NAME}
    for a0 in range(0, REP + 1, 1000):
        s = min(1000, REP + 1 - a0); C = cm.max() + 1; W = np.bincount((rng.integers(0, C, (s, C)) + np.arange(s)[:, None] * C).ravel(), minlength=s * C).reshape(s, C).astype(np.float32)
        if a0 == 0:
            W[0] = 1
        for i, k in enumerate(PAIR):
            Wk = W[:, cm[q[k].pos.values]].T
            for t in NAME:
                n = s if t in main else 1
                if t in main or a0 == 0:
                    M = B[t, k]; F[t][a0:a0 + n, i] = np.stack([measure(M[z], Wk[:, :n], 24, L)[0] for z in (0, 1)], 1); X[t][a0:a0 + n, i] = np.stack([err(M[z], Wk[:, :n], 24) for z in (2, 3)], 1)
    ti = float(np.mean([len(Z3[f"{k:02d}__test"]) / len(Z3[f"{k:02d}__1"]) for k in PAIR])); draw = lambda v: pooled_pairs(v[:, :, None], 54)[:, 0]
    short = lambda d: {"gap": brief(draw(d)), "p": round(p_two_sided(draw(d)), 4), "t_corrected": t_corrected(d[0], ti), "by_pair": [round(float(z), 3) for z in d[0]]}; rise = {t: F[t][..., 0] - F[t][..., 1] for t in NAME}; loss = lambda t: brief(100 * (1 - draw(X[t][..., 0]) / np.maximum(draw(X[t][..., 1]), 1e-9)))
    output = {"n_epochs": E, "n_classes_in_f1": len(L), **schedule, **{t: {"score_with_without": [round(float(z), 3) for z in F[t][0].mean(0)], "gain": short(rise[t]), "errors_removed_%": loss(t)} for t in main}, "best_minus_15_epochs": {"gain": short(rise["best"] - rise["15_old_epoch"]), "score_without_any_relatives": short(F["best"][..., 1] - F["15_old_epoch"][..., 1]), "score_with_relatives": short(F["best"][..., 0] - F["15_old_epoch"][..., 0])}}
    output["by_epoch_[with,without,gain,errors_removed_%]"] = {i + 1: [round(float(z), 3) for z in (*F[f"ep{i + 1}"][0].mean(0), rise[f"ep{i + 1}"][0].mean(), 100 * (1 - X[f"ep{i + 1}"][0, :, 0].sum() / max(X[f"ep{i + 1}"][0, :, 1].sum(), 1e-9)))] for i in range(E)}
    v, t, h = output["best"]["gain"]["gap"], output["best"]["gain"]["t_corrected"], output["best_minus_15_epochs"]["gain"]["t_corrected"]; output["conclusion"] = ("the gain remains with longer training" + ("" if t[1] > 0 else ", but not certain")) if v[1] > 0 else "no gain seen any more with longer training"; output["conclusion_vs_15_epochs"] = "smaller" if h[2] < 0 else "larger" if h[1] > 0 else "no difference seen"; return output


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); R = Path(sys.argv[1]) if len(sys.argv) > 1 else O / "3_results" / "stage_H"; D, mk = read(R); nd, _, Z3, scored3, _ = pc.load(); H = dict(np.load(O / "1_data" / "stage_h" / "split_h.npz")); scored = pd.read_csv(O / "1_data" / "stage_h" / "scored_h.csv"); output = {"note": "By the plan of stage H. [estimate, lower, upper limit of the 95% interval], percentage points.", "plan_hash": mk, "n_runs": len(D), "remainder_part": []}
    full = lambda p, b=None: all(l in D for l in gh.ds_run(gh.N_CHANGED, gh.N_PAIRS) if l[0] == p and b in (None, l[1]))
    for b in ("B", "A"):
        if full("H1", b):
            output["remainder_part"].append(f"H1|{b}"); output[f"H1_dataset_{b}"] = part_h1(D, nd, H, Z3["cluster"], scored, b)
    if full("H2"):
        output["remainder_part"].append("H2"); output["H2"] = part_h2(D, nd, Z3, scored3, O / "3_results" / "stage_cd")
    if len(output["remainder_part"]) < 3:
        print("RUNS MISSING: only analysed", output["remainder_part"])
    (R / "results_stage_H.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps({k: v for k, v in output.items()}, ensure_ascii=False)[:6000])
