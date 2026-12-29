# DG37, stage 1 - analysis of the results. Written and tested on simulated data BEFORE training (see 1_data/PLAN_STAGE_1.md).
# Reads: the data folder of notebook 3 (images.csv, split.npz, scored.csv) and the results folder of notebook 4 (one folder per run with predictions.npy).
# Run locally: python dg37_stage1_analysis.py <data folder> <results folder>
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CH4 = ("DINOv2 frozen", "DINOv2 finetune", "ResNet18 frozen", "ResNet18 finetune")   # the four old configurations: main number
CH5 = CH4 + ("ResNet18 full_network",)
PARENT = ("DINOv2 frozen", "ResNet18 finetune", "ResNet18 full_network")
SIDE_ABC, SIDE_A = ("leaky", "clean"), ("copies", "other_shot", "distant")
B, SEED_ID, EDGES = 10000, 37, 0.5    # number of resamples, seed, equivalence margin (points) for the control group


def f1(T):
    """T (..., 6): (correct 0, predicted 0, true 0, correct 1, predicted 1, true 1) -> Macro-F1 (%)."""
    T = np.asarray(T, float)
    return 50 * (2 * T[..., 0] / np.maximum(T[..., 1] + T[..., 2], 1e-12) + 2 * T[..., 3] / np.maximum(T[..., 4] + T[..., 5], 1e-12))


def count_table(y, X, w):
    """y (n,), X (n, runs), w (n,) -> (n, runs, 6)."""
    cell = []
    for k in (0, 1):
        a, b = (y == k).astype(np.float32)[:, None], (X == k).astype(np.float32)
        cell += [a * b, b, np.repeat(a, X.shape[1], 1)]
    return np.stack(cell, 2) * w[:, None, None].astype(np.float32)


def brief(v, level=95):
    a = (100 - level) / 2
    return [round(float(x), 4) for x in (v[0], np.percentile(v[1:], a), np.percentile(v[1:], 100 - a))]


def p_two_sided(v):
    d = v[1:]; return float(min(1, 2 * min((1 + (d <= 0).sum()) / (len(d) + 1), (1 + (d >= 0).sum()) / (len(d) + 1))))


def draw_abc(scored, pair, y, X, group, repeat=B, seed_id=SEED_ID):
    """X[pair][side] (scored images of the pair, configurations). Returns {group: H (resamples + 1, pairs, configurations)}: leaky minus clean, for every cluster resample.
    The clusters are drawn jointly for all 10 pairs, because a cluster can be scored in several pairs."""
    rng = np.random.default_rng(seed_id); name, code = np.unique(scored.cluster.values, return_inverse=True); C = len(name)
    output = {t: np.zeros((repeat + 1, len(pair), X[pair[0]]["leaky"].shape[1]), np.float32) for t in group}; level = {t: {b: np.zeros((len(pair), X[pair[0]]["leaky"].shape[1])) for b in SIDE_ABC} for t in group}
    M = {}
    for j, k in enumerate(pair):
        i = np.flatnonzero(scored.pair.values == k); q = scored.iloc[i]
        for t, choose in group.items():
            w = choose(q).astype(float)
            M[j, t] = code[i], {b: count_table(y[i], X[k][b], w).reshape(len(i), -1) for b in SIDE_ABC}
    for a in range(0, repeat + 1, 500):
        n = min(500, repeat + 1 - a); W = rng.multinomial(C, np.full(C, 1 / C), size=n).astype(np.float32)
        if a == 0:
            W[0] = 1
        for (j, t), (m, D) in M.items():
            f = {b: f1((W[:, m] @ D[b]).reshape(n, -1, 6)) for b in SIDE_ABC}
            output[t][a:a + n, j] = f["leaky"] - f["clean"]
            if a == 0:
                for b in SIDE_ABC:
                    level[t][b][j] = f[b][0]
    return output, level


def pooled_pairs(H, seed_id=SEED_ID + 1):
    """Also resamples the split pairs. H (resamples + 1, pair, configuration) -> (resamples + 1, configuration)."""
    n = H.shape[1]; W = np.random.default_rng(seed_id).multinomial(n, np.full(n, 1 / n), size=H.shape[0]) / n; W[0] = 1 / n
    return np.einsum("bk,bkc->bc", W, H)


def t_corrected(d, ratio):
    """t interval with the Nadeau-Bengio correction for partly overlapping splits. d: one number per pair. ratio = test size / training size."""
    n = len(d); s = np.sqrt((1 / n + ratio) * d.var(ddof=1)); h = stats.t.ppf(0.975, n - 1) * s
    return [round(float(v), 4) for v in (d.mean(), d.mean() - h, d.mean() + h)]


GROUP = {"common": lambda q: q.weights.values, "related": lambda q: (q.level != "without").values, "control": lambda q: (q.level == "without").values, "unweighted": lambda q: np.ones(len(q)),
        "same_original": lambda q: (q.level == "same_original").values, "near_duplicate": lambda q: (q.level == "near_duplicate").values}


def analysis_abc(scored, y, X, ratio=0.25, repeat=B):
    """scored: table of the scored images of group abc (pair, cluster, level, weight). y: labels. X[pair][side]: 0/1 predictions in the order of CH5."""
    pair = sorted(X); H, level = draw_abc(scored, pair, y, X, GROUP, repeat); G = {t: pooled_pairs(h) for t, h in H.items()}
    output = {"n_pairs": len(pair), "group": {}}
    for t in GROUP:
        g = G[t]; r = {c: {"leaky": round(float(level[t]["leaky"][:, i].mean()), 4), "clean": round(float(level[t]["clean"][:, i].mean()), 4), "gap": brief(g[:, i]), "interval_90": brief(g[:, i], 90), "t_corrected": t_corrected(H[t][0, :, i], ratio), "by_pair": [round(float(v), 3) for v in H[t][0, :, i]]} for i, c in enumerate(CH5)}
        m = g[:, :4].mean(1); r["AVG4"] = {"gap": brief(m), "interval_90": brief(m, 90), "t_corrected": t_corrected(H[t][0, :, :4].mean(1), ratio), "by_pair": [round(float(v), 3) for v in H[t][0, :, :4].mean(1)]}
        output["group"][t] = r
    output["related_minus_control"] = {**{c: brief((G["related"] - G["control"])[:, i]) for i, c in enumerate(CH5)}, "AVG4": brief((G["related"] - G["control"])[:, :4].mean(1))}
    h1, h2, h3 = G["common"][:, :4].mean(1), G["common"][:, 4], G["common"][:, 4] - G["common"][:, 3]
    output["hypothesis"], following = [], True
    for t, v in (("H1: mean of the four old configurations differs from 0", h1), ("H2: ResNet18 trained in full differs from 0", h2), ("H3: ResNet18 trained in full differs from ResNet18 with only the last block opened", h3)):
        p = p_two_sided(v); passed = following and p < 0.05; output["hypothesis"].append({"name": t, "gap": brief(v), "p": round(p, 4), "conclusion": "null hypothesis rejected" if passed else "no conclusion" if following else "not considered, because an earlier hypothesis was not supported"}); following = passed
    k = output["group"]["control"]["AVG4"]["interval_90"]; output["equivalent_controls"] = {"edges": EDGES, "interval_90": k, "passed": bool(-EDGES < k[1] and k[2] < EDGES)}
    return output


def analysis_A(scored, y, X, repeat=B):
    """Combines 10 parts: every shot of dataset A is scored exactly once. Resamples the parts, then blocks of 5 consecutive shots within a part."""
    rng = np.random.default_rng(SEED_ID + 2); pair = sorted(X); c = scored.reset_index(drop=True)
    block, code = np.unique(c.block.values, return_inverse=True); block_part = pd.Series(c.pair.values).groupby(code).first().values
    Z = np.zeros((len(c), len(SIDE_A), len(PARENT)), int)
    for k in pair:
        i = np.flatnonzero(c.pair.values == k)
        for j, b in enumerate(SIDE_A):
            Z[i, j] = X[k][b]
    D = np.zeros((len(block), len(SIDE_A) * len(PARENT) * 6), np.float32); np.add.at(D, code, count_table(y, Z.reshape(len(c), -1), np.ones(len(c))).reshape(len(c), -1))
    W = np.zeros((repeat + 1, len(block)), np.float32); W[0] = 1; tt = [np.flatnonzero(block_part == k) for k in pair]
    Wp = rng.multinomial(len(pair), np.full(len(pair), 1 / len(pair)), size=repeat)
    for j, i in enumerate(tt):
        W[1:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), size=repeat) * Wp[:, [j]]
    F = f1((W @ D).reshape(repeat + 1, len(SIDE_A), len(PARENT), 6)); output = {"n_parts": len(pair), "shots": len(c), "block": len(block), "score": {b: {x: round(float(F[0, j, i]), 4) for i, x in enumerate(PARENT)} for j, b in enumerate(SIDE_A)}}
    for name, a, b in (("copies_minus_other_shot", 0, 1), ("other_shot_minus_distant", 1, 2), ("copies_minus_distant", 0, 2)):
        h = F[:, a] - F[:, b]; output[name] = {**{x: brief(h[:, i]) for i, x in enumerate(PARENT)}, "AVG3": brief(h.mean(1))}
    return output


def read_results(DL, RESULTS_DIR):
    """Reads the predictions of the finished runs. Uses only pairs (parts) for which all runs are present."""
    DL, RESULTS_DIR = Path(DL), Path(RESULTS_DIR); nd = pd.read_csv(DL / "images.csv", dtype=str); scored = pd.read_csv(DL / "scored.csv", dtype={"level": str, "block": str, "sha256": str}, keep_default_na=False)
    scored["weights"] = scored.weights.astype(float); scored["cluster"] = nd.cluster.values[scored.pos]; y = (nd.label == "Rotten").astype(int).values
    pos = np.load(RESULTS_DIR / "image_order.npy"); joined = np.full(len(nd), -1); joined[pos] = np.arange(len(pos)); scored = scored[joined[scored.pos] >= 0].reset_index(drop=True)
    P = {}
    for f in RESULTS_DIR.glob("*/metrics.json"):
        h = json.loads(f.read_text(encoding="utf-8"))["config"]; P[h["group"], h["pair"], h["side"], f"{h['net']} {h['variant']}"] = (np.load(f.parent / "predictions.npy") > 0.5).astype(int)
    output = {}
    for group, SIDE, CH in (("abc", SIDE_ABC, CH5), ("A", SIDE_A, PARENT)):
        pair = [k for k in sorted(set(scored.pair[scored.group == group])) if all((group, k, b, c) in P for b in SIDE for c in CH)]
        q = scored[(scored.group == group) & scored.pair.isin(pair)].reset_index(drop=True)
        output[group] = q, y[q.pos.values], {k: {b: np.stack([P[group, k, b, c][joined[q.pos.values[q.pair.values == k]]] for c in CH], 1) for b in SIDE} for k in pair}
    return nd, y, joined, P, output


def ordinary_score(nd, y, joined, P, DL, pair):
    """'Usually reported' score: leaky model, every random test image once, then one image per cluster. Descriptive only, without confidence intervals."""
    T = np.load(Path(DL) / "split.npz"); output = {c: [] for c in CH5}
    for k in pair:
        v = T[f"test__{k:02d}"]; v = v[joined[v] >= 0]; unit = ~pd.Series(nd.cluster.values[v]).duplicated().values
        for c in CH5:
            x = P["abc", k, "leaky", c][joined[v]][:, None]; D = count_table(y[v], x, np.ones(len(v)))
            output[c].append([float(f1(D.sum(0))[0]), float(f1(D[unit].sum(0))[0])])
    return {c: [round(float(z), 4) for z in np.mean(v, 0)] for c, v in output.items()}


def execute(DL, RESULTS_DIR, write=True, repeat=B):
    nd, y, joined, P, R = read_results(DL, RESULTS_DIR); output = {}
    tt = json.loads((Path(DL) / "summary_stage1.json").read_text(encoding="utf-8")); output["package_hash"] = tt["package_hash"]
    q, yy, X = R["abc"]
    if X:
        t = tt["split"]["abc"]; ti = float(np.mean([v["random_test_clusters"] / v["clean_train_clusters"] for v in t])); output["abc"] = {"ratio_test_train": round(ti, 4), **analysis_abc(q, yy, X, ti, repeat)}; output["abc"]["ordinary_score"] = ordinary_score(nd, y, joined, P, DL, sorted(X))
    q, yy, X = R["A"]
    if X:
        output["A"] = analysis_A(q, yy, X, repeat)
    f = Path(RESULTS_DIR) / "neighbours.csv"
    if f.is_file():                                              # nearest neighbour: no learning, only memory
        g = pd.read_csv(f); g["right"] = y[g.pos] == y[g.nearest_pos]; g = g.merge(pd.read_csv(Path(DL) / "scored.csv", keep_default_na=False)[["group", "pair", "pos", "level", "weights"]], on=["group", "pair", "pos"], validate="m:1")
        g["rel"] = np.where(g.level == "without", "control", np.where(g.level == "A", "A", "related")); m = []
        for (n, l, b), v in g.groupby(["group", "rel", "side"]):
            z = [float(f1(count_table(y[u.pos.values], y[u.nearest_pos.values][:, None], np.ones(len(u))).sum(0))[0]) for _, u in v.groupby("pair")]; m.append({"group": n, "image": l, "side": b, "macro_f1": round(float(np.mean(z)), 4), "cos_median": round(float(v.cos.median()), 4)})
        output["neighbours"] = m
    if write:
        (Path(RESULTS_DIR) / "results_stage1.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    return output


def print_out(output):
    v = lambda t: f"{t[0]:+.2f} ({t[1]:.2f} to {t[2]:.2f})"
    if "abc" in output:
        a = output["abc"]; print(f"\nPART 1. Union A + B + C, {a['n_pairs']} split pairs. Difference in Macro-F1 (leaky minus clean), points, 95% interval:")
        print(pd.DataFrame({t: {c: v(x["gap"]) for c, x in a["group"][k].items()} for t, k in (("all test clusters (weighted)", "common"), ("images with related images", "related"), ("control", "control"))}).to_string())
        for g in a["hypothesis"]:
            print(f"  {g['name']}: {v(g['gap'])}, p = {g['p']}: {g['conclusion']}")
        print(f"  The control lies entirely within ±{EDGES} points (90% interval):", "yes" if a["equivalent_controls"]["passed"] else "no")
    if "A" in output:
        a = output["A"]; print(f"\nPART 2. Dataset A alone, {a['shots']} shots, {a['n_parts']} parts:"); print(pd.DataFrame(a["score"]).round(2).to_string())
        print(pd.DataFrame({t: {c: v(x) for c, x in a[k].items()} for t, k in (("with copies − other shots", "copies_minus_other_shot"), ("other shots − distant in time", "other_shot_minus_distant"))}).to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); print_out(execute(sys.argv[1], sys.argv[2]))
