# DG37, stage C+D - analysis by 1_data/PLAN_STAGE_CD.md. Written and tested on simulated predictions BEFORE training.
# Reads: 3_results/notebook_3/images.csv, 1_data/stage_cd/, 3_results/stage_cd/ (unpacked dg37_stage_cd.zip). Writes 3_results/stage_cd/results_stage_cd.json
# Run: python -B analysis_stage_cd.py [folder with the results]      (under two minutes)
import hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.dont_write_bytecode = True; CODE = Path(__file__).resolve().parent; sys.path.insert(0, str(CODE))
import dg37_stage_cd as cd
from dg37_stage1_analysis import pooled_pairs, p_two_sided, t_corrected, brief
from original_hash import original_hash

O = CODE.parents[1]; CH = ("r18_2_plain", "r18_2_aug", "r18_24_aug", "cnx_24_aug"); REP, SEED_ID = 10000, 53


def read(R):
    """P[pair, configuration, train] = predicted class of every test image of that pair. Uses only pairs with all 8 runs."""
    P, message = {}, []
    for f in sorted(Path(R).glob("pair*/metrics.json")):
        h = json.loads(f.read_text(encoding="utf-8"))["config"]; P[h["pair"], h["config"], h["train"]] = np.load(f.parent / "predictions.npz")["predicted"].astype(int); message.append(h)
    pair = [k for k in range(cd.N_PAIRS) if all((k, c, b) in P for c in CH for b in cd.SIDE)]; return P, pair, message


def macro(T, K):
    """T (..., 3K): (correct, predicted, true) by class -> Macro-F1 (%) over the classes K."""
    T = T.reshape(*T.shape[:-1], 3, -1)[..., K]; return 100 * np.mean(2 * T[..., 0, :] / np.maximum(T[..., 1, :] + T[..., 2, :], 1e-12), -1)


def tables(y, part, C):
    """parts: list of (row positions, predictions, weights). Returns a sparse matrix (rows, 3C)."""
    h, c, v = [], [], []
    for i, d, w in part:
        right = d == y[i]; h += [i[right], i, i]; c += [y[i][right], C + d, 2 * C + y[i]]; v += [w[right], w, w]
    return sparse.csr_matrix((np.concatenate(v), (np.concatenate(h), np.concatenate(c))), shape=(len(y), 3 * C))


def compute(nd, cluster, Z, scored, P, pair, repeat=REP):
    n2, n24 = cd.class_label(nd, 2), cd.class_label(nd, 24); _, code = np.unique(cluster, return_inverse=True); C_ = code.max() + 1; rng = np.random.default_rng(SEED_ID); q = {k: scored[scored.pair == k].reset_index(drop=True) for k in pair}; POS = {k: {v: i for i, v in enumerate(Z[f"{k:02d}__test"].tolist())} for k in pair}
    classes24 = sorted(set.intersection(*[set(n24[g.pos]) for g in q.values()])); B, KL = {}, {}                       # only classes with scored images in every pair
    for k in pair:
        g = q[k]; j = np.array([POS[k][v] for v in g.pos]); m = g.level.values; w = g.weights.values; al = np.arange(len(g)); T, X, dc = (al[m == t] for t in ("T", "X", "without")); rel = np.r_[T, X]
        for c in CH:
            K = cd.CONFIG[c][1]; p1, p2 = P[k, c, 1][j], P[k, c, 2][j]
            for t, y, a, b, s in ((c, (n2 if K == 2 else n24)[g.pos.values], p1, p2, K), *([(c + "|freshness", n2[g.pos.values], p1 % 2, p2 % 2, 2)] if K == 24 else [])):
                KL[t] = np.arange(2) if s == 2 else np.array(classes24); d_, h_ = np.where(m == "T", a, b), np.where(m == "T", b, a); W1 = np.ones(len(g)); changed = [(dc, a[dc], .5 * W1[dc]), (dc, b[dc], .5 * W1[dc])]
                def added(name, having, without):
                    B[name, t, k] = (tables(y, having, s), tables(y, without, s))
                added("main", [(rel, d_[rel], w[rel]), *changed], [(rel, h_[rel], w[rel]), *changed]); added("related", [(rel, d_[rel], W1[rel])], [(rel, h_[rel], W1[rel])])
                if "|" not in t:
                    added("control_train1_minus_train2", [(dc, a[dc], W1[dc])], [(dc, b[dc], W1[dc])])
                    added("one_direction_T", [(T, a[T], 2 * w[T]), (dc, a[dc], W1[dc])], [(T, b[T], 2 * w[T]), (dc, b[dc], W1[dc])]); added("one_direction_X", [(X, b[X], 2 * w[X]), (dc, b[dc], W1[dc])], [(X, a[X], 2 * w[X]), (dc, a[dc], W1[dc])])
                    for name, keep in (("drop_hash_suspects", g.still_hash_suspect.values == 0), ("only_same_name", (g.same_name.values == 1) | (m == "without"))):
                        L, D = rel[keep[rel]], dc[keep[dc]]; dd = [(D, a[D], .5 * W1[D]), (D, b[D], .5 * W1[D])]; added(name, [(L, d_[L], w[L]), *dd], [(L, h_[L], w[L]), *dd])
    key_name = sorted({(a, b) for a, b, _ in B}); H = {(a, b): np.zeros((repeat + 1, len(pair), 2), np.float32) for a, b in key_name}
    ERR = {c: np.zeros((repeat + 1, len(pair), 3)) for c in CH}                      # errors with relatives seen, errors without, number of related images
    for a0 in range(0, repeat + 1, 1000):
        s = min(1000, repeat + 1 - a0); W = np.bincount((rng.integers(0, C_, (s, C_)) + np.arange(s)[:, None] * C_).ravel(), minlength=s * C_).reshape(s, C_).astype(np.float32)
        if a0 == 0:
            W[0] = 1
        for j, k in enumerate(pair):
            Wk = W[:, code[q[k].pos.values]].T
            for a, b in key_name:
                r = [(M.T @ Wk).T for M in B[a, b, k]]; H[a, b][a0:a0 + s, j] = np.stack([macro(x, KL[b]) for x in r], 1)
                if a == "related" and "|" not in b:
                    L = len(r[0][0]) // 3; ERR[b][a0:a0 + s, j] = np.stack([r[i][:, 2 * L:].sum(1) - r[i][:, :L].sum(1) for i in (0, 1)] + [r[0][:, 2 * L:].sum(1)], 1)
    ti = float(np.mean([len(Z[f"{k:02d}__test"]) / len(Z[f"{k:02d}__1"]) for k in pair])); diff = {x: h[..., 0] - h[..., 1] for x, h in H.items()}
    def short(D):                                                                   # D (resamples + 1, pair): one quantity for every split pair
        v = pooled_pairs(D[:, :, None], SEED_ID + 1)[:, 0]; t = t_corrected(D[0].astype(float), ti); return {"gap": brief(v), "p": round(p_two_sided(v), 4), "t_corrected": t, "by_pair": [round(float(z), 3) for z in D[0]]}
    output = {"n_pairs": len(pair), "n_classes_in_f1": len(classes24), "ratio_test_train": round(ti, 4), "score": {f"{a}|{b}": [round(float(z), 3) for z in h[0].mean(0)] for (a, b), h in H.items() if a in ("main", "related")}}
    output["gain"] = {a: {b: short(diff[a, b]) for a2, b in key_name if a2 == a} for a in sorted({a for a, _ in key_name})}
    AVG24 = lambda a: (diff[a, "r18_24_aug"] + diff[a, "cnx_24_aug"]) / 2
    for a in output["gain"]:
        output["gain"][a]["AVG24"] = short(AVG24(a))
    output["hypothesis"], following = [], True
    for t, D in (("H1: 24 classes, mean of two networks, differs from 0", AVG24("main")), ("H2: ResNet18, 24 classes differ from 2 classes", diff["main", "r18_24_aug"] - diff["main", "r18_2_aug"]), ("H3: ResNet18 with 2 classes, new recipe differs from old recipe", diff["main", "r18_2_aug"] - diff["main", "r18_2_plain"])):
        g = short(D); passed = following and g["p"] < .05; crop = passed and g["t_corrected"][1] * g["t_corrected"][2] > 0; output["hypothesis"].append({"name": t, **g, "conclusion": "supported, and the cautious interval also excludes 0" if crop else "supported, but the cautious interval still contains 0" if passed else "no conclusion" if following else "not considered, because an earlier hypothesis was not supported"}); following = passed
    output["describe"] = {"ConvNeXt minus ResNet18, 24 classes": short(diff["main", "cnx_24_aug"] - diff["main", "r18_24_aug"])}
    w = np.random.default_rng(SEED_ID + 1).multinomial(len(pair), np.full(len(pair), 1 / len(pair)), size=repeat + 1); w[0] = 1
    output["percent_errors_removed"] = {}
    for c in CH:
        S = np.einsum("bk,bkc->bc", w, ERR[c]); output["percent_errors_removed"][c] = {"removed": brief(100 * (1 - S[:, 0] / np.maximum(S[:, 1], 1e-9))), "errors_when_seen": round(100 * S[0, 0] / S[0, 2], 3), "errors_when_unseen": round(100 * S[0, 1] / S[0, 2], 3)}
    output["ordinary_score"] = ordinary(nd, cluster, Z, q, P, pair, KL, {c: H["main", c][0, :, 1] for c in CH}); return output


def ordinary(nd, cluster, Z, q, P, pair, KL, clean):
    """Usually reported score: every test image once, scored by the model that has seen its related images as under a random split (clusters removed from training 1 use model 2 and vice versa; the others take half from each). Descriptive only, without confidence intervals."""
    output = {c: [] for c in CH}
    for j, k in enumerate(pair):
        te = Z[f"{k:02d}__test"]; c1, c2 = (set(cluster[Z[f"{k:02d}__{b}"]].tolist()) for b in (1, 2)); a, b = (np.array([v in s for v in cluster[te].tolist()]) for s in (c1, c2)); al = np.arange(len(te)); h = np.where(a == b, .5, 0.); w1, w2 = np.where(a & ~b, 1., h), np.where(b & ~a, 1., h); le = ~a & ~b
        for c in CH:
            K = cd.CONFIG[c][1]; y = cd.class_label(nd, K)[te]; f = lambda g: float(macro(np.asarray(tables(y, [(al[g], P[k, c, 1][g], w1[g]), (al[g], P[k, c, 2][g], w2[g])], K).sum(0)).ravel(), KL[c])); output[c].append((f(np.ones(len(te), bool)), f(le), float(clean[c][j])))
    return {c: dict(zip(("per_image_test", "delete_images_with_related", "clean", "total_difference", "drop_on_deletion"), [round(float(z), 3) for z in (*np.mean(v, 0), np.mean([x[0] - x[2] for x in v]), np.mean([x[0] - x[1] for x in v]))])) for c, v in output.items()}


def load():
    L = O / "1_data" / "stage_cd"; nd = pd.read_csv(O / "3_results" / "notebook_3" / "images.csv", dtype=str); Z = dict(np.load(L / "split_cd.npz")); return nd, Z["cluster"], Z, pd.read_csv(L / "scored_cd.csv"), json.loads((L / "summary_cd.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); R = Path(sys.argv[1]) if len(sys.argv) > 1 else O / "3_results" / "stage_cd"; nd, cluster, Z, scored, tt = load(); P, pair, message = read(R); mk = original_hash(O / "1_data" / "PLAN_STAGE_CD.md")
    assert pair and all(h["split_hash"] == tt["split_hash"] and h["plan_hash"] == mk and h["source_hash"] == original_hash(CODE / "dg37_stage_cd.py") and h["epochs"] == 15 and h["mode"] == "complete" for h in message), "the results belong to another plan, split or code"
    output = {"plan_hash": mk, "split_hash": tt["split_hash"], "n_runs": len(P), **compute(nd, cluster, Z, scored, P, pair)}; (R / "results_stage_cd.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: output[k] for k in ("n_pairs", "n_classes_in_f1", "score", "hypothesis", "describe", "percent_errors_removed", "ordinary_score")}, ensure_ascii=False, indent=1)); print(pd.DataFrame({a: {b: f"{v['gap'][0]:.2f} ({v['gap'][1]:.2f}; {v['gap'][2]:.2f})" for b, v in r.items()} for a, r in output["gain"].items()}).to_string())
