# DG37 - numbers requested by the mentor in the comments on v15 (29 Dec 2026). EXPLORATORY, written after all training results were known. No training, no images needed.
# Run: python -B further_checks_v15.py  ->  3_results/numbers_further_checks_v15.json      (about one minute, in parallel)
# label: drops or corrects the images whose original label both viewers judged wrong. produce: leaves every kind of produce out of experiment 2 in turn (drops its images and computes Macro-F1 over the remaining classes). threshold_092: keeps only related images whose relatives share the name or have a detector score of at least 0.92.
import collections, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
from choose_label_check import L, R, load
REP, SEED_ID = int(os.environ.get("DG37_REP", 10000)), 20261229


def by_pair(D, cls, cluster, seed_id=SEED_ID, repeat=REP):
    """Mean gain of the two 24-class networks. 95% interval: resamples the clusters (jointly for all split pairs) and the split pairs. Returns the estimate, the bootstrap interval, the t interval with the Nadeau-Bengio correction, and the number of split pairs with a positive gain."""
    _, code = np.unique(cluster[D.pos.to_numpy()], return_inverse=True); C = code.max() + 1; rng = np.random.default_rng(seed_id); G = np.zeros((repeat + 1, 10), np.float32); K = []
    for k in range(10):
        s = (D.pair == k).to_numpy(); d = D[s]; r = (d.level != "without").to_numpy(); w, y = d.w.to_numpy(), d.y.to_numpy(); n = len(d); A = {}
        for m in ("r18", "cnx"):
            for z in ("having", "wo"):
                tp, sample = np.zeros((n, 24), np.float32), np.zeros((n, 24), np.float32); i = np.arange(n)
                for p, h in ((d[f"{m}_{z}"].to_numpy(), w * r), (d[m + "_1"].to_numpy(), .5 * w * ~r), (d[m + "_2"].to_numpy(), .5 * w * ~r)):
                    np.add.at(tp, (i, y), h * (p == y)); np.add.at(sample, (i, y), h); np.add.at(sample, (i, p), h)
                A[m, z] = tp[:, cls], sample[:, cls]
        K.append((code[s], A))
    for a in range(0, repeat + 1, 500):
        b = min(repeat + 1, a + 500); W = np.bincount((rng.integers(0, C, (b - a, C)) + np.arange(b - a)[:, None] * C).ravel(), minlength=(b - a) * C).reshape(b - a, C).astype(np.float32); W[0] = 1 if a == 0 else W[0]
        for k, (j, A) in enumerate(K):
            Wk = W[:, j]; f = lambda q: (200 * np.divide(Wk @ q[0], Wk @ q[1], out=np.zeros((b - a, len(cls)), np.float32), where=(Wk @ q[1]) > 0)).mean(1); G[a:b, k] = np.mean([f(A[m, "having"]) - f(A[m, "wo"]) for m in ("r18", "cnx")], 0)
    i = rng.integers(0, 10, (repeat, 10)); q = np.percentile(np.take_along_axis(G[1:], i, 1).mean(1), [2.5, 97.5]); g = G[0].astype(float)
    from scipy import stats
    Z = np.load(L / "stage_cd" / "split_cd.npz"); ti = float(np.mean([len(Z[f"{k:02d}__test"]) / len(Z[f"{k:02d}__1"]) for k in range(10)])); h = stats.t.ppf(.975, 9) * (g.var(ddof=1) * (.1 + ti)) ** .5; r3 = lambda v: round(float(v), 3)
    return {"est": [r3(g.mean()), r3(q[0]), r3(q[1])], "t": [r3(g.mean()), r3(g.mean() - h), r3(g.mean() + h)], "n_pairs_positive": int((g > 0).sum())}


def jobs(name):
    nd, cluster, category, y, D, M = load(); cls = np.array(sorted(set.intersection(*[set(g.y) for _, g in D.groupby("pair")]))); rel = (D.level != "without").to_numpy(); wrong = rel & np.all([D[m + "_wo"] != D.y for m in M], 0)
    if name == "orig": return by_pair(D, cls, cluster)
    if name == "left_out_94": return by_pair(D[~wrong], cls, cluster)
    if name in ("wrong_labels_left_out", "corrected_label"):
        K = pd.read_csv(L / "label_check_key.csv").set_index("code"); a, b = (pd.read_csv(R / "label_check" / f"label_check_{n}.csv").set_index("code").loc[K.index] for n in ("person_1", "person_2")); new = {}
        for m, g in K.iterrows():
            q = [(a[c][m] if a[c][m] == b[c][m] and a[c][m] != "Unsure" else g[e]) for c, e in (("category", "category"), ("state", "label"))]
            if q != [g.category, g.label]: new[g.pos] = 2 * category.index(q[0]) + (q[1] == "Rotten")
        assert len(new) == 20
        if name == "wrong_labels_left_out": return by_pair(D[~D.pos.isin(list(new))], cls, cluster)
        E = D.copy(); E["y"] = [new.get(v, c) for v, c in zip(D.pos, D.y)]; return by_pair(E, cls, cluster)
    if name.startswith("left_out_"):
        c = category.index(name[9:]); c = [2 * c, 2 * c + 1]; return by_pair(D[~D.y.isin(c)], np.setdiff1d(cls, c), cluster)
    if name == "threshold_092":
        Z = np.load(L / "stage_cd" / "split_cd.npz"); t = Z["name"]; P = pd.read_csv(R / "stage_E" / "compared_pairs.csv.gz"); n = len(nd); l = nd.category.to_numpy(); P = P[(P.a < n) & (P.b < n) & (P.score >= .92)]; P = P[l[P.a] == l[P.b]]; adj = collections.defaultdict(set)
        for u, v in zip(t[P.a], t[P.b]): adj[u].add(v); adj[v].add(u)
        having = np.zeros(len(D), bool)
        for k in range(10):
            tr = {z: set(t[Z[f"{k:02d}__{z}"]].tolist()) for z in "12"}
            for i in np.flatnonzero(rel & (D.pair == k).to_numpy()): s = tr["2" if D.level[i] == "X" else "1"]; having[i] = t[D.pos[i]] in s or bool(adj[t[D.pos[i]]] & s)
        E = D[~rel | having].copy(); r = E.level != "without"; f = D[rel].groupby(["pair", "y"]).w.sum() / E[r].groupby(["pair", "y"]).w.sum(); E.loc[r, "w"] = E.w[r] * [f[z] for z in zip(E.pair[r], E.y[r])]
        return {"n_images": [int(having.sum()), int(rel.sum())], **by_pair(E, cls, cluster)}
    if name == "tally":
        S = D[wrong]; same = np.all([S[m + "_wo"] == S.r18_wo for m in M], 0); pooled = {m: [] for m in ("r18", "cnx")}
        having4 = int(np.all([S[m + "_having"] == S.y for m in M], 0).sum()); return {"run": len(S), "image": int(S.pos.nunique()), "four_nets_same_label": int(same.sum()), "same_produce_opposite_freshness": int((same & (S.r18_wo // 2 == S.y // 2)).sum()), "with_relatives_all_four_give_original_label": having4}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); Q = ["Apple", "Banana", "BellPepper", "Carrot", "Cucumber", "Mango", "Okra", "Orange", "Potato", "Strawberry", "Tomato"]; V = ["tally", "orig", "left_out_94", "wrong_labels_left_out", "corrected_label", "threshold_092"] + ["left_out_" + q for q in Q]
    with ProcessPoolExecutor(6) as ex: output = {"note": "Exploratory, written after all results were known. Gain in Macro-F1 of the two 24-class networks in experiment 2: [estimate, lower, upper limit of the 95% interval], percentage points.", **dict(zip(V, ex.map(jobs, V)))}
    if REP == 10000: (R / "numbers_further_checks_v15.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in output.items(): print(k, v)
