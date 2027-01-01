# DG37, stage W - analysis by 1_data/PLAN_STAGE_W.md. Written and tested on simulated predictions BEFORE training.
# Run: python -B analysis_stage_W.py <folder with images_W.csv> <folder with split_W.npz, scored_W.csv> <folder with the unpacked runs> <folder with hash_pairs_*.csv.gz> <output json>
#      python -B analysis_stage_W.py simulate <folder with images_W.csv> <folder with the splits> <folder with the hash pairs>       (tests the analysis, needs no runs)
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

from dg37_stage_W_split import KINDS, class_label

B, SEED, NET = 10000, 71, ("r18", "cnx")


def brief(v):
    return [round(float(x), 3) for x in (v[0], np.percentile(v[1:], 2.5), np.percentile(v[1:], 97.5))]


def p_two(v):
    d = v[1:]; return round(float(min(1, 2 * min((1 + (d <= 0).sum()) / (len(d) + 1), (1 + (d >= 0).sum()) / (len(d) + 1)))), 4)


def t_corrected(d, ratio):
    n = len(d); h = stats.t.ppf(.975, n - 1) * np.sqrt((1 / n + ratio) * d.var(ddof=1)); return [round(float(v), 3) for v in (d.mean(), d.mean() - h, d.mean() + h)]


def hash_flag(nd, Z, s, H, b):
    """For every scored image with relatives in training: does the training set that holds them contain an image of the same kind with a hash match? This is what a study that searches with hashes would delete."""
    pos = pd.Series(np.flatnonzero(nd.dataset.values == b), index=nd.sha256.values[nd.dataset.values == b]); H = H[H.sha_a.isin(pos.index) & H.sha_b.isin(pos.index)]; a, c = pos[H.sha_a].values, pos[H.sha_b].values; same = nd.category.values[a] == nd.category.values[c]; a, c = a[same], c[same]; mate = {}
    for u, v in zip(np.r_[a, c].tolist(), np.r_[c, a].tolist()):
        mate.setdefault(u, set()).add(v)
    out = np.zeros(len(s), bool)
    for k, g in s.groupby("pair"):
        T = {m: set(Z[f"{b}__{k:02d}__{t}"].tolist()) for m, t in (("T", 1), ("X", 2))}; out[g.index.values] = [m != "without" and not T[m].isdisjoint(mate.get(p, ())) for p, m in zip(g.pos, g.level)]
    return out


def macro(T, K):
    T = T.reshape(*T.shape[:-1], 3, -1)[..., K]; return 100 * np.mean(2 * T[..., 0, :] / np.maximum(T[..., 1, :] + T[..., 2, :], 1e-12), -1)


def table(y, part, C):
    h, c, v = [], [], []
    for i, d, w in part:
        r = d == y[i]; h += [i[r], i, i]; c += [y[i][r], C + d, 2 * C + y[i]]; v += [w[r], w, w]
    return sparse.csr_matrix((np.concatenate(v), (np.concatenate(h), np.concatenate(c))), shape=(len(y), 3 * C))


def one_dataset(b, s, y, pred, ratio, repeat=B):
    """s: scored images of dataset b (pair, pos, cluster, level, weights, hash). pred[net, pair, side] = predicted classes of the scored images of that pair, in the order of s. Returns every number of the plan."""
    K = 2 * len(KINDS[b]); pairs = sorted(s.pair.unique()); _, code = np.unique(s.cluster.values, return_inverse=True); C = code.max() + 1; rng = np.random.default_rng([SEED, ord(b)]); idx = {k: np.flatnonzero(s.pair.values == k) for k in pairs}; Y = {k: y[s.pos.values[idx[k]]] for k in pairs}; classes = np.array(sorted(set.intersection(*[set(v) for v in Y.values()]))); A, M = {}, {}
    for k in pairs:
        g = s.iloc[idx[k]]; m, w, al = g.level.values, g.weights.values, np.arange(len(g)); rel, con = al[m != "without"], al[m == "without"]
        for n in NET:
            p1, p2 = pred[n, k, 1], pred[n, k, 2]; has, no = np.where(m == "T", p1, p2), np.where(m == "T", p2, p1); ok = lambda p: (p == Y[k]).astype(float); half = (ok(p1) + ok(p2)) / 2; wi, wo = np.where(m == "without", half, ok(has)), np.where(m == "without", half, ok(no)); R = (m != "without").astype(float); dh = g.hash.values.astype(float)
            A[n, k] = np.stack([w, w * wi, w * wo, w * R, w * R * wi, w * R * wo, w * dh, w * dh * wi, w * dh * wo, w * (1 - R) * ok(p1), w * (1 - R) * ok(p2)], 1)           # one row per scored image; all accuracies are ratios of these sums
            changed = [(con, p1[con], .5 * w[con]), (con, p2[con], .5 * w[con])]; M[n, k] = (table(Y[k], [(rel, has[rel], w[rel]), *changed], K), table(Y[k], [(rel, no[rel], w[rel]), *changed], K))
    Q = ["before", "without", "d", "r", "after_all", "drop_all", "gain", "error_all", "w_all", "d_hash", "after_hash", "drop_hash", "error_hash", "w_hash", "r_hash", "gain_left_hash", "f1_with", "f1_without", "f1_gain", "errors_with", "errors_without", "control_1_minus_2"]; H = {n: np.full((repeat + 1, len(pairs), len(Q)), np.nan, np.float32) for n in NET}
    for a in range(0, repeat + 1, 500):
        m = min(500, repeat + 1 - a); W = np.bincount((rng.integers(0, C, (m, C)) + np.arange(m)[:, None] * C).ravel(), minlength=m * C).reshape(m, C).astype(np.float64)
        if a == 0:
            W[0] = 1
        for j, k in enumerate(pairs):
            Wk = W[:, code[idx[k]]]
            for n in NET:
                with np.errstate(all="ignore"):
                    t = Wk @ A[n, k]; w, wi, wo, R, Ri, Ro, D, Di, Do, c1, c2 = t.T; con, cw = w - R, w - D; before, without, gain = wi / w, wo / w, (wi - wo) / w; after, d, r = (wi - Ri) / con, Ro / R, (wo - Ro) / con; ah, rh = (wi - Di) / cw, (wo - Do) / cw; f = [macro((x.T @ Wk.T).T, classes) for x in M[n, k]]
                    H[n][a:a + m, j] = np.stack([100 * x for x in (before, without, d, r, after, before - after, gain, before - after - gain, R / w, Do / D, ah, before - ah, before - ah - gain, D / w, rh, ah - rh)] + [f[0], f[1], f[0] - f[1], R - Ri, R - Ro, 100 * (c1 - c2) / con], 1)
    V = np.random.default_rng([SEED, 2]).multinomial(len(pairs), np.full(len(pairs), 1 / len(pairs)), size=repeat + 1) / len(pairs); V[0] = 1 / len(pairs); out = {"splits": len(pairs), "classes_scored": len(classes), "ratio_test_train": round(ratio, 4)}; H["mean"] = (H["r18"] + H["cnx"]) / 2
    for n in (*NET, "mean"):
        o = {}
        for q, name in enumerate(Q):
            X = H[n][..., q].astype(float)
            if name.startswith("errors"):
                o[name] = round(float(X[0].sum()), 1); continue
            if not np.isfinite(X[0]).all():
                o[name] = None; continue                                  # for example the accuracy after deletion when no control image is left
            v = np.einsum("bk,bk->b", V, np.nan_to_num(X, nan=float(np.nanmean(X)))); o[name] = {"value": brief(v), "p": p_two(v), "t_corrected": t_corrected(X[0], ratio), "splits_above_0": int((X[0] > 0).sum())} if name in ("drop_all", "gain", "error_all", "drop_hash", "error_hash", "f1_gain", "control_1_minus_2") else round(float(v[0]), 3)
        e1, e0 = (np.einsum("bk,bk->b", V, H[n][..., Q.index(x)].astype(float)) for x in ("errors_with", "errors_without")); o["errors_removed_percent"] = brief(100 * (1 - e1 / np.maximum(e0, 1e-9))) if e0[0] > 0 else None
        for t in ("all", "hash"):
            o[f"factor_{t}"] = round(o[f"drop_{t}"]["value"][0] / o["gain"]["value"][0], 2) if o.get(f"drop_{t}") and o["gain"]["value"][0] > 0 else None
        out[n] = o
    return out


def series(nd):
    """Capture series of the images of F: within one class, a new series starts after a pause of more than 30 seconds; files named only by a number (IMG_1234.JPG) start a new one when the number jumps by more than 5."""
    f = nd.file.str.split("/").str[-1]; t = f.str.extract(r"(20\d{6})[_-]?(\d{6})"); v = (pd.to_datetime(t[0] + t[1], format="%Y%m%d%H%M%S", errors="coerce") - pd.Timestamp("2019-01-01")).dt.total_seconds(); k = pd.to_numeric(f.str.extract(r"^IMG_(\d{4})\.")[0]); timed = v.notna(); o = pd.DataFrame({"c": nd.category + nd.label + np.where(timed, "t", "n"), "v": np.where(timed, v, k), "jump": np.where(timed, 30, 5)})[nd.dataset == "F"]; assert o.v.notna().all(), "a file name of F gives neither time nor number"
    o = o.sort_values(["c", "v"], kind="stable"); new = (o.c != o.c.shift()) | (o.v.diff() > o.jump); out = np.full(len(nd), -1); out[o.index.values] = new.cumsum().values; return out


def load(images, splits, hashes):
    nd = pd.read_csv(Path(images) / "images_W.csv", dtype=str); Z = np.load(Path(splits) / "split_W.npz"); s = pd.read_csv(Path(splits) / "scored_W.csv"); y = class_label(nd); S = {}
    for b in "FS":
        g = s[s.dataset == b].reset_index(drop=True); g["hash"] = hash_flag(nd, Z, g, pd.read_csv(Path(hashes) / f"hash_pairs_{b}.csv.gz"), b); S[b] = (g, float(np.mean([len(Z[f"{b}__{k:02d}__test"]) / len(Z[f"{b}__{k:02d}__1"]) for k in g.pair.unique()])))
    return nd, Z, y, S


def simulate(nd, Z, y, S, trials=40, repeat=400):
    """Simulated predictions: every cluster has a difficulty; relatives in training remove a given share of the errors. Counts how often the 95% interval of the gain and of D - gain excludes 0."""
    r = np.random.default_rng(5)
    for b in "FS":
        s, ratio = S[b]
        for error, extra, removed in ((.02, 0, 0), (.02, 0, .5), (.02, .03, .5), (.05, .05, .8)):
            hit = np.zeros(4)
            for _ in range(trials):
                z = r.beta(.2, .2 / error - .2, s.cluster.max() + 1); c = s.cluster.values; level = s.level.values; pred = {}
                for n in NET:
                    for k, g in s.groupby("pair"):
                        i = g.index.values; base = np.minimum(z[c[i]] + extra * (level[i] == "without"), 1); u = r.random(len(i))
                        for t in (1, 2):
                            q = base * np.where(level[i] == ("T" if t == 1 else "X"), 1 - removed, 1); pred[n, k, t] = np.where(.7 * u + .3 * r.random(len(i)) < q, (y[g.pos] + 1) % (2 * len(KINDS[b])), y[g.pos])
                o = one_dataset(b, s, y, pred, ratio, repeat)["mean"]; f = lambda e, i: 0 if e is None else float(e[i][-2] * e[i][-1] > 0); e = o["error_all" if b == "F" else "error_hash"]; hit += [f(o["gain"], "value"), f(o["gain"], "t_corrected"), f(e, "value"), f(e, "t_corrected")]
            print(f"{b}: error {error}, harder control images by {extra}, share of errors removed {removed}: interval excludes 0 for the gain {hit[0] / trials:.0%} (t {hit[1] / trials:.0%}), for D - gain {hit[2] / trials:.0%} (t {hit[3] / trials:.0%})", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "simulate":
        simulate(*load(*sys.argv[2:5]), *(int(x) for x in sys.argv[5:])); sys.exit()
    images, splits, runs, hashes, target = sys.argv[1:6]; nd, Z, y, S = load(images, splits, hashes); summary = json.loads((Path(splits) / "summary_W_split.json").read_text()); P, meta = {}, set()
    for f in sorted(Path(runs).glob("pair*/metrics.json")):
        h = json.loads(f.read_text())["config"]; P[h["config"], h["pair"], h["train"]] = np.load(f.parent / "predictions.npz", allow_pickle=False)["predicted"].astype(int); meta.add((h["split_hash"], h["plan_hash"], h["source_hash"], h["epochs"], h["mode"]))
    assert len(meta) == 1 and next(iter(meta))[0] == summary["split_hash"] and next(iter(meta))[3:] == (15, "complete"), meta; out = {"hashes": next(iter(meta))[:3], "runs": len(P)}
    for b in "FS":
        s, ratio = S[b]; full = [k for k in range(10) if all((f"{n}_{b}", k, t) in P for n in NET for t in (1, 2))]; s = s[s.pair.isin(full)].reset_index(drop=True); at = {k: {v: i for i, v in enumerate(Z[f"{b}__{k:02d}__test"].tolist())} for k in full}; pred = {(n, k, t): P[f"{n}_{b}", k, t][[at[k][v] for v in s.pos[s.pair == k]]] for n in NET for k in full for t in (1, 2)}; out[b] = one_dataset(b, s, y, pred, ratio)
        if b == "F":                                                             # second interval: whole capture series are drawn instead of clusters; accuracy only, because small classes may be missing from a draw
            q = one_dataset(b, s.assign(cluster=series(nd)[s.pos.values]), y, pred, ratio); out[b]["drawn_by_series"] = {"series": int(len(np.unique(series(nd)[s.pos.values]))), **{n: {x: q[n][x]["value"] for x in ("drop_all", "gain", "error_all")} for n in (*NET, "mean")}}
        out[b]["scored"] = s.groupby("pair")["level"].value_counts().unstack(fill_value=0).agg(["min", "max"]).to_dict(); out[b]["related_with_hash_match_percent"] = round(100 * float(s.hash[s.level != "without"].mean()), 1)
    Path(target).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
