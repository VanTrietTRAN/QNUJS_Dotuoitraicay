# DG37, stage E - EXPLORATORY, written AFTER the results of stage E were known. (1) Are the pairs of dataset A that were captured more than 10 minutes apart but have high scores the same picture captured from the screen twice: looks at the rhythm of the captures.
# (2) If so, do the training sets of experiment 2 (split by capture time) still contain duplicates, and how do the two differences of experiment 2 change without those images.
# (3) Counts the checked images of experiment 1 at every threshold (with the definition of "checked" of analysis_stage_E.py).
# Run: python -B exploratory_stage_E_dataset_A.py      (under one minute). Writes 3_results/stage_E/exploratory_dataset_A.json
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True; CODE = Path(__file__).resolve().parent; sys.path.insert(0, str(CODE))
import dg37_detector as dt
import dg37_stage1_analysis as pt

O = CODE.parents[1]; R = O / "3_results"; nd, y, joined, P, D = pt.read_results(R / "notebook_3", R / "notebook_4"); q, yy, X = D["A"]; Z = np.load(R / "notebook_3" / "split.npz"); n = len(nd)
x = pd.read_csv(R / "stage_E" / "compared_pairs.csv.gz", usecols=["a", "b", "having", "score", "common_part"]); L = dt.pair_kind(x, nd); t = dt.capture_time(nd); nh = (nd.category + "/" + nd.label).values; _, group = np.unique(nd.cluster_name.values, return_inverse=True); output = {"note": "EXPLORATORY, written after the results of stage E were known."}

# (1) rhythm of repeated captures: a high-score pair has another pair (other images) with the same time offset within 10 seconds, captured within 2 minutes on both occasions
v = x[L["distant"] & (x.common_part >= dt.EXTRA)]; g = pd.DataFrame({"nh": nh[v.a.values], "lo": np.minimum(t[v.a.values], t[v.b.values]), "hi": np.maximum(t[v.a.values], t[v.b.values]), "d": v.score.values}).groupby(["nh", "lo", "hi"]).d.max().reset_index()


def rhythm(v, s=10):
    k = 0
    for _, w in v.groupby("nh"):
        lo, hi = w.lo.values, w.hi.values; near = np.abs(lo[:, None] - lo[None]); k += int(((np.abs((hi - lo)[:, None] - (hi - lo)[None]) <= s) & (near <= 120) & (near > 0) & (np.abs(hi[:, None] - hi[None]) > 0)).any(1).sum())
    return k


high, low, rng = g[g.d >= .8], g[g.d < .3], np.random.default_rng(20261225); num = high.nh.value_counts(); nul = [rhythm(pd.concat([low[low.nh == h].sample(c, random_state=int(rng.integers(1 << 30))) for h, c in num.items()])) for _ in range(1000)]
output["reshoot_rhythm"] = {"distant_original_pairs": len(g), "score_from_0.8": len(high), "score_0.55_upto_0.8": int(((g.d >= .55) & (g.d < .8)).sum()), "below_0.5": int((g.d < .5).sum()), "same_rhythm": rhythm(high), "random_mean": round(float(np.mean(nul)), 1), "random_largest": int(max(nul)), "n_reps": 1000}

# (2) experiment 2
true = x.b.values < n; pair = sorted(X); output["experiment_2"] = {}; output["n_checked_images"] = {}; q1 = D["abc"][0]
for ng in (.5, .7, .8, .88, .92):
    ok = dt.is_same_image(x, ng) & true; adj = defaultdict(set)
    for u, w in zip(group[x.a.values[ok]], group[x.b.values[ok]]):
        if u != w:
            adj[u].add(w); adj[w].add(u)
    condition = [0, 0, 0, 0]                      # related checked, related total, control checked, control total (summed over 10 splits)
    for k in sorted(set(q1.pair)):
        T1, T2 = (set(group[Z[f"abc__{k:02d}__{b}"]]) for b in ("leaky", "clean")); h = q1[q1.pair == k]
        for u, m in zip(group[h.pos.values], h.level.values):
            r_, s_ = (u in T or not adj[u].isdisjoint(T) for T in (T1, T2)); i = 2 * (m == "without"); condition[i] += int((not s_) and (r_ if m != "without" else not r_)); condition[i + 1] += 1
    output["n_checked_images"][str(ng)] = condition; having = {}
    for b in ("other_shot", "distant"):
        c = np.zeros(len(q), bool)
        for k in pair:
            T = set(group[Z[f"A__{k:02d}__{b}"]]); s = (q.pair == k).values; assert not any(u in T for u in group[q.pos.values[s]]); c[s] = [not adj[u].isdisjoint(T) for u in group[q.pos.values[s]]]
        having[b] = c
    r = {"shots": len(q), "has_recapture_in_train": {b: [int(c.sum()), round(100 * float(c.mean()), 1)] for b, c in having.items()}}
    for name, keep in (("drop_if_in_distant", ~having["distant"]), ("drop_if_in_other_shot_or_distant", ~(having["other_shot"] | having["distant"]))):
        X2 = {k: {b: z[keep[(q.pair == k).values]] for b, z in X[k].items()} for k in pair}; a = pt.analysis_A(q[keep].reset_index(drop=True), yy[keep], X2); r[name] = {"remaining": int(keep.sum()), **{k: a[k] for k in a if "minus" in k}}
    output["experiment_2"][str(ng)] = r
(R / "stage_E" / "exploratory_dataset_A.json").write_text(json.dumps(output, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(output["reshoot_rhythm"], output["n_checked_images"])
for k, r in output["experiment_2"].items():
    print(k, r["has_recapture_in_train"])
    for t_ in ("drop_if_in_distant", "drop_if_in_other_shot_or_distant"):
        print("   ", t_, r[t_]["remaining"], {a: {b: c for b, c in w.items() if b.startswith(("DEV", "ResNet18 whole"))} for a, w in r[t_].items() if isinstance(w, dict)})
