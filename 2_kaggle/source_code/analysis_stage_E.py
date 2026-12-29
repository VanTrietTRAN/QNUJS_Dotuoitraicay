# DG37, stage E - computes the results by 1_data/PLAN_STAGE_E.md. Written and tested on simulated results BEFORE notebook 6 was run.
# Reads 3_results/stage_E (unpacked dg37_stage_E.zip) and the old predictions of notebook 4. No training, no images needed. Writes 3_results/stage_E/results_stage_E.json.
# Run: python -B analysis_stage_E.py [folder with the stage E results]      (under one minute)
import hashlib, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dg37_detector as dt
import dg37_stage1_analysis as pt
from original_hash import original_hash

O = Path(__file__).resolve().parents[2]; R = O / "3_results"; DL, RESULTS_DIR = R / "notebook_3", R / "notebook_4"; E_ = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "stage_E"; C5, REP = pt.CH5, pt.B
nd, y, joined, P, D = pt.read_results(DL, RESULTS_DIR); q, yy, X = D["abc"]; pair = sorted(X); Z = np.load(DL / "split.npz"); x = pd.read_csv(E_ / "compared_pairs.csv.gz"); make = pd.read_csv(E_ / "self_made_images.csv"); tt = json.loads((E_ / "summary_stage_E.json").read_text(encoding="utf-8")); n = len(nd)
code_wo = original_hash(O / "1_data" / "PLAN_STAGE_E.md")
assert tt["plan_hash"] == code_wo and tt["package_hash"] == "bd1ea6036a60c50c" and tt["n_images"] == n and tt["source_hash"] == original_hash(Path(__file__).parent / "dg37_detector.py"), "the results belong to another plan, data package or code"
ng = dt.threshold(x, nd); assert ng == tt["threshold"], "the recomputed threshold does not match"
_, group = np.unique(nd.cluster_name.values, return_inverse=True); h1 = dt.half(nd.cluster_name.values)[x.a.values] == 1; L = dt.pair_kind(x, nd); part = lambda m, k: [round(100 * float(m[k].mean()), 2) if k.any() else None, int(k.sum())]
output = {"note": "By the plan of stage E. Gain: Macro-F1 points, [estimate, lower, upper limit of the 95% interval]. Rates: [percent, number of pairs].", "threshold": ng, "n_pairs": len(x), "dropped_out_of_time": tt["dropped_out_of_time"], "candidates": json.loads((E_ / "candidates.json").read_text(encoding="utf-8"))}

# ---------- 1. How often is the detector right: computed on HALF 1 only, which was not used to set the threshold ----------
true = np.where(x.b.values < n, x.b.values, x.a.values); name = nd.file.str.split("/").str[-1]; orig_ = name.str.startswith("Screen Shot").values; edges = np.where(orig_[x.a.values], true, x.a.values); variant = name.str.extract(r"^((?:rotated_by_\d+|translation|vertical_flip|saltandpepper))")[0].fillna("").values[edges]; dataset_make = make.set_index("pos")
for level in ("score", "score_strict"):
    ok = dt.is_same_image(x, ng[level]); start = L["self_made"] & h1; bt = dataset_make.dataset.reindex(x.b.values).values; uv = dataset_make.candidates_having_orig.reindex(x.b.values).fillna(0).values == 1
    output["detector|" + level] = {"caught_dataset_A": {k or "?": part(ok, L["dataset_A_same_image"] & h1 & (variant == k)) for k in sorted(set(variant[L["dataset_A_same_image"]]))}, "caught_dataset_A_rotation_and_shift": part(ok, L["dataset_A_same_image"] & h1 & np.isin(variant, [f"rotated_by_{g}" for g in (15, 30, 45, 60, 75)] + ["translation"])),
        "caught_self_made": {b: {"compare_only": part(ok, start & (bt == b)), "whole_pipeline": part(ok & uv, start & (bt == b))} for b in "BC"}, "confused_other_produce": part(ok, L["other_kind"] & h1), "confused_distant": part(ok, L["distant"] & h1), "close_shots_counted_as_same_image": part(ok, L["close_hour"])}

# ---------- 2. Links by hash: how many are confirmed ----------
nh, lo = nd.label.values, nd.category.values; dev = x.b.values < n; a_, b_ = x.a.values, np.minimum(x.b.values, n - 1); digest = ((x.having.values & 4) > 0) & dev; ok = dt.is_same_image(x, ng["score"]); cl, cn = lo[a_] == lo[b_], nh[a_] == nh[b_]
output["hash_link_confirmed"] = {"all_items": part(ok, digest), "same_kind_same_label": part(ok, digest & cl & cn), "same_kind_other_label": part(ok, digest & cl & ~cn), "other_produce": part(ok, digest & ~cl)}


def draw(tables, seed_id=pt.SEED_ID + 9):
    """tables[name][pair] = (positions, predictions (n, 5), weights). Resamples the old clusters and the split pairs, as for the main number. Every split pair multiplies the matrix once for all tables, so it is fast."""
    name_, code = np.unique(nd.cluster.values, return_inverse=True); C = len(name_); rng = np.random.default_rng(seed_id); NAME = list(tables); M, S = [], np.zeros((len(NAME), REP + 1, len(pair), 5), np.float32)
    for k in pair:
        u = np.unique(np.concatenate([code[tables[t][k][0]] for t in NAME])); cell = np.zeros((len(u), len(NAME), 30), np.float32)
        for i, t in enumerate(NAME):
            pos, full_, w = tables[t][k]; np.add.at(cell[:, i], np.searchsorted(u, code[pos]), pt.count_table(y[pos], full_, np.asarray(w, float)).reshape(len(pos), -1))
        M.append((u, cell.reshape(len(u), -1)))
    for a in range(0, REP + 1, 500):
        m = min(500, REP + 1 - a); W = np.bincount((rng.integers(0, C, (m, C)) + np.arange(m)[:, None] * C).ravel(), minlength=m * C).reshape(m, C).astype(np.float32)
        if a == 0:
            W[0] = 1
        for c_, (u, cell) in enumerate(M):
            S[:, a:a + m, c_] = pt.f1((W[:, u] @ cell).reshape(m, len(NAME), 5, 6)).transpose(1, 0, 2)
    return {t: pt.pooled_pairs(S[i]) for i, t in enumerate(NAME)}


short = lambda v: {"AVG4": pt.brief(v[:, :4].mean(1)), **{c: pt.brief(v[:, i]) for i, c in enumerate(C5)}}; full = lambda b, k, pos: np.stack([P["abc", k, b, c][joined[pos]] for c in C5], 1)

# ---------- 3. How much is left in the clean training set, and the gain on the checked images ----------
tables = {}; num = {}
for level in ("score", "score_strict"):
    ok = dt.is_same_image(x, ng[level]) & dev; adj = defaultdict(set)
    for u, v in zip(group[a_[ok]], group[b_[ok]]):
        if u != v:
            adj[u].add(v); adj[v].add(u)
    tally = defaultdict(list)
    for k in pair:
        g = q[q.pair == k]; pos, w, rel = g.pos.values, g.weights.values, (g.level != "without").values; gn = (g.level == "near_duplicate").values; T = {b: set(group[Z[f"abc__{k:02d}__{b}"]]) for b in ("leaky", "clean")}; having = {b: np.array([u in T[b] or not adj[u].isdisjoint(T[b]) for u in group[pos]]) for b in T}; m = dt.mirrored(nd, Z, k); cm = {b: np.array([u in T[b] or not adj[u].isdisjoint(T[b]) for u in group[m]]) for b in T}
        two = T["leaky"] | T["clean"]
        for t, v in (("related_confirmed_in_leaky_train", having["leaky"][rel]), ("only_confirmed_near_duplicate_in_leaky_train", having["leaky"][gn]), ("related_missed_in_clean_train", having["clean"][rel]), ("control_in_leaky_train", having["leaky"][~rel]), ("control_in_clean_train", having["clean"][~rel])):
            tally[t].append(v)
        tally["random_test_with_related"].append(np.array([u in two or not adj[u].isdisjoint(two) for u in group[Z[f"test__{k:02d}"].astype(int)]]))
        keep = {"all_items": np.ones(len(pos), bool), "none_missed": ~having["clean"] & (rel | ~having["leaky"]), "checked": np.where(rel, having["leaky"] & ~having["clean"], ~having["leaky"] & ~having["clean"])}
        for t, s in keep.items():
            for b in ("leaky", "clean"):
                e = full(b, k, pos); tables.setdefault(f"{level}|{t}|common|{b}", {})[k] = (pos, e, w * s); tables.setdefault(f"{level}|{t}|related|{b}", {})[k] = (pos, e, (rel & s) * 1.0); tables.setdefault(f"{level}|{t}|control|{b}", {})[k] = (pos, e, (~rel & s) * 1.0)
        s = cm["clean"] & ~cm["leaky"]
        for b in ("leaky", "clean"):
            tables.setdefault(f"{level}|opposite|{b}", {})[k] = (m, full(b, k, m), s * 1.0)
        tally["usable_opposite_images"].append(s)
    num[level] = {t: [round(100 * float(np.concatenate(v).mean()), 2), int(sum(map(len, v)))] for t, v in tally.items()}; output["ratio|" + level] = num[level]
    parent = np.arange(group.max() + 1)

    def orig(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]; u = parent[u]
        return u
    for u, v in zip(group[a_[ok & cl]], group[b_[ok & cl]]):                 # new clusters: file names + confirmed pairs, joined only within the same kind of produce
        parent[orig(u)] = orig(v)
    cm_ = np.array([orig(u) for u in group]); t_ = pd.DataFrame({"c": cm_, "nh": nh}); g = t_.groupby("c"); output["new_clusters|" + level] = {"n_clusters": int(g.ngroups), "largest": int(g.size().max()), "two_label_clusters": int((g.nh.nunique() > 1).sum()), "images_in_two_label_clusters": int(g.size()[g.nh.nunique() > 1].sum())}
G = draw(tables)
for level in ("score", "score_strict"):
    output["gain|" + level] = {t: {a: short(G[f"{level}|{t}|{a}|leaky"] - G[f"{level}|{t}|{a}|clean"]) for a in ("common", "related", "control")} for t in ("all_items", "none_missed", "checked")}; output["gain|" + level]["opposite_checked"] = short(G[f"{level}|opposite|clean"] - G[f"{level}|opposite|leaky"])
orig_ = output["gain|score"]["all_items"]["common"]["AVG4"][0]; assert abs(orig_ - .6375) < 1e-3, orig_                      # without any filter this must give exactly the main number of the paper

# ---------- 4. Comparison with the 300 pairs viewed by eye ----------
k_ = pd.read_csv(O / "1_data" / "pair_review_key.csv", dtype=str, keep_default_na=False); pos = pd.Series(np.arange(n), index=nd.sha256); a, b = pos[k_.sha256_a].values, pos[k_.sha256_b].values; s = pd.Series(dt.is_same_image(x, ng["score"]), index=pd.MultiIndex.from_arrays([x.a, x.b])); k_["machine"] = s.reindex(pd.MultiIndex.from_arrays([np.minimum(a, b), np.maximum(a, b)])).values
output["three_hundred_pairs"] = {g: [int((v.machine == True).sum()), int(v.machine.notna().sum())] for g, v in k_.groupby(k_.group + "|" + k_.level)}

# ---------- 5. Conclusion by the locked table ----------
md = output["detector|score"]; bat = min(v["whole_pipeline"][0] for v in md["caught_self_made"].values()); missed = output["ratio|score"]["related_missed_in_clean_train"][0]
output["conclusion"] = {"detector_good_enough": bool(md["caught_dataset_A_rotation_and_shift"][0] >= 90 and bat >= 80), "caught_whole_pipeline_lowest": bat, "train_clean": "almost clean according to the detector" if missed <= 5 else "part is left" if missed <= 20 else "much is left"}
(E_ / "results_stage_E.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(output, ensure_ascii=False, indent=0))
