# DG37 - examines two reviews of draft v7 (26 Dec 2026). EXPLORATORY, written after the results were known. Does not use the analysis functions of the project; scores are computed with sklearn.
# (a) recomputes the main numbers of the three experiments and of the case study from the RAW PREDICTIONS; (b) reweights the related images to compare experiment 1 with 3; (c) has the loss settled; (d) do the detector links join images with different labels or kinds of produce; (e) related images by file name in experiment 3
# Run: PYTHONPATH=. python -B further_checks_v7.py   (under one minute)  ->  3_results/numbers_further_checks_v7.json
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8"); R = Path(__file__).resolve().parents[2] / "3_results"; output = {"note": "exploratory, written after the results were known"}
nd = pd.read_csv(R / "notebook_3/images.csv", dtype=str); rotten = (nd.label == "Rotten").astype(int).values; ch = pd.read_csv(R / "notebook_3/scored.csv"); assert (nd.sha256.values[ch.pos.values] == ch.sha256.values).all()
F = lambda y, p, w=None: 100 * f1_score(y, p, labels=[0, 1], average="macro", sample_weight=w)
C5 = ("DINOv2__frozen", "DINOv2__finetune", "ResNet18__frozen", "ResNet18__finetune", "ResNet18__full_network"); P1 = {(k, b, c): (np.load(R / f"notebook_4/abc__{k:02d}__{b}__{c}/predictions.npy") > .5).astype(int) for k in range(10) for b in ("leaky", "clean") for c in C5}


def exp1(c, ti=None):
    """Leaky score, clean score, gain. ti: desired weight of the related images in the total weight (None = as planned)."""
    r = []
    for k in range(10):
        g = ch[(ch.group == "abc") & (ch.pair == k)]; w = g.weights.values.copy(); rel = (g.level != "without").values
        if ti:
            w[rel] *= ti / (1 - ti) * w[~rel].sum() / w[rel].sum()
        r.append([F(rotten[g.pos], P1[k, b, c][g.pos], w) for b in ("leaky", "clean")])
    r = np.array(r).mean(0); return [round(float(x), 4) for x in (*r, r[0] - r[1])]


g = ch[ch.group == "abc"]; ti1 = float(np.mean([v.weights[v.level != "without"].sum() / v.weights.sum() for _, v in g.groupby("pair")])); output["share_related_exp1_%"] = round(100 * ti1, 1); output["exp1"] = {c: exp1(c) for c in C5}; output["exp1"]["AVG4"] = round(float(np.mean([output["exp1"][c][2] for c in C5[:4]])), 4)
# experiment 2: combines the predictions of the ten parts
q = ch[ch.group == "A"]; output["exp2"] = {}
for c in ("DINOv2__frozen", "ResNet18__finetune", "ResNet18__full_network"):
    s = [F(rotten[q.pos], np.concatenate([(np.load(R / f"notebook_4/A__{k:02d}__{b}__{c}/predictions.npy") > .5).astype(int)[v.pos] for k, v in q.groupby("pair")])) if (q.pair.values == np.sort(q.pair.values)).all() else None for b in ("copies", "other_shot", "distant")]; output["exp2"][c] = [round(x, 4) for x in s] + [round(s[0] - s[1], 4), round(s[1] - s[2], 4)]
output["exp2"]["AVG3"] = [round(float(np.mean([v[i] for v in list(output["exp2"].values())])), 4) for i in (3, 4)]
# experiment 3
Z = np.load(R.parent / "1_data/stage_cd/split_cd.npz"); cc = pd.read_csv(R.parent / "1_data/stage_cd/scored_cd.csv"); import dg37_stage_cd as cd; n24 = cd.class_label(nd, 24); CH = ("r18_2_plain", "r18_2_aug", "r18_24_aug", "cnx_24_aug"); T = {}
for k in range(10):
    v = cc[cc.pair == k]; j = np.searchsorted(Z[f"{k:02d}__test"], v.pos.values)
    for c in CH:
        a, b = (np.load(R / f"stage_cd/pair{k:02d}__{c}__train{i}/predictions.npz")["predicted"].astype(int)[j] for i in (1, 2)); x = (v.level == "X").values; T[k, c] = (np.where(x, b, a), np.where(x, a, b), a, b)
cls = sorted(set.intersection(*[set(n24[v.pos]) for _, v in cc.groupby("pair")]))


def exp3(c, ti=None, name=False):
    r, err, tt = [], np.zeros(3), []
    for k in range(10):
        v = cc[cc.pair == k]; y = (n24 if "24" in c else rotten)[v.pos]; w = v.weights.values.copy(); rel = (v.level != "without").values; dc = ~rel; rel = rel & ((v.same_name.values == 1) | (not name)); having, lacking, a, b = T[k, c]
        if ti:
            w[rel] *= ti / (1 - ti) * dc.sum() / w[rel].sum()
        yy = np.r_[y[rel], y[dc], y[dc]]; ww = np.r_[w[rel], np.full(2 * dc.sum(), .5)]; l = cls if "24" in c else [0, 1]; r.append([100 * f1_score(yy, np.r_[p[rel], a[dc], b[dc]], labels=l, average="macro", sample_weight=ww, zero_division=0) for p in (having, lacking)]); err += [(having[rel] != y[rel]).sum(), (lacking[rel] != y[rel]).sum(), rel.sum()]; tt.append(w[rel].sum() / (w[rel].sum() + dc.sum()))
    r = np.array(r).mean(0); return {"score": [round(float(x), 4) for x in (*r, r[0] - r[1])], "errors_removed_%": round(100 * (1 - err[0] / err[1]), 1), "err": err.astype(int).tolist(), "share_related_%": round(100 * float(np.mean(tt)), 1)}


output["exp3"] = {c: exp3(c) for c in CH}; output["exp3_only_same_name"] = {c: exp3(c, name=True) for c in CH}; ti3 = output["exp3"]["r18_2_plain"]["share_related_%"] / 100
output["share_balanced_resnet18_full_network"] = {"exp1 as planned": output["exp1"][C5[4]][2], "exp1 at the weight of exp3": exp1(C5[4], ti3)[2], "exp3 as planned": output["exp3"]["r18_2_plain"]["score"][2], "exp3 at the weight of exp1": exp3("r18_2_plain", ti1)["score"][2]}
# case study: raw predictions of notebook 2, one image per cluster, mean of three seeds
cs = {}
for f in sorted((R / "notebook_2").glob("*/predictions_test.csv")):
    cs[f.parent.name] = pd.read_csv(f)
output["case_study_n_runs"] = len(cs)
# loss
L = defaultdict(list)
for f in [*R.glob("notebook_4/abc*/metrics.json"), *R.glob("stage_cd/pair*/metrics.json")]:
    m = json.loads(f.read_text(encoding="utf-8")); h = m["config"]; L[("exp3 " + h["config"]) if "config" in h else f"exp1 {h['net']} {h['variant']}", str(h.get("train", h.get("side")))].append([e["train_loss"] for e in m["history"]])
output["loss"] = {f"{a}|{b}": {"epoch_1": round(float(np.mean(v, 0)[0]), 4), "epoch_12": round(float(np.mean(v, 0)[11]), 4), "epoch_15": round(float(np.mean(v, 0)[14]), 4), "drop_after_epoch_12_%_total": round(float(100 * (np.mean(v, 0)[11] - np.mean(v, 0)[14]) / (np.mean(v, 0)[0] - np.mean(v, 0)[14])), 2)} for (a, b), v in sorted(L.items())}
# purity of the links: the detector does not know the labels
x = pd.read_csv(R / "stage_E/compared_pairs.csv.gz", usecols=["a", "b", "score", "common_part"]); x = x[(x.b < len(nd)) & (x.common_part >= .35)]; name, L_, H_ = nd.cluster_name.values, nd.category.values, nd.label.values; a, b = x.a.values, x.b.values; x = x.assign(cl=L_[a] == L_[b], cn=H_[a] == H_[b])[name[a] != name[b]]; output["link_purity"] = {}
for t, lo, hi in (("below 0.3", -9, .3), ("0.5 upto 0.8", .5, .8), ("start 0.8", .8, 9), ("start 0.92", .92, 9)):
    v = x[(x.score >= lo) & (x.score < hi)]; s = v[v.cl]; output["link_purity"][t] = {"pair": len(v), "other_produce": int((~v.cl).sum()), "other_produce_%": round(100 * float((~v.cl).mean()), 2), "same_kind_opposite_label": int((~s.cn).sum()), "same_kind_opposite_label_%": round(100 * float((~s.cn).mean()), 2)}
# links by hash only: share confirmed by the detector at threshold 0.8 (computed as in analysis_stage_E.py; three thresholds are available for comparison)
x = pd.read_csv(R / "stage_E/compared_pairs.csv.gz", usecols=["a", "b", "having", "score", "common_part"]); m = (x.having & 4) > 0; x = x[m & (x.b < len(nd))]; cl = L_[x.a.values] == L_[x.b.values]; cn = H_[x.a.values] == H_[x.b.values]
def confirmed(t):
    ok = ((x.score >= t) & (x.common_part >= .35)).values; f = lambda k: [round(100 * float(ok[k].mean()), 2), int(k.sum())]; return {"all_items": f(np.ones(len(x), bool)), "same_kind_same_label": f(cl & cn), "same_kind_other_label": f(cl & ~cn), "other_produce": f(~cl)}
_a = json.loads((R / "stage_E/results_stage_E.json").read_text(encoding="utf-8")); _b = json.loads((R / "stage_E/exploratory_threshold.json").read_text(encoding="utf-8"))["by_threshold"]
assert confirmed(.92) == _a["hash_link_confirmed"] and all(confirmed(float(t)) == _b[t]["hash_link_confirmed"] for t in ("0.7", "0.5")), (confirmed(.92), _a["hash_link_confirmed"])
output["hash_link_confirmed_0.8"] = confirmed(.8)
(R / "numbers_further_checks_v7.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps({k: v for k, v in output.items() if k != "loss"}, ensure_ascii=False, indent=1)); print(max(v["drop_after_epoch_12_%_total"] for v in output["loss"].values()))
