# DG37 - reads the answers of the label viewers by 1_data/PLAN_LABEL_CHECK.md. Run: python -B analysis_label_check.py [folder]  ->  <folder>/results_label_check.json
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from choose_label_check import L, R, load
from original_hash import original_hash
sys.stdout.reconfigure(encoding="utf-8"); V = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "label_check"; OK, KC = 34, "Unsure"


def f1(y, p, w, cls):
    e = y == p; tp, n = np.bincount(y[e], w[e], 24), np.bincount(y, w, 24) + np.bincount(p, w, 24); return (200 * np.divide(tp, n, out=np.zeros(24), where=n > 0))[cls].mean()


def rise(D, cls):
    """Mean gain of the two 24-class networks over the ten split pairs; control images take the mean of the two models."""
    output = []
    for m in ("r18", "cnx"):
        for _, d in D.groupby("pair"):
            r = (d.level != "without").to_numpy(); y, w = d.y.to_numpy(), d.w.to_numpy(); g = lambda z: f1(np.r_[y[r], y[~r], y[~r]], np.r_[d[f"{m}_{z}"].to_numpy()[r], d[m + "_1"].to_numpy()[~r], d[m + "_2"].to_numpy()[~r]], np.r_[w[r], .5 * w[~r], .5 * w[~r]], cls); output.append(g("having") - g("wo"))
    return round(float(np.mean(output)), 3)


def kappa(a, b):
    p = np.mean(a == b); e = sum(np.mean(a == c) * np.mean(b == c) for c in set(a) | set(b)); return round(float((p - e) / (1 - e)), 3) if e < 1 else 1.


K = pd.read_csv(L / "label_check_key.csv").set_index("code"); F = [f for f in sorted(glob.glob(str(V / "label_check_*.csv"))) if "_unfinished" not in f]; assert F, f"no file label_check_<name>.csv in {V}"
import hashlib; MD, MK = (original_hash(L / t) for t in ("label_check_list.csv", "PLAN_LABEL_CHECK.md")); N, output = {}, {"person": {}}; dc = K.group == "control"
for f in F:
    t = pd.read_csv(f).set_index("code"); assert (t.list_hash == MD).all() and (t.plan_hash == MK).all() and set(t.index) == set(K.index), f"{f}: wrong list, wrong plan or images missing"; t = t.loc[K.index]; name = t.person.iloc[0]; right = int((t.state == K.label)[dc].sum()); N[name] = t
    output["person"][name] = {"right_freshness_out_of_40_controls": right, "right_produce_out_of_40_controls": int((t.category == K.category)[dc].sum()), "passed": right >= OK, "label_seen": bool(t.label_seen.iloc[0]), "median_seconds": float(t.secs.median()), "unsure_freshness": int((t.state == KC).sum())}
passed = [n for n in N if output["person"][n]["passed"]]; output["n_viewers_ok"] = len(passed)
if len(N) >= 2:
    a, b = (N[n] for n in list(N)[:2]); output["agreement_freshness"] = {"ratio_%": round(100 * float((a.state == b.state).mean()), 1), "kappa": kappa(a.state.to_numpy(), b.state.to_numpy())}
if passed:
    T = [N[n] for n in passed[:2]]; leaky = lambda c: np.all([t[c] == T[0][c] for t in T], 0) & (T[0][c] != KC).to_numpy(); s_tt, s_l = leaky("state") & (T[0].state != K.label).to_numpy(), leaky("category") & (T[0].category != K.category).to_numpy(); right = np.all([(t.state == K.label) & (t.category == K.category) for t in T], 0)
    output["label"] = {g: {"n_images": int(m.sum()), "wrong_freshness": int((s_tt & m).sum()), "wrong_produce_kind": int((s_l & m).sum()), "wrong_label": int(((s_tt | s_l) & m).sum()), "right_label": int((right & m).sum()), "unclear": int((~(s_tt | s_l) & ~right & m).sum())} for g, m in (("always_wrong", (~dc).to_numpy()), ("control", dc.to_numpy()))}
    output["the_image_wrong_label"] = [{"code": m, "group": K.group[m], "original_label": f"{K.category[m]}/{K.label[m]}", "viewer": f"{T[0].category[m]}/{T[0].state[m]}"} for m in K.index[s_tt | s_l]]
    _, _, category, _, D, _ = load(); cls = sorted(set.intersection(*[set(g.y) for _, g in D.groupby("pair")])); new = {}
    for i, m in enumerate(K.index):
        if s_tt[i] or s_l[i]: new[K.pos[m]] = 2 * category.index(T[0].category[m] if s_l[i] else K.category[m]) + int((T[0].state[m] if s_tt[i] else K.label[m]) == "Rotten")
    E = D.copy(); E["y"] = [new.get(v, y) for v, y in zip(D.pos, D.y)]; output["gain_24_classes"] = {"inside_paper": rise(D, cls), "drop_wrong_label_images": rise(D[~D.pos.isin(list(new))], cls), "correct_labels_then_rescore": rise(E, cls), "drop_every_run_of_83_images": rise(D[~D.pos.isin(K.pos[~dc])], cls)}
(V / "results_label_check.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(output, ensure_ascii=False, indent=1))
