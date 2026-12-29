# DG37, stage V - computes the results by 1_data/PLAN_STAGE_V.md. Written and tested BEFORE notebook 12 was run (tested with the old predictions of MobileNetV2 in place of DeiT-S/16).
# Reads 3_results/stage_V (unpacked dg37_stage_V.zip) and the old predictions of notebooks 7 and 9. No training, no images needed. Writes 3_results/stage_V/results_stage_V.json
# Run: python -B analysis_stage_V.py [folder with the stage V results]      (about one minute, two parts in parallel)
import hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True; CODE = Path(__file__).resolve().parent; sys.path.insert(0, str(CODE))
import analysis_stage_cd as pc, analysis_stage_G as pg
from dg37_stage1_analysis import t_corrected
from original_hash import original_hash

O = CODE.parents[1]; R = O / "3_results"; REP = int(os.environ.get("DG37_REP", 10000)); R18, CNX = "r18_24_aug", "cnx_24_aug"; NAME = {"vit": "DeiT-S/16", "r18": "ResNet18", "cnx": "ConvNeXt-Tiny", "mbv2": "MobileNetV2"}


def read(F_, trial=False):
    """V[pair, train] = predicted classes on the test part; keeps only splits with both runs."""
    V, H = {}, []
    if trial:                                                                 # trial: old MobileNetV2, only the first five splits
        G, _, _ = pg.read(R / "stage_G"); V = {(k, b): G["G3", k, "mbv2_24_aug", b]["predicted"] for k in range(5) for b in (1, 2)}
    else:
        import dg37_stage_cd as cd
        mk = original_hash(O / "1_data" / "PLAN_STAGE_V.md"); mv, mc = (original_hash(CODE / t) for t in ("dg37_stage_V.py", "dg37_stage_cd.py"))
        for f in sorted(Path(F_).glob("pair*/metrics.json")):
            m = json.loads(f.read_text(encoding="utf-8")); h = m["config"]; V[h["pair"], h["train"]] = np.load(f.parent / "predictions.npz")["predicted"].astype(int); H.append({**h, "minute": m["seconds_whole_run"] / 60, "loss": m["history"][-1]["train_loss"], "machine": m["device_name"]})
            assert (h["plan_hash"], h["package_hash"], h["split_hash"], h["source_hash"], h["source_hash_cd"], h["epochs"], h["batch"], h["seed"], h["mode"], h["weights"]) == (mk, "bd1ea6036a60c50c", "5758812ea28d52e7", mv, mc, 15, 32, 3000 + h["pair"], "complete", "deit_small_patch16_224-cd65a155"), f"{f.parent.name}: the results belong to another plan, split or code"
    pair = sorted({k for k, _ in V}); pair = [k for k in pair if (k, 1) in V and (k, 2) in V]; return V, pair, H


def jobs(v):
    """Runs pc.compute on exactly the finished splits. place: network put in the two places of the 24-class network."""
    F_, trial, place = v; V, pair, _ = read(F_, trial); nd, cluster, Z, scored, _ = pc.load(); P, full, _ = pc.read(R / "stage_cd"); assert set(pair) <= set(full); G, _, _ = pg.read(R / "stage_G"); X = {"vit": V, "mbv2": {(k, b): G["G3", k, "mbv2_24_aug", b]["predicted"] for k in pair for b in (1, 2)}, **{t: {(k, b): P[k, c, b] for k in pair for b in (1, 2)} for t, c in (("r18", R18), ("cnx", CNX))}}
    P = {**P, **{(k, cell, b): X[t][k, b] for t, cell in zip(place, (R18, CNX)) for k in pair for b in (1, 2)}}; r = pc.compute(nd, cluster, Z, scored[scored.pair.isin(pair)], P, pair, REP); ti = r["ratio_test_train"]
    score = {t: pg.score_by_pair({(k, b): X[t][k, b] for k in pair for b in (1, 2)}, scored[scored.pair.isin(pair)], nd, Z, pair).tolist() for t in place}; return {t: pg.shortened(r, cell) for t, cell in zip(place, (R18, CNX))}, ti, r["n_classes_in_f1"], score


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); trial = bool(os.environ.get("DG37_TRIAL")); F_ = str(Path(sys.argv[1]) if len(sys.argv) > 1 else R / "stage_V"); V, pair, H = read(F_, trial); print(f"{len(pair)} splits with both runs: {pair}"); assert len(pair) >= 2, "not enough for a confidence interval"
    with ProcessPoolExecutor(2) as ex:
        a, b = ex.map(jobs, [(F_, trial, c) for c in (("vit", "cnx"), ("r18", "mbv2"))])
    M, D, ti = {**a[0], **b[0]}, {k: np.array(v) for k, v in {**a[3], **b[3]}.items()}, a[1]; m = M["vit"]["gain"]; n = len(pair)
    kl = "preliminary, not for the abstract" if n < 5 else "no effect seen for the vision transformer" if m["gap"][1] <= 0 <= m["gap"][2] else "the score of the vision transformer is raised as well" + ("" if m["t_corrected"][1] > 0 else ", but the cautious interval still contains 0") if m["gap"][1] > 0 else "relatives lower the score of the vision transformer"
    output = {"note": "By the plan of stage V. Macro-F1 points, [estimate, lower, upper limit of the 95% interval]. All networks are computed on exactly these splits.", "split_way": pair, "n_classes_in_f1": a[2], "ratio_test_train": ti, "CONCLUSION": kl, **{NAME[t]: M[t] for t in NAME}, "diff_of_gains_[dev,t_below,t_above]": {}, "rank": {}, "run": [{x: h[x] for x in ("pair", "train", "minute", "loss", "machine")} for h in H]}
    for t in ("r18", "cnx", "mbv2"):
        d = (D["vit"][:, 0] - D["vit"][:, 1]) - (D[t][:, 0] - D[t][:, 1]); output["diff_of_gains_[dev,t_below,t_above]"][f"DeiT-S/16 minus {NAME[t]}"] = {"t": t_corrected(d, ti), "each_split": [round(float(x), 3) for x in d]}; e = D["vit"] - D[t]; output["rank"][f"DeiT-S/16 minus {NAME[t]}"] = {"with_relatives": [round(float(e[:, 0].mean()), 3), int((e[:, 0] > 0).sum())], "without_any": [round(float(e[:, 1].mean()), 3), int((e[:, 1] > 0).sum())]}
    for t in M:
        assert abs((D[t][:, 0] - D[t][:, 1]).mean() - M[t]["gain"]["gap"][0]) < .01          # the two separate calculations must agree
    output["mean_ResNet18_ConvNeXt_same_split"] = round(float(np.mean([M[t]["gain"]["gap"][0] for t in ("r18", "cnx")])), 3)
    if not trial:
        (Path(F_) / "results_stage_V.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=0))
