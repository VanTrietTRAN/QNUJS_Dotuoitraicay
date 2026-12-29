# DG37, stage E - EXPLORATORY part, written AFTER the results of stage E were known. Reason: the locked threshold rule treats "distant" pairs (captured more than 10 minutes apart) as certainly different images,
# but the results show that some of these pairs are the same picture captured from the screen twice. This script runs analysis_stage_E.py UNCHANGED with other thresholds and does not edit that file.
# Main exploratory threshold: only the first half of the old rule (at most 0.1% of the other-kind pairs pass, computed on half 0). The other thresholds show whether the results depend on the threshold.
# Run: python -B exploratory_stage_E.py      (about one minute). Writes 3_results/stage_E/exploratory_thresholds.json
import contextlib, io, json, math, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; CODE = Path(__file__).resolve().parent; sys.path.insert(0, str(CODE))
import dg37_detector as dt

O = CODE.parents[1]; E_ = O / "3_results" / "stage_E"; nd = pd.read_csv(O / "3_results" / "notebook_3" / "images.csv"); x = pd.read_csv(E_ / "compared_pairs.csv.gz"); L = dt.pair_kind(x, nd); h0 = dt.half(nd.cluster_name.values)[x.a.values] == 0
u = np.sort(np.where(x.common_part >= dt.EXTRA, x.score, 0)[L["other_kind"] & h0])[::-1]; T1 = round(max(.5, float(u[int(math.floor(.001 * len(u)))]) + 1e-4), 4)
code = (CODE / "analysis_stage_E.py").read_text(encoding="utf-8"); old = 'ng = dt.threshold(x, nd); assert ng == tt["threshold"], "the recomputed threshold does not match"'; write = '(E_ / "results_stage_E.json").write_text('
assert code.count(old) == 1 and code.count(write) == 1
output = {"note": "EXPLORATORY, written after the results were known. See the head of exploratory_stage_E.py.", "main_exploratory_threshold": T1, "by_threshold": {}}
for t1, t2 in ((T1, .8), (.7, .88)):
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "output.json"; s = code.replace(old, f"ng = {{'score': {t1}, 'score_strict': {t2}}}").replace(write, f"Path({str(f)!r}).write_text(")
        with contextlib.redirect_stdout(io.StringIO()) as cell:
            cell.reconfigure = lambda **k: None; exec(compile(s, "analysis_stage_E", "exec"), {"__name__": "__main__", "__file__": str(CODE / "analysis_stage_E.py")})
        r = json.loads(f.read_text(encoding="utf-8"))
    for t, m in ((t1, "score"), (t2, "score_strict")):
        output["by_threshold"][str(t)] = {k: r[f"{k}|{m}"] for k in ("detector", "ratio", "new_clusters", "gain")} | ({"hash_link_confirmed": r["hash_link_confirmed"], "three_hundred_pairs": r["three_hundred_pairs"], "conclusion": r["conclusion"]} if m == "score" else {})
(E_ / "exploratory_threshold.json").write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
for t, r in output["by_threshold"].items():
    md = r["detector"]; print("\n=====", t, "| rotated+shifted A", md["caught_dataset_A_rotation_and_shift"], "| distorted", md["caught_self_made"], "| other kind passed", md["confused_other_produce"], "| distant", md["confused_distant"], "| close in time", md["close_shots_counted_as_same_image"])
    print(r["ratio"]); print(r["new_clusters"]); print({a: {b: c["AVG4"] for b, c in v.items()} if a != "opposite_checked" else v["AVG4"] for a, v in r["gain"].items()}); print("full network checked", r["gain"]["checked"]["common"]["ResNet18 full_network"], r.get("hash_link_confirmed"), r.get("three_hundred_pairs"))
