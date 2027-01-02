# Checks the package: (1) every file against SHA256SUMS.txt before anything is run, (2) after the analysis scripts were run, whether the numbers are the same.
# Usage: python -B check_package.py before      python -B check_package.py after
import hashlib, json, sys
from pathlib import Path

G = Path(__file__).resolve().parent; save = dict(reversed(x.split("  ", 1)) for x in (G / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()); RESULTS_DIR = ("3_results/stage_cd/results_stage_cd.json", "3_results/stage_F/results_stage_F.json", "3_results/stage_G/results_stage_G.json", "3_results/stage_G/check_stage_G.json", "3_results/numbers_further_checks_v9.json", "3_results/stage_H/results_stage_H.json", "3_results/stage_H/check_stage_H.json", "3_results/stage_H/exploratory_stage_H.json", "3_results/numbers_further_checks_v12.json", "3_results/numbers_further_checks_v13.json", "3_results/numbers_further_checks_v14.json", "3_results/label_check/results_label_check.json", "3_results/numbers_further_checks_v15.json", "3_results/stage_V/results_stage_V.json", "3_results/numbers_further_checks_v16.json", "3_results/numbers_further_checks_v17.json", "3_results/numbers_further_checks_v18.json", "3_results/stage_W/results_stage_W.json", "3_results/stage_W/error_counts_stage_W.json")


def num(a, b, p=""):
    if isinstance(a, dict):
        return max([0.0, *(num(a[k], b[k], p + "/" + k) for k in a)]) if a.keys() == b.keys() else float("inf")
    if isinstance(a, list):
        return max([0.0, *(num(x, y, p) for x, y in zip(a, b))]) if len(a) == len(b) else float("inf")
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)):
        return 0.0 if a != a and b != b else abs(a - b)
    return 0.0 if a == b else float("inf")


if sys.argv[1:] == ["after"]:
    for t in RESULTS_DIR:
        print(t, "largest difference:", num(json.loads((G / (t + ".save")).read_text(encoding="utf-8")), json.loads((G / t).read_text(encoding="utf-8"))))
else:
    wrong = [t for t, h in save.items() if hashlib.sha256((G / t).read_bytes()).hexdigest() != h]; print(len(save), "files,", "all as listed" if not wrong else f"changed: {wrong}")
    if not wrong:
        [(G / (t + ".save")).write_bytes((G / t).read_bytes()) for t in RESULTS_DIR]
