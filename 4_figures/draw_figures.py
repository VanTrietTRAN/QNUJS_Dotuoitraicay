# Draws the four charts of the README from the stored results. No photographs are used.
# Usage: python -B 4_figures/draw_figures.py
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent; R = OUT.parent / "3_results"; CM = 1 / 2.54; GREEN, CAM, LEVEL, EXTRA, GRID = "#257easy0", "#f47230", "#191919", "#666666", "#e4e4e4"
read = lambda p: json.loads((R / p).read_text(encoding="utf-8")); C, G, H, POS, K1, G12, N17 = (read(p) for p in ("stage_cd/results_stage_cd.json", "stage_G/results_stage_G.json", "stage_H/results_stage_H.json", "stage_V/results_stage_V.json", "notebook_4/results_stage1.json", "numbers_further_checks_v12.json", "numbers_further_checks_v17.json"))
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7.5, "text.color": LEVEL, "axes.edgecolor": "#999999", "axes.linewidth": .6, "xtick.color": LEVEL, "ytick.color": LEVEL, "savefig.dpi": 220})


def short(a, axes_="x"):
    a.grid(axis=axes_, color=GRID, lw=.6); a.set_axisbelow(True); a.tick_params(length=0, pad=3); [a.spines[s].set_visible(False) for s in ("top", "right", "left")]


# ---- 1: overlap
f, a = plt.subplots(figsize=(15 * CM, 6.4 * CM), gridspec_kw={"left": .07, "right": .99, "top": .86, "bottom": .1}); B = G12["a_table_2"]; LO = [("by_file_name", "File name", "#0d3f78"), ("hash_clusters", "Name or hashes", "#257easy0"), ("name_or_detector_0.80", "Name or second detector", "#7db4f0"), ("name_or_SSCD_0.75_in_scored_pairs", "Name or SSCD", "#f47230")]
for i, k in enumerate(("A", "B", "C", "ABC")):
    for j, (t, n, m) in enumerate(LO):
        v = B[k]["drop_byte_identical"][t]; x = i + (j - 1.5) * .2; a.bar(x, v, .18, color=m, label=n if i == 0 else None); a.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=6.5)
a.set_xticks(range(4), ["Dataset A", "Dataset B", "Dataset C", "All three"]); a.set_ylim(0, 110); a.set_ylabel("Test images with a relative (%)"); short(a, "y"); f.legend(loc="upper center", ncol=4, frameon=False, fontsize=7, handlelength=1); f.savefig(OUT / "overlap.png", facecolor="white"); plt.close(f)
# ---- 2: design
f, a = plt.subplots(figsize=(14 * CM, 5.2 * CM)); a.set_xlim(0, 140); a.set_ylim(2, 54); a.axis("off"); f.subplots_adjust(0, 0, 1, 1)


def union(x, y, w, h, bold, ordinary, border="#8c8c8c", background="white"):
    n = ordinary.count("\n") + 1; a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", ec=border, fc=background, lw=.9)); a.text(x + w / 2, y + h / 2 + 1.45 * n, bold, ha="center", va="center", fontweight="bold", fontsize=7.5); a.text(x + w / 2, y + h / 2 - 1.8, ordinary, ha="center", va="center", fontsize=6.8, linespacing=1.25)


union(1, 19, 37, 18, "Test clusters with relatives", "paired by size, divided at\nrandom into halves T and X"); union(48, 32, 38, 19, "Training set 1", "keeps the relatives of T,\nleaves out the relatives of X", GREEN, "#eaf3fd"); union(48, 5, 38, 19, "Training set 2", "keeps the relatives of X,\nleaves out the relatives of T", CAM, "#fef0ea"); a.text(67, 28, "same number of images and of clusters", ha="center", va="center", fontsize=6.6, color=EXTRA)
union(98, 14, 41, 28, "Each image is scored twice", "with: T by model 1, X by model 2\nwithout: T by model 2, X by model 1\ngain = with − without"); [a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=EXTRA, lw=.9, mutation_scale=7, shrinkA=0, shrinkB=0)) for p, q in (((38, 30), (47.4, 41.5)), ((38, 26), (47.4, 14.5)), ((86, 41.5), (97.4, 31)), ((86, 14.5), (97.4, 25)))]; f.savefig(OUT / "design.png", facecolor="white"); plt.close(f)
# ---- 3: gains
c_ = lambda k: (C["gain"]["main"][k]["gap"], C["gain"]["main"][k]["by_pair"]); h_ = lambda b: (H[f"H1_dataset_{b}"]["DELTA_macro_f1"]["AVG2"]["est"], H[f"H1_dataset_{b}"]["DELTA_macro_f1"]["AVG2"]["each_rep"]); t4 = K1["abc"]["group"]["common"]["AVG4"]
D = [("Hash experiment, 2 classes, mean of four", (t4["gap"], t4["by_pair"])), ("ResNet18, 2 classes, old recipe", c_("r18_2_plain")), ("ResNet18, 2 classes, new recipe", c_("r18_2_aug")), ("ResNet18, 24 classes", c_("r18_24_aug")), ("ConvNeXt-Tiny, 24 classes", c_("cnx_24_aug")), ("MobileNetV2, 24 classes", (G["b_mobilenetv2"]["gain"]["gap"], G["b_mobilenetv2"]["gain"]["by_pair"])), ("ResNet18, 24 classes, 45 epochs", (H["H2"]["best"]["gain"]["gap"], H["H2"]["best"]["gain"]["by_pair"])), ("DeiT-S/16, 24 classes, five splits", (POS["DeiT-S/16"]["gain"]["gap"], POS["DeiT-S/16"]["gain"]["by_pair"])), ("Folders of dataset A, 6 classes", h_("A")), ("Folders of dataset B, 14 classes", h_("B"))]
f, a = plt.subplots(figsize=(14 * CM, 7.2 * CM), gridspec_kw={"left": .36, "right": .985, "top": .93, "bottom": .14}); Y = [-(i + .55 * (i > 0) + .55 * (i > 7)) for i in range(10)]
for i, ((t, (v, aug)), y) in enumerate(zip(D, Y)):
    m = CAM if i == 0 else GREEN; a.plot(v[1:], [y + .1] * 2, color=m, lw=2.4, solid_capstyle="butt", zorder=2); a.scatter([v[0]], [y + .1], s=30, color=m, zorder=3, ec="white", lw=.8); a.scatter(aug, [y - .24] * len(aug), marker="|", s=20, color=EXTRA, lw=.7, zorder=2); a.annotate(f"{v[0]:.2f}", (max(v[2], max(aug)), y), (5, 0), textcoords="offset points", va="center", fontsize=7)
a.set_yticks(Y, [t for t, _ in D]); a.set_ylim(Y[-1] - .6, .6); a.set_xlim(0, 7.4); a.axvline(0, color=LEVEL, lw=.8); a.set_xlabel("Gain in Macro-F1 from relatives in training (percentage points)"); short(a); [a.axhline(y, color=GRID, lw=.8) for y in ((Y[0] + Y[1]) / 2, (Y[7] + Y[8]) / 2)]
f.legend([Line2D([], [], color=EXTRA, marker="cell", lw=2.2, ms=4.5), Line2D([], [], color=EXTRA, marker="|", ls="", ms=5, mew=.7)], ["Mean and 95% interval", "Single split or division"], loc="upper center", bbox_to_anchor=(.67, 1.01), ncol=2, frameon=False, fontsize=7); f.savefig(OUT / "gains.png", facecolor="white"); plt.close(f)
# ---- 4: deletion against gain, in accuracy, from the same pairs of models
X = N17["delete_paired"]; D = [(t, X[m]["accuracy"]["gain"]["est"], X[m]["accuracy"]["drop"]["est"]) for t, m in (("ResNet18", "r18"), ("ConvNeXt-Tiny", "cnx"), ("MobileNetV2", "mbv2"), ("DeiT-S/16, five splits", "vit"))] + [("Two networks", N17["dataset_B"]["gain"], N17["dataset_B"]["drop"]), ("Reference model", [N17["skin_lesion_study"]["gain"]], [N17["skin_lesion_study"]["drop"]])]; Y = [0, -1, -2, -3, -4.8, -6.6]
f, a = plt.subplots(figsize=(15 * CM, 8 * CM), gridspec_kw={"left": .2, "right": .97, "top": .92, "bottom": .13})
for (t, g, x), y in zip(D, Y):
    for v, dy, m, n in ((x, .18, CAM, "Drop after deleting test images (no retraining)"), (g, -.18, GREEN, "Gain from relatives (retraining)")):
        a.plot(v[1:] or v, [y + dy] * len(v[1:] or v), color=m, lw=2.6, solid_capstyle="butt"); a.scatter([v[0]], [y + dy], s=30, color=m, ec="white", lw=.8, zorder=3, label=n if y == 0 else None); a.annotate(f"{v[0]:.{2 if len(v) > 1 else 1}f}".replace("-", "−"), (max(v), y + dy), (6, 0), textcoords="offset points", va="center", fontsize=7)
for y, t in ((.66, "Random splits, all related images deleted"), (-4.14, "Supplied folders of dataset B, identical files deleted"), (-5.94, "Skin lesions, computed from published numbers (doi:10.3390/app162311866)")):
    a.text(.15, y, t, fontsize=7, va="center", style="italic", color=EXTRA)
[a.axhline(y, color=GRID, lw=.8) for y in (-3.65, -5.45)]; a.set_yticks(Y, [t for t, _, _ in D]); a.set_ylim(-7.1, .95); a.set_xlim(-.5, 13); a.axvline(0, color=LEVEL, lw=.8); a.set_xlabel("Accuracy (percentage points)"); short(a); f.legend(loc="upper center", ncol=2, frameon=False, fontsize=7); f.savefig(OUT / "deletion.png", facecolor="white"); print("4 charts written")
