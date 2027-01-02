# Duplicate and near-duplicate images in fresh–rotten produce classification

Code, data lists, splits, predictions and results for the study

> **Duplicate and near-duplicate images in fresh–rotten produce classification: what they add to test scores and why deleting them does not show it**
> Tran Van Triet, Nguyen Ngoc Anh, Huynh Phuong Linh, Huynh Huu Hung\*
>
> \* Corresponding author

Public image collections of fresh and rotten fruit and vegetables reuse one another's images. Copies and altered versions of a test image therefore often end up in the training set, and the test score rises for the wrong reason. This repository holds everything needed to

1. find such *relatives* in three public Kaggle datasets,
2. measure how much they raise the test score, on fixed test images and with matched training sets,
3. check whether deleting the related images from the test set, a common shortcut, measures the same thing. It does not,
4. repeat steps 2 and 3 on two further datasets that share no image with the first three.

**There are no photographs in this repository.** Images are identified by their SHA-256 hash and by their path inside the Kaggle datasets.

## Contents

- [Main results](#main-results)
- [How the effect is measured](#how-the-effect-is-measured)
- [Folder guide](#folder-guide)
- [Data](#data)
- [Reproduce the numbers without a GPU](#reproduce-the-numbers-without-a-gpu)
- [Train again](#train-again)
- [Use the lists for your own work](#use-the-lists-for-your-own-work)
- [File formats and vocabulary](#file-formats-and-vocabulary)
- [Limits you should know](#limits-you-should-know)
- [Analysis plans](#analysis-plans)
- [Translation](#translation)
- [Licence and citation](#licence-and-citation)

## Main results

### 1. The datasets overlap, and random splits leak

Dataset B contains **all** 13,599 distinct images of dataset A. In the test folders supplied with A and B, **every** test image has a copy or another version in the training folder. A random 80:20 split does not help, even after identical files are removed:

![Share of test images with a relative in training](4_figures/overlap.png)

*Test images with a relative in training under random 80:20 splits, after removal of identical files, by the evidence used. File names give the most certain evidence. The other bars also include very similar shots.*

### 2. Relatives raise the score

![Gain from relatives in training](4_figures/gains.png)

| Setting | Gain in Macro-F1 (points) | 95% interval |
|---|---|---|
| Hash experiment, 2 classes, mean of four configurations (**the main result by our plans**) | 0.64 | 0.39 to 0.89 |
| Main experiment, 24 classes, mean of ResNet18 and ConvNeXt-Tiny (**main measurement of the paper**, chosen for its design after both results were known, against the plans) | 1.72 | 1.35 to 2.18 |
| ResNet18, 24 classes, 45 epochs with validation | 2.53 | 2.03 to 3.09 |
| Vision transformer (DeiT-S/16) trained in full, 24 classes, five of the ten splits | 1.51 | 1.07 to 2.02 |
| Supplied folders of dataset A (single split) | 1.19 | 0.75 to 1.70 |
| Supplied folders of dataset B (single split) | 5.63 | 4.81 to 6.55 |
| Independent dataset F (12 classes), mean of ResNet18 and ConvNeXt-Tiny | 0.13 | 0.03 to 0.27 |
| Independent dataset S (16 classes), mean of ResNet18 and ConvNeXt-Tiny | 0.53 | 0.27 to 0.87 |

With 24 classes, relatives removed 85% to 95% of the errors of four networks on the affected images. **Do not compare the rows directly.** They differ in classes, images and share of affected images.

The vision transformer was added last, when all other results were known, and does not enter the mean of 1.72. The computing time left allowed five splits; the runs stopped by the clock. On the same five splits ResNet18 gained 1.87, ConvNeXt-Tiny 1.20 and MobileNetV2 2.00 points, and the corrected intervals of all differences from DeiT-S/16 include zero.

**What the value for 24 classes depends on.** Each row changes one thing; all are exploratory:

| Mean of ResNet18 and ConvNeXt-Tiny, 24 classes | Gain (points) | 95% interval | Corrected *t* interval |
|---|---|---|---|
| As reported | 1.72 | 1.35 to 2.18 | 1.19 to 2.26 |
| Images with wrong labels left out | 1.57 | 1.22 to 1.98 | 1.06 to 2.08 |
| Wrong labels corrected for scoring, without retraining | 1.42 | 1.04 to 1.87 | 0.89 to 1.96 |
| All cases left out that every model misclassified | 1.20 | 0.95 to 1.48 | 0.95 to 1.44 |
| Images of okra left out | 1.15 | 0.88 to 1.45 | 0.86 to 1.43 |
| Links by name or a score of at least 0.92 only | 1.89 | 1.41 to 2.50 | 1.14 to 2.65 |

Two viewers looked at 123 images without seeing labels or predictions: the 83 images that all four models misclassified without relatives, and 40 control images. Of the 83, they judged 19 to be wrongly labelled and 46 to be labelled correctly; 18 remained unclear. Only images missed by every model were checked, so this is **not** the share of wrong labels in the datasets.

**Certainty of the relatives.** Accuracy (%) on related images by the evidence for a relative in training:

| Evidence | Images scored | Without relatives | With relatives | Gain (points) | Errors removed (%) |
|---|---|---|---|---|---|
| Main experiment: file name | 7,311 | 98.42 | 99.95 | 1.53 (1.05 to 2.09) | 97 (92 to 100) |
| Main experiment: no file name, but SSCD match | 4,884 | 96.49 | 99.70 | 3.21 (2.39 to 4.13) | 92 (85 to 96) |
| Main experiment: second detector only | 343 | 95.25 | 97.24 | 1.99 (−0.65 to 5.02) | 39 (−25 to 84) |
| Hash experiment: file name | 3,941 | 97.70 | 98.79 | 1.09 (0.70 to 1.55) | 48 (36 to 58) |
| Hash experiment: no file name, but SSCD match | 1,435 | 95.57 | 96.94 | 1.37 (0.51 to 2.25) | 31 (14 to 45) |
| Hash experiment: hashes only | 154 | 91.44 | 93.97 | 2.53 (0.19 to 5.70) | 28 (2 to 50) |

*Means over the two networks with 24 classes and over the four configurations of the hash experiment. Images are counted over the ten splits. 95% intervals in brackets. Exploratory.*

### 3. Deleting test images does not measure this

![Deletion compared with the true gain](4_figures/deletion.png)

For accuracy, the error of the shortcut can be written down. Let *w* be the weight of the deleted images, *d* and *r* the accuracy on the deleted and on the remaining images for a model without relatives in training, and Δᵣ what relatives still add on the remaining images. For the same pair of models,

> drop − gain = *w* (*d* − *r*) − Δᵣ

- **Random splits, all related images deleted:** the drop in accuracy is 2.3 to 2.9 times the gain, for all four networks and in every split, because the images that remain are harder. The factor is 2.9 to 3.8 on the six classes of dataset A with only relatives proven by file name counted as related, and 2.8 to 3.5 without the control images that have an SSCD match in training.
- **Supplied folders of B, only identical files deleted:** accuracy does not fall, although relatives raised it by 4.79 points. The images that remain still have other versions in training, and they are easier than the deleted ones.
- **A published study of skin lesions** ([doi:10.3390/app162311866](https://doi.org/10.3390/app162311866)): from its numbers we compute a drop of 2.6 points against a gain of 11.6.

The only reliable check is to train again without the relatives and to score the same test images.

### 4. The same on two independent datasets

The plan, the splits and the code were published in this repository (commit `86a2af9`, 1 January 2027, 20:19 UTC+7) before any network was trained on datasets F and S. All 80 runs were made. Accuracy in points, mean of ResNet18 and ConvNeXt-Tiny over ten splits, 95% intervals:

| Dataset | Deleted images | Drop after deletion | Gain by retraining | Drop − gain | Corrected *t* interval |
|---|---|---|---|---|---|
| F | all related images | 0.32 (0.18 to 0.48) | 0.10 (0.03 to 0.21) | **0.22** (0.04 to 0.41) | −0.01 to 0.45 |
| S | images with a hash match | 0.01 (0.00 to 0.03) | 0.51 (0.27 to 0.82) | **−0.50** (−0.81 to −0.26) | −0.88 to −0.12 |

Deletion misjudged the gain on both, in the direction that the plan expected: too large on F, almost nothing on S.

**How sure is this?** On S the result is clear. On F it is **not certain**: the corrected *t* interval includes zero, and so does the interval that resamples whole series of photographs instead of clusters (−0.02 to 0.56). Scores on both datasets are close to the ceiling (99.4% to 100%), and the gains rest on few images: without relatives, 29 of 17,526 predictions for related images were wrong on F (20 different images) and 115 of 21,110 on S (84 images); with relatives 2 and 6. Most images of F, control images included, have a photograph of the same class taken within ten seconds in training, so F shows the effect of near copies only.

## How the effect is measured

![Design of the main experiment](4_figures/design.png)

*Relatives* are images that are copies or versions of each other, or that are so similar that they may be. All images linked in this way form a *cluster*. Test clusters with relatives in training are paired by size and divided at random into two halves, T and X. Each training set keeps the relatives of one half only. Both sets have the same number of images and of clusters for every kind of produce and label. Every test image is then scored by a model that has seen its relatives and by one that has not.

| Experiment in the paper | Name in the files | Runs | What it does |
|---|---|---|---|
| Hash experiment (run first) | `abc` in `notebook_4`; "Experiment 1" | 100 | 2 classes, 10 random splits, DINOv2 and ResNet18, clusters from names and hashes |
| Capture-time experiment | `A` in `notebook_4`; "Experiment 2" | 90 | Dataset A: copies, neighbouring screenshots, distant screenshots |
| Main experiment | `stage_cd`; "Experiment 3" | 80 | 2 and 24 classes, 10 new splits, ResNet18 and ConvNeXt-Tiny, clusters from the second detector |
| Runs added later, first group | `stage_G` | 100 | Ordinary splits, MobileNetV2, second seed |
| Runs added later, last group | `stage_H` | 80 | Supplied folders of A and B; 45 epochs |
| Vision transformer | `stage_V` | 10 | DeiT-S/16 trained in full with 24 classes on the training sets of the main experiment, splits 0 to 4 |
| Independent datasets | `stage_W` | 80 | The main experiment repeated on F and S, two datasets that share no image with A, B and C. Plan, splits and code were published before the first run |

## Folder guide

```
├── README.md                    this guide
├── LICENSE, LICENSE-DATA.md     licences of the code and of the lists
├── CITATION.cff                 how to cite
├── requirements.txt             packages for the analysis (no GPU)
├── requirements-train.txt       packages for training
├── SHA256SUMS.txt, check_package.py  integrity check
├── 1_data/                      plans, splits, clusters, scored images
├── 2_kaggle/                    notebooks and source code
├── 3_results/                   hashes, predictions, results
├── 4_figures/                   charts of this README and the script that draws them
└── 5_addendum/                  wrong labels and the deletion check; Figures 3 and 4 of the paper
```

### `1_data/`: plans and splits

| Path | Content |
|---|---|
| `PLAN_STAGE_1.md` | Plan of the first and the capture-time experiments |
| `PLAN_STAGE_E.md` | Plan of the second detector |
| `PLAN_STAGE_CD.md` | Plan of the main experiment |
| `PLAN_STAGE_F.md` | Plan of the check with SSCD |
| `PLAN_STAGE_G.md`, `PLAN_STAGE_H.md` | Plans of the runs added later |
| `PLAN_STAGE_V.md` | Plan of the vision transformer runs. The original was published before any of their results were known |
| `PLAN_STAGE_W.md` | Plan for two independent datasets, F and S. Published before any network was trained on them |
| `PLAN_PAIR_REVIEW.md` | Plan of a review of image pairs by eye. The review failed its own test and is not used (see [Analysis plans](#analysis-plans)) |
| `PLAN_LABEL_CHECK.md` | Plan of the label check of 123 images, written after all training results were known |
| `label_check_list.csv`, `label_check_key.csv` | Label check: list of the images, and key with group and label |
| `original_hashes.json` | For every translated file whose hash was stored in the runs: hash of the translated and of the original file (see [Translation](#translation)) |
| `stage_cd/split_cd.npz` | Main experiment: cluster of every image (`cluster`), test part and both training sets of each split (`00__test`, `00__1`, `00__2`, …) |
| `stage_cd/scored_cd.csv` | Main experiment: scored images with group (`T`, `X`, `without`), weight and type of evidence |
| `stage_f/` | Pairs compared with SSCD |
| `stage_h/split_h.npz`, `scored_h.csv` | The same for the supplied folders, and the validation images of the 45-epoch runs |
| `stage_w/` | Datasets F and S: image list, compared pairs, hash matches, splits (`F__00__test`, `F__00__1`, `F__00__2`, …) and scored images |

### `2_kaggle/`: notebooks and code

| Notebook | What it does | Needs |
|---|---|---|
| `dg37-3-data-stage1.ipynb` | Hashes, name groups, clusters, splits | CPU |
| `dg37-4-training-stage1.ipynb` | First and capture-time experiments (190 runs) | GPU |
| `dg37-6-duplicate-detector.ipynb` | Second detector | GPU |
| `dg37-7-stage-cd.ipynb` | Main experiment (80 runs) | GPU |
| `dg37-8-check-sscd.ipynb` | Check with SSCD | GPU |
| `dg37-9-stage-g.ipynb` | Runs added later, first group (100 runs) | GPU |
| `dg37-10-stage-h.ipynb` | Runs added later, last group (80 runs) | GPU |
| `dg37-11-label-check.ipynb` | Builds the page for the label check. Keep its output private, because it contains photographs | CPU |
| `dg37-12-stage-v.ipynb` | Vision transformer (planned for up to 20 runs, 10 were made). Stops by the clock, not by the scores | GPU |

`2_kaggle/source_code/` holds the source:

| File | Purpose |
|---|---|
| `dg37_data.py`, `dg37_stage1_data.py` | Hashing, grouping by file name, clusters, splits |
| `dg37_training.py`, `dg37_stage1_training.py` | Training for the first and capture-time experiments |
| `dg37_detector.py` | The second detector: alignment over rotations, scales and shifts, and local correlation |
| `dg37_stage_cd_split.py`, `dg37_stage_cd.py` | Splits and training of the main experiment |
| `dg37_stage_F_data.py`, `dg37_stage_F.py` | Pair list and similarity with SSCD |
| `dg37_stage_G.py`, `dg37_stage_H_split.py`, `dg37_stage_H.py` | The runs added later |
| `dg37_stage_V.py`, `analysis_stage_V.py` | Vision transformer: training with the functions of the main experiment, and the planned analysis, written before the runs |
| `dg37_stage_W_data.py`, `dg37_stage_W_hash.py`, `dg37_stage_W_merge.py`, `dg37_stage_W_split.py` | Datasets F and S: detector, hash matches, joining of the sessions, splits |
| `dg37_stage_W.py`, `dg37_stage_W_run.py`, `analysis_stage_W.py`, `check_stage_W.py`, `count_errors_stage_W.py` | Datasets F and S: training, planned analysis (written before the runs), an independent check of it, and the number of misclassified images (exploratory) |
| `choose_label_check.py`, `label_check_page.html`, `analysis_label_check.py` | Label check: choice of the images, viewing page without photographs, planned analysis |
| `nb3.py` … `nb12.py` | Cells of the notebooks as plain Python |
| `dg37_stage1_analysis.py`, `analysis_stage_*.py` | Planned analyses, with bootstrap intervals |
| `check_stage_G.py`, `check_stage_H.py` | The same mean values, computed independently with scikit-learn |
| `exploratory_*.py`, `further_checks_v*.py` | Exploratory analyses, made after results were known |
| `original_hash.py` | Links the hash of a translated file to the hash of the original |

### `3_results/`: hashes, predictions, results

| Path | Content |
|---|---|
| `notebook_1/hashes_three_public_sets.csv` | SHA-256 hash of all 69,555 files with dataset and path |
| `notebook_3/images.csv` | **The central table:** one row for each of the 33,981 distinct images |
| `notebook_3/split.npz`, `scored.csv`, `pair_near_duplicate.csv.gz` | Splits, scored images and hash links of the hash experiment |
| `notebook_4/` | Predictions, losses and settings of 190 runs; `results_stage1.json` |
| `stage_cd/`, `stage_G/`, `stage_H/`, `stage_V/`, `stage_W/` | The same for the later runs, one folder for each run |
| `stage_E/`, `stage_F/` | Scores of the second detector and of SSCD |
| `label_check/` | Answers of the two viewers (`person_1`, `person_2`) and the result of the label check |
| `numbers_*.json` | Further numbers used in the paper |

Each run folder holds `metrics.json` (settings, seed, plan hash, training loss) and `predictions.npz` or `predictions.npy` (predictions).

### `5_addendum/`: made for this version of the paper

| File | Content |
|---|---|
| `label_effects_on_deletion.py`, `label_effects_on_deletion.txt` | How the deletion result changes if more labels were wrong than the label check found (Section 3.5). It only reads the stored predictions |
| `draw_paper_figures.py` | Draws Figures 3 and 4 of the paper from the stored results |
| `figure_3_gain_by_produce.png`, `figure_4_drop_and_gain.png` | The two figures |

## Data

Download the datasets from Kaggle. They are not redistributed here.

| Name | Kaggle dataset | Files | Distinct images | Licence stated on Kaggle |
|---|---|---|---|---|
| A | `sriramr/fruits-fresh-and-rotten-for-classification` | 27,198 | 13,599 | unknown |
| B | `swoyam2609/fresh-and-stale-classification` | 30,357 | 23,070 | CDLA-Permissive 1.0 |
| C | `muhriddinmuxiddinov/fruits-and-vegetables-dataset` | 12,000 | 11,768 | CC0 |
| F | `shashwatwork/fruitnet-indian-fruits-dataset-with-quality`, folders of good and of bad quality | 18,452 | 18,452 | CC BY 4.0 (original: Mendeley Data b6fftwbr2v) |
| S | `narayanibokde/augmented-dataset-for-fruits-rottenfresh` | 12,335 | 12,335 | CC BY 4.0 (original: Mendeley Data bdd69gyhv8) |

## Reproduce the numbers without a GPU

Python 3.11 or later. No images are needed.

```bash
git clone https://github.com/VanTrietTRAN/QNUJS_Dotuoitraicay.git
cd QNUJS_Dotuoitraicay
pip install -r requirements.txt
python -B check_package.py before          # check all files and keep a copy of the stored results
cd 2_kaggle/source_code
python -B analysis_stage_cd.py        # main experiment, about 2 min
python -B analysis_stage_F.py         # SSCD check, also gives the main value of the hash experiment
python -B analysis_stage_G.py         # runs added later, first group, a few minutes
python -B analysis_stage_H.py         # supplied folders and 45 epochs, a few minutes
python -B check_stage_G.py              # independent check with scikit-learn
python -B check_stage_H.py
python -B exploratory_stage_H.py           # exploratory checks of the last group
python -B further_checks_v9.py           # results by certainty of the link
python -B further_checks_v12.py          # overlap by evidence, six classes of dataset A
python -B further_checks_v13.py          # deletion with ordinary models, control images, SSCD check of the folders
python -B further_checks_v14.py          # labels of another study, folders of B by type of copy, gain by SSCD similarity (reads two small files online)
python -B analysis_label_check.py      # label check
python -B further_checks_v15.py          # gain without wrong labels, without single kinds of produce, with links of at least 0.92
python -B analysis_stage_V.py         # vision transformer, about 1 min
python -B further_checks_v16.py          # kinds of produce, what drives the drop after deletion, sources of the images, 45 against 15 epochs
python -B further_checks_v17.py          # deletion against gain from the same pairs of models, several minutes
python -B further_checks_v18.py          # the same with proven copies and without doubtful control images, unchecked labels, bitter gourd, several minutes
W=../../1_data/stage_w; R=../../3_results/stage_W
python -B analysis_stage_W.py $W $W $R $W $R/results_stage_W.json          # datasets F and S, under 1 min
python -B check_stage_W.py $W $W $R $W $R/results_stage_W.json             # the same numbers by a separate program
python -B count_errors_stage_W.py $W $W $R $W $R/error_counts_stage_W.json
cd ../..
python -B check_package.py after            # prints the largest difference between stored and new numbers (0.0, or up to 0.001 from rounding)
python -B 4_figures/draw_figures.py          # draws the charts of this README
python -B 5_addendum/label_effects_on_deletion.py   # wrong labels and the deletion check
python -B 5_addendum/draw_paper_figures.py          # Figures 3 and 4 of the paper
```

Each analysis script overwrites its own JSON file in `3_results/`. On some machines, three values in `numbers_further_checks_v17.json` change in the last digit (for example 1.664 and 1.665). The original scripts show the same change, so it comes from rounding. The scripts in `5_addendum/` only read the stored results.

| In the paper | File | Script |
|---|---|---|
| Overlap by evidence (Table 3) | `numbers_further_checks_v12.json` | `further_checks_v12.py` |
| Hash experiment (Section 3.3) | `notebook_4/results_stage1.json` | `dg37_stage1_analysis.py`, called in notebook 4 |
| Main experiment (Table 4) | `stage_cd/results_stage_cd.json`, `stage_G/results_stage_G.json` | `analysis_stage_cd.py`, `analysis_stage_G.py` |
| Vision transformer (Table 4, Section 3.2) | `stage_V/results_stage_V.json` | `analysis_stage_V.py` |
| Label check (Section 3.2) | `label_check/results_label_check.json` | `analysis_label_check.py` |
| Exploratory rows of Table 4, gain without single kinds of produce (Section 3.2) | `numbers_further_checks_v15.json` | `further_checks_v15.py` |
| Gain by kind of produce (Figure 3), okra and the sources of the images (Sections 3.2, 3.5), 45 against 15 epochs (Section 3.4) | `numbers_further_checks_v16.json` | `further_checks_v16.py` |
| Certainty of the relatives (Section 3.2) | `numbers_further_checks_v9.json` | `further_checks_v9.py` |
| Supplied folders, longer training (Table 5) | `stage_H/results_stage_H.json` | `analysis_stage_H.py` |
| Deletion against gain from the same pairs of models (Table 6, Figure 4), share of errors removed, images missed by one to four models (Section 3.2) | `numbers_further_checks_v17.json` | `further_checks_v17.py` |
| Bitter gourd (Section 2.3), gain if unchecked labels were wrong as well (Section 3.2), deletion with proven copies and without control images that have an SSCD match (Section 3.5) | `numbers_further_checks_v18.json` | `further_checks_v18.py` |
| Deletion with ordinary models (Section 3.5) | `numbers_further_checks_v13.json` | `further_checks_v13.py` |
| Gain by SSCD similarity (Section 3.2), folders of B by type of copy (not in the paper), check against published labels (Section 3.8) | `numbers_further_checks_v14.json` | `further_checks_v14.py` |
| Deletion if more labels were wrong (Section 3.5) | `../5_addendum/label_effects_on_deletion.txt` | `label_effects_on_deletion.py` |
| Datasets F and S (Table 7, Section 3.6) | `stage_W/results_stage_W.json`, `stage_W/error_counts_stage_W.json` | `analysis_stage_W.py`, `check_stage_W.py`, `count_errors_stage_W.py` |
| Detectors (Table 8) | `stage_E/*.json`, `stage_F/results_stage_F.json` | `analysis_stage_E.py`, `analysis_stage_F.py` |

## Train again

The notebooks were written for Kaggle with two Tesla T4 GPUs. The whole study needs several sessions; the last group alone took about 13 GPU hours.

1. Create a notebook on Kaggle and import the `.ipynb` file.
2. Add datasets A, B and C under *Add input*. For notebooks 4 and later, also add the output of the earlier notebooks that the first cell asks for.
3. Switch on *GPU T4 x2* and *Internet*, then run all cells.
4. Notebooks with many runs save after each run and continue from saved runs when their output is added as input.

All settings (15 or 45 epochs, AdamW, batch size 32, learning rates 10⁻³ and 10⁻⁴, seeds) are stored in each `metrics.json`. Small differences between GPUs are to be expected.

## Use the lists for your own work

**Find out which of your images are in the three datasets, and keep relatives together when you split:**

```python
import hashlib, pandas as pd
from pathlib import Path

images = pd.read_csv("3_results/notebook_3/images.csv", dtype=str).set_index("sha256")
rows = []
for path in Path("my_images").rglob("*"):
    if path.is_file():
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        if h in images.index:
            rows.append((str(path), images.loc[h, "cluster_name"], images.loc[h, "cluster"]))
found = pd.DataFrame(rows, columns=["file", "name_group", "cluster"])
print(found.groupby("cluster").size().sort_values(ascending=False).head())
```

`cluster_name` groups versions of one photograph by file name. `cluster` is the wider cluster of the hash experiment, which also uses hashes and contains false links. The clusters of the main experiment are better and are stored as `cluster` in `1_data/stage_cd/split_cd.npz`, in the row order of `images.csv`:

```python
import numpy as np

clusters = np.load("1_data/stage_cd/split_cd.npz")["cluster"]     # one value for each row of images.csv
```

They can be passed as `groups` to `GroupShuffleSplit` or `StratifiedGroupKFold` of scikit-learn.

**Four recommendations from the study**

1. Do not take a supplied test folder on trust. Hash all files and compare folders and sources.
2. Link versions and near-duplicates and put whole clusters into one set, before any augmentation.
3. Report scores with one image per cluster.
4. To learn what duplicates added, train again without them. Do not only delete them from the test set.

## File formats and vocabulary

Rows of `images.csv` are numbered from 0. The number is the image index (`pos`) used in all other files.

| Word | Meaning | Word | Meaning |
|---|---|---|---|
| `category`, `produce` | kind of produce | `label`, `state` | Fresh or Rotten |
| `file` | file path inside the Kaggle dataset | `datasets` | datasets that hold the image |
| `cluster`, `cluster_name` | cluster, name group | `pair` | number of the split (0 to 9) |
| `scored` | scored image | `weights` | weight |
| `having`, `with`; `wo`, `without` | with and without relatives in training | `without` in the column `level` | control image |
| `T`, `X` | the two halves of the related test clusters | `leaky`, `clean` | training sets of the hash experiment |
| `same_original` | same source photograph | `near_duplicate` | near-duplicate |
| `copies`, `other_shot`, `distant` | copies, other screenshots, distant screenshots | `ordinary`, `orig` | ordinary training set |
| `predictions`, `predicted` | predictions | `gain` | gain |
| `delete`, `drop` | deletion from the test set, drop after it | `t_corrected` | corrected *t* interval |
| `by_pair` | value of each split | `plan_hash` | hash of the plan used in the run |
| `always_wrong` | misclassified by all models | `Unsure`, `unclear` | not sure, unclear |

Values such as `[1.72, 1.35, 2.18]` are estimate, lower and upper limit of the 95% interval, in percentage points.

## Limits you should know

- Relatives were inferred. Neither detector is a gold standard. On 161 pairs of screenshots of dataset A that another study labelled by eye ([doi:10.5281/zenodo.25125422](https://doi.org/10.5281/zenodo.25125422)), 41 of the 42 links of the second detector at 0.80 show the same picture, and it misses 18 of 59 such pairs. The pairs were chosen by similarity and cover one dataset only. SSCD still found matches for 27% (hash experiment) and 11% (main experiment) of the related images in training sets meant to be clean.
- By SSCD, 60% of the control images of the hash experiment also have a match in training. Without them the gain is 0.56 points, and the cautious interval then includes zero.
- Labels come from folder names. Only 123 were checked by eye, by two viewers, one of them an author. When the labels judged wrong were corrected for scoring, the gain with 24 classes fell from 1.72 to 1.42 points. Another 588 images, missed by one to three models, were not checked. If wrong labels were as frequent among them as among the 83 checked images that all models missed, the gain would be about 0.9 points, and about 0.4 if the unclear images were counted as wrong as well. These two values are estimates, not measurements.
- Okra contributes about a third of the gain with 24 classes. Without it the gain is 1.15 points. It is a small and hard kind, and none of its scored images has a relative proven by a file name.
- The vision transformer is small, was pretrained on ImageNet-1K only and covers five splits. No large network and no network pretrained on more data was trained in full.
- Datasets A, B and C share many images. F and S share none with them, but they were tested with two networks and one recipe only, and no model of one dataset was tested on photographs of another.
- The value for dataset B rests on a single split. There 64% of the scored images have an identical file in training; on the random splits identical files were removed first.
- With 24 classes only 22 are scored, because all images of bitter gourd belong to clusters that are too large: by file name, its 684 images are versions of only 25 photographs.
- No published model was run again, so nothing here says how far a published score is inflated.

## Analysis plans

Each step had a written plan. Its hash is stored in the `metrics.json` of every run (`plan_hash`), and the analysis scripts refuse results with another hash. Except for the last two, the plans were **not** published before the runs, and later plans were written when earlier results were known. The plan of the vision transformer runs (`PLAN_STAGE_V.md`) was made public before any of their results were known: on 29 December 2026 at 12:43 (UTC+7), commit `92af557` of the first version of this repository, `NNA11111111/DG37_Dotuoitraicay`. The plan for datasets F and S (`PLAN_STAGE_W.md`) was published here on 1 January 2027 at 20:19 (UTC+7), commit `86a2af9`, before the first run on 2 January 2027. The plans here are full translations and contain the working notes of the originals.

**The paper departs from the plans in its main result.** The plans of the main experiment, of the check with SSCD and of the two groups of runs added later state that the value of the hash experiment, 0.64 points, remains the main result. The paper uses the main experiment, 1.72 points, as its main measurement instead, because its links are better founded and every related image is scored both with and without its relatives. This was decided after both results were known. Both values are reported.

One error was corrected after results had been seen. In the SSCD check, negative scores had been stored as unsigned integers, so 520 pairs were counted among the links of at least 0.80. The share of confirmed links changed from 86.4% to 88.8%. No split, training run or gain was affected. The earlier output is kept as `3_results/stage_F/results_stage_F_before_correction.json`.

**Exploratory analyses, added after results had been seen:** all comparisons of deletion and gain, also with proven copies only and without control images that have a match (except one: for the supplied folders of B, the comparison over all test files in accuracy was fixed in `PLAN_STAGE_H.md` before the runs); the results without control images that have a match; the SSCD check of the supplied folders and their results by type of copy; the check against labels from another study; the results by SSCD similarity and by certainty of the link; the results for the six classes of dataset A; the detector thresholds below 0.92 and the gain with links of at least 0.92; the shares of errors removed in the hash experiment and over all scored images; the comparison of networks across training sets; the check of links against labels; all calculations with other weights; the results by source of the images and by kind of produce; the comparison of scores after 45 and 15 epochs with the last epoch; and the results without single kinds of produce, without images that are always misclassified and with corrected labels, including the estimate for the unchecked labels. The label check had its own plan, written before the viewing but after all training results were known.

**Review of 300 image pairs by eye.** A viewer had to judge at least 18 of 20 known pairs correctly for the answers to count. Three rounds, two by one of the authors and a later one by a second person, reached 13, 12 and 12. The answers are therefore not used.

In the notebooks and `nb*.py`, a few on-screen messages were shortened after the runs. The training code is unchanged.

**Not included:** the photographs, a small case study on a merged collection from an earlier project, and the answers of the review of image pairs. In the answers of the label check, names were replaced by `person_1` and `person_2`, and the time of day was removed.

## Translation

The study was carried out with code, plans and lists in Vietnamese. After the runs, all texts and the names of files, variables and result keys were translated into English for this repository. The calculation did not change: every analysis script listed under [Reproduce the numbers](#reproduce-the-numbers-without-a-gpu) was run again on the translated files and gave the stored numbers.

- **Hashes.** Every run stored the hash of its plan, and some also those of its lists and code. These are the hashes of the original files. `1_data/original_hashes.json` links each translated file to its original, and the analysis scripts use this table. A file that is changed later is no longer in the table, so the checks fail for it as before.
- **Originals.** The files as they were used in the runs are kept in `NNA11111111/DG37_Dotuoitraicay`, commit `98d3482`.
- **Training again.** The notebooks work with the translated plans and lists. If an analysis script refuses new runs because of their plan hash, replace the content of `original_hashes.json` by `{}`.

## Licence and citation

Code: MIT ([LICENSE](LICENSE)). Lists, splits, predictions and results: CC BY 4.0 ([LICENSE-DATA.md](LICENSE-DATA.md)). The photographs belong to their owners and are not covered.

Please cite the paper and this repository; see [CITATION.cff](CITATION.cff).
