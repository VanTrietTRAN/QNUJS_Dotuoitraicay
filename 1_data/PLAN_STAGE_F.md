# DG37, stage F: check of the duplicate links with SSCD, fixed before the run

*English translation, made after the runs. The original text, in Vietnamese, is the one whose hash `a5d1e9342a8bae94` is stored with the runs; it is kept in the repository `NNA11111111/DG37_Dotuoitraicay` (commit 98d3482). File names are given as they are in this repository.*

Written on 26 December 2026. At that time all training results (including stage C+D) and the results of stage E **were known**. SSCD had **not** been run on any image of this study.

From the moment notebook 8 runs on Kaggle, **this file, `dg37_stage_F.py` and `stage_f/` are not edited**. Their hashes are written into the results.

## 1. Questions

1. Does SSCD, a standard tool for copy detection, agree with the links made by the detector of stage E?
2. In experiment 3, do the "related" images really have a duplicate in the "seen" training set and none in the "unseen" one?
3. What are the gains in experiments 3 and 1 if only images checked by SSCD are used?

## 2. Calculation

- Model `sscd_disc_mixup` (ResNet50, the TorchScript version released by its authors), the one its authors recommend. No retraining and no tuning.
- Images are resized to 320 × 320 as the authors instruct. SSCD was not designed for large rotations, so the query image is tried in 24 orientations: 12 angles in steps of 30°, with and without mirroring. Empty areas are black.
- **The similarity** of two images is the largest cosine over the 24 orientations, in both directions (each image queries the other).
- **All pairs** of the 33,981 images are compared. File names, hashes, labels and scores of stage E are not used to choose pairs.

## 3. Threshold

The main threshold **T** is the larger of two numbers:

- **0.75**, the threshold published by the authors of SSCD (90% precision on the DISC dataset);
- the lowest threshold at which at most **0.1%** of the pairs of *different kinds of produce* pass, computed on half 0 of the name groups. These are 10,000 random images, each paired with the most similar image of another kind of produce.

Results at exactly 0.75, at T − 0.1 and at T + 0.1 are only described.

## 4. Test of SSCD, on half 1 only

- How many percent of the rotated and shifted versions in dataset A are matched to their originals. Required: 90%, as in stage E.
- How many percent are found of 3,000 images of datasets B and C distorted by the computer, **exactly the images used in stage E**. Required: 80% in each dataset, as in stage E.
- How many percent pass of the pairs of different kinds of produce, and of the pairs of the same kind with opposite labels.

## 5. Numbers to report

**a. Comparison of the two tools.** The share of pairs from different name groups and the same kind of produce that SSCD confirms, by the score of stage E: from 0.8; 0.5 to 0.8; 0.3 to 0.5; below 0.3 (random samples for the last two). The share of pairs linked only by hashes that is confirmed.

**b. Are the training sets as designed?** For the images scored in experiments 3 and 1: the share of related images that have an image with SSCD ≥ T, of the same kind of produce, in the "seen" training set and in the "unseen" one; the same for the control images.

**c. Main number of stage F:** the mean gain in Macro-F1 of the two 24-class networks on **checked images**. A related image must have an image with SSCD ≥ T in the "seen" training set and none in the "unseen" one; a control image must have none in either. Weights as before; the 95% interval and the corrected *t* interval as in stage C+D. Report the number of classes that still have scored images.

**d. In addition:** the four configurations of experiment 3; the related images alone; the share of errors removed; the gain on checked images in experiment 1 (mean over the four configurations, and ResNet18 trained in full).

**e.** The share of test images in the random splits that have an image with SSCD ≥ T in the remaining part.

Every other calculation is exploratory and must be marked as such.

## 6. What will be written for each result

| Result | Text in the paper |
|---|---|
| In any case | Report everything in Sections 4 and 5. The main number of the paper remains 0.64, and that of experiment 3 remains 1.72, as in the earlier plans. The numbers of stage F stand beside them and are marked as a check made after the results were known |
| SSCD does not meet the requirements of Section 4 | Say plainly that SSCD is not good enough on this type of image either; do not call it a gold standard |
| At least 90% of the pairs from 0.8 are confirmed | "A standard tool agrees with these links" |
| 70% to below 90% confirmed | "Agrees with most of them", with the number |
| Below 70% confirmed | Say in the abstract that many links are not confirmed by SSCD, and that "related images" may include many that are only similar |
| The "unseen" training set still has an image with SSCD ≥ T for at most 5% of the related images | "Almost clean according to both tools". Do not write "completely clean" |
| More than 5% and up to 20%; more than 20% | Give the number in Section 3.4 and in the limitations; above 20% also in the abstract |
| The gain on checked images has a 95% interval that contains 0 | Say so clearly in the abstract and in the conclusion |

SSCD may take two consecutive, almost identical shots for copies, or may be misled by similar backgrounds. This must be mentioned when the results are read.

## 7. Example images

The list of image pairs is drawn **before the images are seen**, with a fixed seed, from the results of stage E. Only images that are not in dataset A are used (the licence of A is unclear). Six groups with 8 pairs each:

1. same original by file name;
2. near-duplicates linked by both the hashes and the detector;
3. linked by the detector, missed by the hashes;
4. taken at most 10 seconds apart, not considered one image by the detector;
5. two kinds of produce wrongly linked by the hashes;
6. doubtful, stage E score from 0.5 to 0.8.

The paper uses the **first pair** of every group in the order drawn (or the first two if there is room). A pair may be skipped only if an image shows a person, has text that identifies someone, or repeats a pair already used, and the skipped pair must be recorded. Pairs are not chosen because they look nicer or more convincing.

Images are printed in the paper only if the mentor agrees, with source and licence (dataset B: CDLA-Permissive 1.0; dataset C: CC0).
