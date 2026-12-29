# DG37, stage E: plan for a second search for duplicate images, fixed before the run

*English translation, made after the runs. The original text, in Vietnamese, is the one whose hash `52a7713c18c8d425` is stored with the runs; it is kept in the repository `NNA11111111/DG37_Dotuoitraicay` (commit 98d3482). File names are given as they are in this repository.*

Written on 25 December 2026. At that time all training results, the results of two rounds of review by eye and the reverse measurement in the working notes **were known**. There was **no** result of the new search on real images yet; it had only been tried on drawn images.

From the moment notebook 6 runs on Kaggle, **this file and `dg37_detector.py` are not edited**. The hashes of both are written into the results.

## 1. Questions

1. How many percent of the duplicate images does the new search find, and how many wrong ones does it accept?
2. How many percent of the pairs linked by hashes are confirmed to show the same image?
3. How many duplicates of the scored images are left in the clean training sets of experiment 1?
4. What is the gain if only checked images are used?

## 2. Search

Data: 33,981 images of package `bd1ea6036a60c50c`. Files whose names show that they come from the same original are joined into one **name group**.

**Choice of the pairs to compare.** By the similarity of DINOv2 ViT-S/14 features, without pairs of the same name group:
- the 10 most similar name groups for every image, in the whole collection;
- the 3 most similar name groups for every scored image, in every training set of every split;
- all pairs that are linked only by hashes (79,002 pairs);
- the 300 pairs reviewed by eye, and the pairs with known answers in Section 3.

**Comparison of a pair.** 48 rotation angles are tried, with and without mirroring, 7 scales from 0.68 to 1.47 and all shifts; the best match is taken and refined. The two directions may be stretched differently by at most 8%. The image is then divided into cells of 13 × 13 pixels (long side of the image 160 pixels) and the correlation coefficient of the detail is computed in every cell. Only cells with detail in at least one of the images are used. **The score** is the mean over the cells. The common part must be at least 35%.

## 3. Automatic thresholds

The name groups are divided into two random halves by the hash of the name. **Half 0** is only used to set the threshold, **half 1** only to test the detector.

The threshold is the lowest score that satisfies both conditions on half 0, and not below 0.5:
- at most **0.1%** of the pairs of *different kinds of produce* pass (10,000 random images, each paired with the most similar image of another kind of produce; certainly different images);
- at most **1%** of the pairs *distant in time* pass (pairs chosen by DINOv2, both in dataset A, same kind and label, taken more than 10 minutes apart). Such pairs are almost certainly different images: of the 26 pairs of originals more than 10 minutes apart that the hashes link, none has nearly equal hashes (pHash at most 2 and dHash at most 4).

**Strict version** for a robustness check: at most 0.05% of the pairs of different kinds and 0.5% of the pairs distant in time.

## 4. Test of the detector, on half 1 only

- How many percent of the rotated, shifted, mirrored and noisy versions in dataset A are matched to their originals.
- How many percent are found of 3,000 images of datasets B and C that are distorted by the computer (any rotation angle, mirroring, shifts up to 15%, crops of 70–100%, resizing, brightness, JPEG compression). Two numbers are reported: for the comparison step alone, and for the whole procedure (the original must be among the 10 most similar groups).
- How many percent of the pairs of different kinds and of the pairs distant in time are wrongly accepted.
- How many percent of the pairs taken at most 60 seconds apart are considered the same image: description only, because the answer is not known.

## 5. Recalculation

Two images are **related** if they belong to the same name group, or if their name groups have at least one confirmed pair. One step only, **no further transitive linking**.

- **Missed:** the share of related images (and of control images) for which the clean training set still has a related image by the new search.
- **Main number of stage E:** the mean gain in Macro-F1 over the four configurations, weighted as before, on **checked images**. A related image must have a confirmed related image in the leaky training set and none in the clean one; a control image must have none in either.
- In addition: the gain on the related and on the control images alone, ResNet18 trained in full, the reverse measurement, the strict version, and the gain when only the images with missed relatives are dropped.
- 95% interval: 10,000 resamples of the old clusters and the splits, as for the main number of the paper.
- Existing predictions are used. Nothing is trained again.

## 6. What will be written for each result

| Result | Text in the paper |
|---|---|
| In any case | Report everything in Sections 4 and 5. The main number of the paper remains 0.64 as in the earlier plan; the numbers of stage E stand beside it and are marked as made after the training results were known |
| Fewer than 90% of the rotated and shifted versions in dataset A found, or fewer than 80% of the images distorted by the computer (whole procedure, B and C separately) | Say that the detector is not good enough to conclude whether the clean training set is clean |
| At most 5% of the related images still have a relative | "Almost clean according to this detector". Do not write "completely clean" |
| More than 5% and up to 20% | Say that some remain and give the number in Section 3.4 and in the limitations |
| More than 20% | Say in the abstract that the clean training set still leaks |
| The gain on checked images has a confidence interval that contains 0 | Say so clearly in the abstract and in the conclusion |
| Most pairs with different labels or kinds of produce are not confirmed | Say that those mixed clusters mainly come from wrong links |

The new search may take two consecutive, almost identical shots for one image. The text must then say "the same or almost the same image".

If the notebook runs out of time, the pairs that are dropped are the least important ones (only among the 10 most similar groups in the whole collection). Report the number of dropped pairs.

The new clusters (file names plus confirmed pairs within the same kind of produce) are only for a later experiment, if there is one, and that experiment needs its own plan.
