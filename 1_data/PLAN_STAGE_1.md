# DG37, stage 1: analysis plan fixed before the runs

*English translation, made after the runs. The original text, in Vietnamese, is the one whose hash `148808e5909569fb` is stored with the runs; it is kept in the repository `NNA11111111/DG37_Dotuoitraicay` (commit 98d3482). File names are given as they are in this repository.*

Written on 24 December 2026, before any run of stage 1 was trained. Stage 1 was chosen on 24 December 2026.

After the runs, **this file is not edited**. Any analysis outside this file must be described in the paper as "added after the results had been seen". Notebook 4 writes the hash of this file (first 16 characters of the SHA-256) into every run, so changing a single character would show.

What was known before the plan was made: the results of the 24 earlier runs (mean over four configurations +0.66 points). The new way of splitting may only be adjusted by counts of images and clusters, not by any score.

## 1. Questions

1. On the union of the three public datasets, split at random, how much does training on images related to the test images raise Macro-F1?
2. Is this effect larger when the network is trained in full?
3. In dataset A, do shots taken a few seconds apart leak as much as copies?

## 2. Differences from the 24 earlier runs

| | 24 earlier runs | Stage 1 |
|---|---|---|
| Images | 30,499 images present in the earlier project | The whole union A + B + C, about 33,981 images |
| Original split | Taken from that project | Random, within each kind of produce and label |
| Number of splits | 1 | 10 |
| Choice of epoch | By the validation set (the original one leaks) | Always the last epoch (15), no validation set |
| Network trained in full | No | Yes, ResNet18, BatchNorm updated as usual |

Byte-identical images are removed **before** splitting. This is a common cleaning step, so the leakage that remains consists only of versions of the same original and of near-duplicates. The gain measured in this way is smaller than or equal to the gain without the removal, which makes the test stricter.

## 3. Part 1: union A + B + C (100 runs)

**Split.** Random 5-fold split, repeated twice, which gives 10 split pairs. In each pair one fold (20% of the images) is the test part and the rest is the training part.

**Two kinds of training set in a pair.** From the same random training set:
- Choose at random 1/3 of the test clusters that have related images in training (the same share in every group). Match each of them with another cluster of the same group with nearly the same number of images.
- **Leaky** training set: keeps the images of the chosen test clusters, removes the matched clusters.
- **Clean** training set: removes the chosen test clusters, keeps the matched clusters.

The two training sets have exactly the same number of images and of clusters in every group (kind of produce, label). They differ only in which clusters are removed.

**Scored images.** One image per cluster, chosen by its hash:
- **related** group: the chosen test clusters;
- **control** group: clusters that lie entirely in the test part.

Clusters with several labels or several kinds of produce, and clusters that hold more than 5% of the training images of their group, are not scored.

**Configurations.** The four earlier ones (DINOv2 and ResNet18, frozen and with the last block trained) and ResNet18 trained in full. Hyperparameters as before, no image augmentation. One seed per pair, shared by the two kinds of training set.

### Main number

**Gain** = Macro-F1 (leaky training set) minus Macro-F1 (clean training set), on the same scored images, mean over 10 pairs. Images of the related group are weighted (about 3) so that they represent all test clusters of the random split.

Three hypotheses are tested in order at the two-sided 5% level. If one fails, the following ones are only described:

- **H1:** the mean over the four earlier configurations differs from 0.
- **H2:** ResNet18 trained in full differs from 0.
- **H3:** ResNet18 trained in full differs from ResNet18 with only the last block trained.

### Confidence interval

10,000 resamples, each of which resamples both the clusters and the 10 split pairs. Clusters are drawn jointly for all pairs. A *t* interval with the Nadeau–Bengio correction is given for reference; it is much wider.

This was tried beforehand with simulated predictions on exactly this structure, 96 times for each case: the main interval has a true coverage of 98%; without an effect it gives a false alarm in 2%; with a true effect of about 0.8 points it detects it in 99%. The *t* interval covers 100%, that is, it is too cautious.

### Secondary numbers agreed in advance

- The gain in the related group, in the control group, and the difference between the two.
- Whether the control group is equivalent to 0: the 90% interval of the mean over the four configurations lies within ±0.5 points.
- The gain without weights; separately for images from the same original and for near-duplicates.
- The "usual report" score (all test images) and the score with one image per cluster, for the model trained on the leaky set.
- Nearest neighbour on DINOv2 features (memory only, no training).
- The ranking of the five configurations with each kind of training set.

## 4. Part 2: dataset A alone, by capture time (90 runs)

Dataset A has 1,511 shots with 9 versions each. They are sorted by time, cut into blocks of 5 consecutive shots, and the blocks are divided into 10 parts. Every shot is tested exactly once, on one version chosen by its hash.

Three kinds of training set, equal in the number of images and of shots in every group:

| Kind | What the training set contains |
|---|---|
| With copies | Other versions of the test image itself, as in the split supplied on Kaggle |
| Other shots | No version of the test image, but still shots taken close in time |
| Distant in time | More than 60 seconds away from every test image of the same kind of produce, and no shared cluster |

Three configurations: frozen DINOv2, ResNet18 with the last block trained, ResNet18 trained in full.

Two numbers agreed in advance, as the mean over the three configurations and pooled over the 10 parts: (a) with copies minus other shots; (b) other shots minus distant in time. The 95% interval resamples the parts and then the blocks within a part. This is a secondary result and not part of the chain H1–H3.

## 5. Rules during the runs

- Complete all 190 runs. If the GPU hours run out, continue in the next session; do not stop early because of a result.
- Do not drop a run because its score looks odd. Repeat a run only after a machine error.
- If not all runs can be made, use the first pairs that are complete and state how many remain.
- Before training, the split may be changed if the automatic checks fail. The reason is then recorded in Section 7.

## 6. What will be written for each result

| Result | Text in the paper |
|---|---|
| H1 holds | The gain is confirmed on public data with random splits and repeated splitting |
| H1 fails | The +0.66 of the first round is not confirmed; report the confidence interval, do not say "no harm" |
| H2, H3 hold | A network trained in full is affected, and more than one with only the last block trained (or less, depending on the sign) |
| Part 2 (b) above 0 | Splitting by shot is not clean enough for dataset A; it has to be split by time |
| Part 2 (b) around 0 | Report the confidence interval; say only that no difference was seen |
| The control group clearly differs from 0 | Report it; the two training sets differ in something other than leakage |

## 7. Changes before training

- Compared with the proposal in the working notes: 10 instead of 5 split pairs in both parts (190 instead of 95 runs) for a narrower confidence interval. The time grows little, because byte-identical images are removed before splitting and every run is therefore shorter.
- Clusters are built directly from the file names of the three public datasets, not from the list of names of the earlier project.
