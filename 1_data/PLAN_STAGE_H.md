# Plan for stage H: the supplied folders of datasets A and B, and longer training

*English translation, made after the runs. The original text, in Vietnamese, is the one whose hash `030b0a1905b03bd2` is stored with the runs; it is kept in the repository `NNA11111111/DG37_Dotuoitraicay` (commit 98d3482). File names are given as they are in this repository.*

Written on 27 December 2026, **before notebook 10 was run**, when all results of the earlier stages were known. This stage answers the two most serious points raised in two reviews of draft v12 (working notes).

Data: package `bd1ea6036a60c50c` (33,981 images). Split: `1_data/stage_h/`, hash `4b48f702af31b6b5`, made with `dg37_stage_H_split.py`. Clusters and the relation "relatives" are taken from experiment 3 without change.

## 1. Questions

- **H1.** Datasets A and B come with training and test folders, and every test image has relatives in the training folder. By how much do relatives raise the score for someone who uses the supplied folders as they are? Does deleting byte-identical images from the test folder, as study [21] did, show it?
- **H2.** Does the gain of experiment 3 remain when training is three times as long and the epoch is chosen with a validation set?

## 2. Training runs: 80 runs

| Part | Training set | Network | Runs |
|---|---|---|---|
| H1, halved | 2 datasets × 5 random halvings × 2 sets | ResNet18, MobileNetV2 | 40 |
| H1, as supplied | 2 datasets × 5 seeds, all **files** of the training folder, repeated files kept | ResNet18, MobileNetV2 | 20 |
| H2 | 10 splits of experiment 3 × 2 sets, minus the validation part | ResNet18, 24 classes | 20 |

- **Halving:** without all relatives of the test images, dataset A would keep only 1,206 of its 10,901 training images, so a "clean training set of the same size as the supplied one" is impossible. Instead, within every group (kind of produce, label), the clusters with test images are paired by size and divided at random into two halves. Set 1 keeps the training images of one half, set 2 those of the other. The two sets are equal in the number of images and of clusters in every group (A about 6,290 images, B about 13,900). Every scored image is scored twice: with and without relatives in training.
- **Scored images of H1:** one image per cluster of the test folder. Dataset A: 1,084 images, all certain by file name. Dataset B: 2,286 images: about 1,450 byte-identical to a training image, about 825 certain by file name, fewer than 12 that rely on the detector. There are no control images, because every test image has relatives.
- **Classes of H1:** kind of produce × fresh/rotten. Dataset A has 6 classes. Dataset B is trained with 18 classes and scored on 14, because its test folder has no bell pepper and no bitter gourd.
- **Validation set of H2:** about 10% of the training images of every group, whole clusters only, only clusters that lie entirely in the common part of the two training sets and have no test image. It is removed from both training sets.
- **Recipe:** exactly the new recipe of experiment 3 (batch 32, AdamW, 10⁻³ and 10⁻⁴, augmentation, warm-up in the first epoch and cosine decrease, ImageNet-1K weights version V1). H1 trains for 15 epochs and takes the last one. H2 trains for **45 epochs**, with the cosine spread over all 45. No hyperparameter search.
- **Seeds:** H1 is 5000 + number of the repetition, H2 is 3000 + number of the split (as in experiment 3).
- H2 records the Macro-F1 on the validation set (every cluster has the same weight) and the predictions on the scored images after **every** epoch.
- If the hours run out, the runs continue in a later session. A part without all its runs is not analysed.

## 3. Calculation

### H1

- **Gain Δ:** Macro-F1 with relatives minus without, on the same scored images, weighted so that every group represents all its eligible test clusters.
- **Main number of this part:** Δ of **dataset B**, mean over the two networks. Dataset A is secondary, because A is contained in B and experiment 2 already suggested the result.
- In addition: the share of errors removed; accuracy; the score after merging to fresh/rotten; Δ separately for byte-identical images and for images that only share the name.
- **Ordinary score:** the model trained on the supplied training folder, scored on all test files. The total deviation is this score minus the score without relatives. The supplied training set is larger, so the total deviation is **not** the effect of the duplicates.
- **Deletion of duplicates from the test folder (dataset B):** the accuracy of the ordinary model on all test files, minus its accuracy after removal of the test images that are byte-identical to a training image. It is compared with Δ in accuracy as well. Accuracy is used because after the deletion only 2,698 images of apple, banana and orange remain, exactly the test folder of dataset A, so that Macro-F1 before and after the deletion cannot be compared. All of these 2,698 images still have relatives in training.
- **Confidence interval** 95%: 10,000 resamples of the test clusters and the five halvings. There is only one supplied split, so this interval speaks for that split only. The corrected *t* interval is not used.

### H2

- **Main number of this part:** the gain in Macro-F1 (22 classes, scored images and weights of experiment 3) at the epoch with the highest validation score, chosen for every model separately; in a tie the earlier epoch is taken. The 95% interval and the corrected *t* interval are as in experiment 3.
- In addition: the gain at epoch 45; the share of errors removed; the difference from the existing gain with 15 epochs (ResNet18, 24 classes, 2.11), computed for every split; the course over the epochs.
- The training sets of H2 are 10% smaller than in experiment 3, so the difference from 15 epochs includes this as well.

## 4. What will be written for each result

| Result | Text in the paper |
|---|---|
| In any case | Report everything in Section 3. The main number of the paper by its plans remains 0.64, that of experiment 3 remains 1.72. State clearly that this stage was made after other results were known |
| H1, dataset B: the interval of Δ lies above 0 | "On the supplied split of dataset B, relatives raise the score by ...", mentioned in the abstract |
| H1, dataset B: the interval of Δ contains 0 | "No gain was seen on the supplied split", mentioned in the abstract and in the conclusion |
| H1: after deletion of byte-identical images the score falls by less than Δ, and the interval of the difference lies below 0 | "This deletion does not reveal the leakage although it is real" |
| H1: the score falls by more than Δ, and the interval of the difference lies above 0 | "This deletion overstates the gain", as in experiment 1 |
| H1: the interval of the difference contains 0 | "On dataset B the deletion gives a number close to the gain", and say plainly that this differs from experiment 1 |
| H1, ordinary score | Speak only about the two networks of this paper. Do not write by how much any published paper is inflated |
| H2: the 95% interval and the *t* interval both lie above 0 | "The gain remains when training is three times as long and the epoch is chosen with a validation set" |
| H2: the 95% interval lies above 0 but the *t* interval contains 0 | The same, with "not certain" added |
| H2: the 95% interval contains 0 | "With longer training the gain is no longer seen", mentioned in the abstract, and the conclusion is changed |
| H2: the difference from 15 epochs has a *t* interval that excludes 0 | Say by how much the gain becomes smaller or larger |
| H2: course over the epochs | Description only |

Every other calculation is exploratory and must be marked as such.
