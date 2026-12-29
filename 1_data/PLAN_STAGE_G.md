# Plan for stage G: training on ordinary splits, a light network, a second seed

*English translation, made after the runs. The original text, in Vietnamese, is the one whose hash `3d6fa0fd7ba32da6` is stored with the runs; it is kept in the repository `NNA11111111/DG37_Dotuoitraicay` (commit 98d3482). File names are given as they are in this repository.*

Written on 26 December 2026, **before notebook 9 was run**, when all results of the earlier stages were known. This stage answers three points raised in two reviews of draft v9 (working notes).

Data and splits are unchanged: package `bd1ea6036a60c50c` (33,981 images), the ten splits of experiment 1 (`3_results/notebook_3/split.npz`) and the ten splits of experiment 3 (`1_data/stage_cd/`, hash `5758812ea28d52e7`). Nothing is split again and no scored image is chosen again.

## 1. Questions

- **a.** The "ordinary" score in the paper is composed from two models. What is the score if the network is trained directly on the ordinary random split, and how does the total deviation divide into parts?
- **b.** Is a light network that is common in this field affected by leakage? Does the ranking of the networks change?
- **c.** How much does the gain vary with the training seed? How does it change over the epochs?

## 2. Training runs: 100 runs

| Part | Training set | Configuration | Runs |
|---|---|---|---|
| G1 | All images outside the test part of experiment 1 (about 27,180 images) | The 5 configurations of experiment 1, old recipe | 50 |
| G2 | All images outside the test part of experiment 3 (about 27,180 images) | ResNet18, 24 classes, new recipe | 10 |
| G3 | The two training sets of experiment 3 | **MobileNetV2**, 24 classes, new recipe | 20 |
| G4 | The two training sets of experiment 3 | ResNet18, 24 classes, new recipe, **another seed** | 20 |

- Everything else is as before: 15 epochs, batch 32, AdamW, learning rates 10⁻³ and 10⁻⁴, augmentation and schedule as in stage C+D, ImageNet-1K weights version V1, always the last epoch. No hyperparameter search.
- Seeds: G1 is 1000 + number of the split, G2 and G3 are 3000 + number of the split (as before), G4 is 4000 + number of the split.
- MobileNetV2 keeps its dropout of 0.2 before the last layer.
- G2, G3 and G4 store the predictions on the test part at epochs 1, 2, 3, 5, 8, 11 and 15. The intermediate epochs **only show the course** and are not used to choose a model.
- If the hours run out midway, the runs continue in a later session. A part without all ten splits is not analysed.

## 3. Calculation

### a. Ordinary score measured directly (G1)

For every configuration and split, with the model trained on the ordinary training set (the "ordinary model"):

- *F*image: Macro-F1 over all test images. *F*cluster: one image per cluster. *F*scored: the scored images of experiment 1 with the old weights.
- Total deviation measured directly: *G* = *F*image − old clean score. Its parts: *R* = *F*image − *F*cluster; *M* = *F*cluster − *F*scored; the rest *Δ'* = *F*scored − old clean score.
- *Δ'* differs from the Δ = 0.64 of the paper in one point: the ordinary training set has about 3,700 more images. The difference on the control images is therefore reported as well, to show the part due to more images.
- Deletion of duplicates from the test part: *F*image minus the score on the test images without an image of the same cluster in the ordinary training set.

**Main number of this part:** the difference between the directly measured *F*image and the composed *F*image of the paper, mean over four configurations.

### b. Light network (G3)

**Main number of this part:** the gain in Macro-F1 of MobileNetV2 over all test clusters, computed as in experiment 3 (22 classes, old scored images and weights). In addition: the corrected *t* interval, the gain on the related images, the share of errors removed, the score after merging to fresh/rotten.

Ranking of ResNet18, ConvNeXt-Tiny and MobileNetV2 with and without related images: report the number of splits in which the order of each pair of networks stays the same or is reversed.

### c. Seed and epoch (G3, G4)

- The gain of ResNet18 with each seed, the mean of the two seeds, and the standard deviation due to the seed (standard deviation of the difference between the two gains on the same split, divided by √2).
- The gain and the share of errors removed on the related images at every stored epoch, for MobileNetV2 and for ResNet18 with the new seed.

### d. Experiment 3, ordinary split (G2)

The directly measured *F*image of ResNet18 with 24 classes, minus the score without related images in experiment 3. Shown beside the composed number of the paper.

**Confidence interval:** 95%, 10,000 resamples of clusters and splits, as in the earlier stages.

## 4. What will be written for each result

| Result | Text in the paper |
|---|---|
| In any case | Report everything in Section 3. The main number of the paper remains 0.64, that of experiment 3 remains 1.72. Table 4 uses the **directly measured** numbers; the composed ones move to the appendix. State clearly that this stage was made after other results were known |
| The 95% interval of the difference (Section 3a) lies entirely within ±0.5 points | "The earlier composition gave almost the directly measured result" |
| The interval exceeds ±0.5 points | Say plainly that the composition is not accurate enough and give the difference |
| *R*, *M*, *Δ'* or the "deletion from the test part", measured directly, lead to a conclusion that differs from the paper | Change the conclusion to the directly measured numbers, including the statement "deleting duplicates lowers the score by more than their true effect" |
| MobileNetV2: the 95% interval excludes 0 | "A light network is affected as well", with the number; if the *t* interval contains 0, add that this is not certain |
| MobileNetV2: the 95% interval contains 0 | "No effect was seen in the light network", mentioned in the abstract |
| The ranking is reversed for at least one pair of networks, by the mean score | Say which pair and in how many splits. Do not write "the wrong model is chosen" if it is reversed in fewer than 8 of 10 splits |
| The two seeds give gains that differ by more than 0.5 points | Mention it in the limitations and use the standard deviation due to the seed when discussing the confidence interval |
| Course over the epochs | Description only. Nothing is inferred for training longer than 15 epochs |

Every other calculation is exploratory and must be marked as such.
