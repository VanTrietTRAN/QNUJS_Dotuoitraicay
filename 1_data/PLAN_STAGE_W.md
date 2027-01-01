# Plan for stage W: do the two findings hold on datasets that share nothing with A, B and C?

Written on 1 January 2027, **before any network was trained on these data**, when all results of the earlier stages were known. Counts of images, clusters and links were known when the plan was fixed (Section 2); no score was.

All experiments so far use datasets A, B and C, which share many images. This stage repeats the comparison of deletion and retraining on two collections photographed by other groups, in India and in Bangladesh.

## 1. Questions

1. Do relatives in training raise the score on these datasets as well (gain Δ > 0)?
2. **Main question:** does deleting related test images, without retraining, misjudge the gain here too (D ≠ Δ), and in which direction?

## 2. Data

| | F | S |
|---|---|---|
| Name | FruitNet: Indian fruits dataset with quality | Fresh and Rotten Fruits Dataset for Machine-Based Evaluation of Fruit Quality |
| Source | Meshram and Patil, Mendeley Data b6fftwbr2v, version 1, CC BY 4.0; Data in Brief 2022, 107686 | Sultana, Jahan and Uddin, Mendeley Data bdd69gyhv8, version 1, CC BY 4.0; Data in Brief 2022, 108552 |
| Copy used | Kaggle `shashwatwork/fruitnet-indian-fruits-dataset-with-quality` | Kaggle `narayanibokde/augmented-dataset-for-fruits-rottenfresh` |
| Photographs | India, three mobile phones | Bangladesh, one Nikon D5600 |
| Part used | folders "Good Quality" and "Bad Quality"; "Mixed Quality" is left out, because it shows several fruits of both states in one image | the released folder "Augmented Image": rotated, flipped, zoomed and sheared versions of 3,200 originals |
| Classes | 6 kinds × good/bad = 12 | 8 kinds × fresh/rotten = 16 |
| Files | 18,452 | 12,335 |
| Distinct images used | 18,452 | 12,335 |
| Byte-identical to an image of A, B or C | 0 | 0 |

The two datasets differ on purpose. F holds the relatives that arise when photographs are taken in quick succession; some images have many, some have none. S holds the relatives that arise when augmented files are released and then divided; nearly every image has several.

The labels good and bad of F are treated like fresh and rotten.

## 3. Related images

The detector, the limits and the code of the main experiment are used **without any change**: certain relatives are pairs of one kind of fruit with a score of at least 0.80, clusters are the transitive union of pairs with a score of at least 0.50. One thing differs: there are no name groups here, so every image is its own group and the 20 instead of 10 most similar images by DINOv2 are compared.

| | F | S |
|---|---|---|
| Pairs with a score of at least 0.80 | 35,534 | 24,677 |
| Images with at least one certain relative | 12,634 (68.5%) | 12,304 (99.7%) |
| Clusters | 6,350 | 2,665 |
| Images alone in their cluster | 3,854 | 26 |
| Images in the largest cluster | 91 | 139 |
| Self-made altered copies with a score of at least 0.80 | 96.6% of 1,500 | 92.0% of 1,500 |
| Self-made altered copies whose original is among the 20 most similar images | 82.4% | 93.1% |
| Most similar pairs of two different kinds of fruit with a score of at least 0.50 | 0.0% of 4,981 | 0.0% of 4,971 |
| Images whose most similar image in A, B and C has a score of at least 0.50 / 0.80 | 0.0% / 0.0% | 0.1% / 0.0% |
| Images with a hash match in the same dataset | 12,793 (69.3%) | 4,249 (34.4%) |

The list of the most similar images is not complete: the originals of some altered copies are missing from it, above all where many images look alike. Some relatives therefore stay unknown, and training sets that should hold none may hold a few. This is expected to make the measured gain smaller, not larger.

**A limit of F, seen before training.** The names of 80% of the files in F give the time of capture. These photographs were taken in only 166 series (a new series starts after a pause of more than 30 seconds); all files of F form 196. Of the control images with a known time, 97% have a photograph of the same class taken at most ten seconds apart in training; of the related images, 91% have one even in the training set without their relatives. Pairs with a score of 0.35 to 0.50 often show the same fruit as well. There are too few series for a split by series. The limits of the detector stay as they are, because changing them for one dataset would be tuning. F therefore tests the two findings for near copies that a detector finds; it does not measure the gain from all images of one scene.

**S.** The 12,335 files come from 3,200 photographs, about four files for each. Of the 2,665 clusters, 2,236 hold exactly four images, so the clusters follow the photographs closely. Pairs with a score of 0.35 to 0.50 often show similar or the same fruits in another position; these stay separate.

## 4. Splits and training

Exactly as in the main experiment (`dg37_stage_cd_split.py`, `dg37_stage_cd.py`), for each dataset on its own: byte-identical files removed, ten random 80:20 splits within every group (five parts, two repetitions), two thirds of the related test clusters divided into two halves T and X, two training sets with equal numbers of images and clusters per group, one scored image per cluster, control images without any relative in training. Hash of the splits: `7d69baf466c68253`.

Networks: ResNet18 and ConvNeXt-Tiny, pretrained on ImageNet-1K, trained in full with the new recipe (15 epochs, batches of 32, AdamW, 10⁻³ and 10⁻⁴, augmentation, warm-up and cosine, last epoch). Seed 3000 + number of the split. No setting is tuned. 10 splits × 2 datasets × 2 networks × 2 training sets = **80 runs**.

Range over the ten splits:

| | F | S |
|---|---|---|
| Images in each training set | 12,169 to 12,356 | 7,954 to 8,061 |
| Images in the test part | 3,685 to 3,695 | 2,461 to 2,475 |
| Test images with a certain relative in the other 80% | 66% to 67% | 98% to 99% |
| Scored, relatives in training set 1 (T) | 432 to 447 | 521 to 535 |
| Scored, relatives in training set 2 (X) | 432 to 447 | 520 to 535 |
| Scored, control images | 764 to 820 | 6 to 20 |
| Share of the scored related images with a hash match in the training set that holds their relatives | 93% | 28% |

## 5. Main numbers

All are means over the two networks, computed from the same pairs of models.

- **Gain:** Δ in Macro-F1 and in accuracy, on the same scored images.
- **Deletion on F:** all images with a relative in training are deleted, as on the random splits of the paper. D is the drop in accuracy. The main number is **D − Δ**.
- **Deletion on S:** hardly any image would be left if all related images were deleted. A study would search with a tool it has, so the images with a perceptual hash match in training are deleted (pHash at most 5 bits, dHash at most 8 bits, eight orientations: the limits of the hash experiment). The main number is again **D − Δ** in accuracy.

Hypotheses, each tested two-sided at the 5% level, in this order within each dataset; if the first fails, the second is only described:

- **W1:** the gain in Macro-F1 differs from 0.
- **W2:** D − Δ differs from 0.

Expected directions, from the earlier results: W1 positive in both; W2 positive on F (the images without relatives are harder) and negative on S (the images that stay still have relatives).

**Intervals:** 10,000 bootstrap samples of clusters and splits; the corrected *t* interval of Nadeau and Bengio is always given. Whether a hypothesis holds is decided by the bootstrap interval. If the *t* interval contains 0, the text must say that the result is not certain.

**Second interval for F:** photographs of one series are not independent (Section 3). For the gain in accuracy, D and D − Δ on F, an interval is also given that draws whole capture series instead of clusters (`series` in `analysis_stage_W.py`; files without a time are grouped by their running number). If it contains 0 where the main interval does not, the text must say so.

**Tried with simulated predictions** on exactly these splits, 48 times for each case. The share of trials in which the 95% bootstrap interval excludes 0 (corrected *t* interval in parentheses):

| Dataset | Error rate | Extra errors on control images | Errors removed by relatives | Gain | D − Δ |
|---|---|---|---|---|---|
| F | 2% | 0 points | 0% | 0% (0%) | 0% (0%) |
| F | 2% | 0 points | 50% | 100% (100%) | 2% (0%) |
| F | 2% | 3 points | 50% | 100% (100%) | 94% (88%) |
| F | 5% | 5 points | 80% | 100% (100%) | 98% (92%) |
| S | 2% | 0 points | 0% | 0% (0%) | 0% (0%) |
| S | 2% | 0 points | 50% | 100% (100%) | 100% (100%) |
| S | 2% | 3 points | 50% | 100% (100%) | 100% (100%) |
| S | 5% | 5 points | 80% | 100% (100%) | 100% (100%) |

## 6. Secondary numbers agreed in advance

Each network alone; share of errors removed on related images; the two terms of equation (4), that is w, d, r and the gain left on the images that stay; deletion by hash on F; the difference between the two training sets on control images, which should be near 0; the number of splits in which D exceeds Δ.

The 80 runs should take about four hours on two T4 graphics cards.

Every other calculation is exploratory and must be marked as such.

## 7. Rules during the runs

- All 80 runs are made. If a session ends early, the next one continues. No run is dropped or repeated because of its score.
- The training program does not print scores.
- If not all runs can be made, the complete splits are used and their number is stated.

## 8. What will be written for each result

| Result | Text in the paper |
|---|---|
| In any case | Report both datasets, both hypotheses and both networks, in the section on deletion and in the abstract |
| In any case, for F | Say that most images of F, control images included, have a photograph of the same class taken within ten seconds in training, so that F shows the gain of near copies only |
| W2 holds on F and S | "The misjudgement was found again on two datasets that share no image with A, B and C", with the direction on each |
| W2 holds on one of them | Say on which one it holds and on which not, in the abstract as well |
| W2 holds, but in the direction opposite to the expected one | Say so, and drop any general statement about the direction on random splits |
| W2 fails on both | Say in the abstract that the misjudgement was not found on independent data, and limit the conclusion to datasets A, B and C |
| W1 fails on a dataset | "No gain was seen", with the interval; do not write that duplicates are harmless |
| The control images differ clearly between the training sets | Report it |
