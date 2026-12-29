# DG37, stage C+D: plan fixed before training

*English translation, made after the runs. The original text, in Vietnamese, is the one whose hash `3dc0741344d72c89` is stored with the runs; it is kept in the repository `NNA11111111/DG37_Dotuoitraicay` (commit 98d3482). File names are given as they are in this repository.*

Written on 25 December 2026. At that time all earlier results **were known**: the first 24 runs, the 190 runs of stage 1 (main gain 0.64 points) and stage E. **No** run of this stage had been trained. The new way of splitting was adjusted only by counts of images and clusters, not by any score.

From the moment notebook 7 runs on Kaggle, **this file, `dg37_stage_cd.py` and the files in `stage_cd/` are not edited**. Their hashes are written into every run.

## 1. Questions

1. When the task is harder (24 classes) and the network is trained in full in the usual way, how much do duplicate images raise Macro-F1?
2. Does this differ from the 2-class task?
3. Do image augmentation and a learning rate schedule change it?

## 2. Data and new clusters

33,981 images of package `bd1ea6036a60c50c`, byte-identical images already removed. New clusters from stage E are used, **not the old hash clusters**, because stage E showed that most pairs linked only by hashes were not confirmed.

- **Certainly related:** same file-name group, or two name groups with one pair that scores at least **0.8** within the same kind of produce. One step only.
- **Cluster (possibly related):** transitive linking of all name groups with a pair that scores at least **0.5** within the same kind of produce. This gives 8,331 clusters, the largest with 1,147 images.

These two thresholds were chosen after the results of stage E had been seen. The low threshold is used to clean the training set, the high one to call an image "duplicated". The detector may still miss some, so the training set is not called "completely clean".

## 3. Split

Random 5-fold split within every group (kind of produce, label), repeated twice, which gives **10 split pairs**. In each pair:

- **Eligible clusters:** only one kind of produce and one label, at least one test image, and at least one test image with a certainly related image in the random training set.
- Clusters that hold more than 5% of the training images of their group are not chosen. 2/3 of the remaining clusters are chosen at random, sorted by size, paired, and a coin is tossed to separate each pair into two halves **T** and **X**.
- **Training set 1** keeps the images of half T and drops half X. **Training set 2** does the opposite. The two sets have exactly the same number of images and of clusters in every group (22,455 to 22,649 images).

**Scored images**, one per cluster, chosen by its hash:

- **Related** (T and X, about 1,250 images per split pair): for every image there is one model that has learned an image related to it and one that has not.
- **Control** (about 1,000 images): clusters that lie entirely in the test part; neither training set has an image of the same cluster.

Unlike stage 1, **both directions** are used from the start, so a common offset between the two training sets cancels out. Hash of the split: `5758812ea28d52e7`.

## 4. Four configurations, all networks trained in full (80 runs)

| Name | Network | Classes | Recipe |
|---|---|---|---|
| `r18_2_plain` | ResNet18 | 2 | Old, exactly as in stage 1: no augmentation, constant learning rate |
| `r18_2_aug` | ResNet18 | 2 | New |
| `r18_24_aug` | ResNet18 | 24 (12 kinds of produce × fresh/rotten) | New |
| `cnx_24_aug` | ConvNeXt-Tiny | 24 | New |

Each row changes one thing compared with the row above. `r18_2_plain` is the link to the earlier experiment, because the clusters and the split have changed.

**The new recipe** has two parts that go together: (a) image augmentation: crop of 50–100% of the area, aspect ratio 3/4 to 4/3, rotation up to 30°, horizontal flip with 50%, brightness, contrast and saturation ±20%; (b) schedule: warm-up in the first epoch, then a cosine decrease to 0.

The rest is as in stage 1: AdamW, 15 epochs, batches of 32 images, learning rate 10⁻³ for the last layer and 10⁻⁴ for the body, weight decay 10⁻⁴, class weights by frequency, ImageNet weights, always the last epoch. No hyperparameter search. One seed per split pair, shared by the two training sets.

## 5. Main numbers

For every configuration and split pair, Macro-F1 is computed twice on **the same images**:

- **Seen:** related images are scored by the model that has learned an image related to them.
- **Unseen:** related images are scored by the other model.

In both cases the control images take the mean of the two models, so this part is identical. Related images are weighted (about 1.5) so that they represent all eligible clusters of their group.

**Gain** = "seen" minus "unseen", mean over 10 split pairs.

With 24 classes, F1 is averaged over **22 classes**. The two classes of bitter gourd are still learned but have no scored image, because all of its 25 clusters exceed 5%.

Three hypotheses are tested in order at the two-sided 5% level. If one fails, the following ones are only described:

- **H1:** the mean gain of `r18_24_aug` and `cnx_24_aug` differs from 0.
- **H2:** the gain of `r18_24_aug` differs from that of `r18_2_aug` (24 classes against 2 classes).
- **H3:** the gain of `r18_2_aug` differs from that of `r18_2_plain` (new against old recipe).

**95% interval:** 10,000 resamples of both the clusters and the split pairs; clusters are drawn jointly for all pairs. A *t* interval with the Nadeau–Bengio correction is always given, computed with the actual test/training ratio (about 0.30). Whether a hypothesis "holds" is decided by the resampling. If the *t* interval still contains 0, **the text must say that the result is not certain**.

**Tried with simulated predictions** on exactly this split, 48 times for each case, for H1:

| Effect built in | Resampling: interval excludes 0 | *t* interval: excludes 0 |
|---|---|---|
| None | 0% | 0% |
| 15% of the errors removed (about 0.4 points) | 54% | 19% |
| 40% of the errors removed (about 1.1 points) | 100% | 100% |

So if the effect is small, this experiment may miss it.

## 6. Secondary numbers agreed in advance

- The gain on the related images alone; the share of errors removed on the related images.
- The gain of each direction (T, X); the difference between training sets 1 and 2 on the control images, which should be around 0.
- From the 24-class networks, merge to fresh/rotten and compute the 2-class Macro-F1.
- `cnx_24_aug` minus `r18_24_aug`.
- Robustness: without images that still have a suspicious hash pair in training; with only the related images linked by file name.
- The usual report score (all test images) against the "unseen" score, and the score after related images are deleted from the test part. Description only.

Every other calculation is exploratory and must be marked as such.

## 7. Rules during the runs

- Complete all 80 runs. If the hours run out, continue in the next session; do not stop early because of a result.
- Do not drop a run because its score looks odd. Repeat a run only after a machine error.
- If not all runs can be made, use the split pairs that are complete and state how many remain.

## 8. What will be written for each result

| Result | Text in the paper |
|---|---|
| In any case | Report all four configurations and all three hypotheses. The main number of the paper remains 0.64 as in the earlier plan; this stage is an additional experiment with its own plan, made after the earlier results were known |
| H1 holds | Duplicate images also raise the score on the 24-class task, with networks trained in full |
| H1 fails | No effect was seen on the 24-class task; report the confidence interval; do not say "no harm". Mention it in the abstract |
| H2 holds, 24 classes larger | The harder the task, the more the score is inflated. Remind the reader that Macro-F1 for 2 and for 24 classes are two different measures |
| H2 holds, 24 classes smaller | Say exactly that, and drop the opposite conjecture in Section 3.7 |
| H2 fails | No clear difference was seen; drop or change the conjecture in Section 3.7 |
| H3 holds | Say whether the new recipe makes the gain larger or smaller; the parts due to augmentation and to the schedule cannot be separated |
| H3 fails | The recipe was not seen to change the gain |
| `r18_2_plain` differs from the 0.75 of stage 1 | Say clearly that the clusters, the split and the scoring have changed, so the two numbers cannot be compared directly |
| The control group clearly differs from 0 | Report it |
