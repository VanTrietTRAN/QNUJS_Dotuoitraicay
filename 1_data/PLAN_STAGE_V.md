# Plan for stage V: a vision transformer trained in full on the 24-class task

*English translation, made after the runs. The original text, in Vietnamese, is the one whose hash `d36dc904028169f3` is stored with the runs; it is kept in the repository `NNA11111111/DG37_Dotuoitraicay` (commit 98d3482). File names are given as they are in this repository.*

Written on 29 December 2026, **before notebook 12 was run**, when all results of the earlier stages were known. This stage answers a point raised in two of three reviews of draft v16: the second experiment had only convolutional networks.

Data: package `bd1ea6036a60c50c` (33,981 images). The splits, training sets, scored images and weights are unchanged from stage C+D (`1_data/stage_cd/`, hash `5758812ea28d52e7`). Nothing is split again and no scored image is chosen again.

## 1. Question

Do relatives raise the score of a vision transformer trained in full, as they do for the convolutional networks?

## 2. Training runs

- **Network:** DeiT-S/16, that is ViT-S/16 (22 million parameters), supervised weights from ImageNet-1K without distillation (`deit_small_patch16_224-cd65a155.pth`). It was chosen because its size is close to that of ConvNeXt-Tiny and because it is also pretrained on ImageNet-1K only, so that the architecture is the main difference. ViT-B/16 and Swin-Tiny are too slow for the GPU hours that are left.
- **Recipe:** exactly the new recipe of stage C+D, calling the same functions: images of 224 × 224, 24 classes, 15 epochs, batch 32, AdamW, learning rate 10⁻³ for the last layer and 10⁻⁴ for the body, weight decay 10⁻⁴, augmentation, warm-up in the first epoch and cosine decrease, class weights by frequency, always the last epoch. No hyperparameter search.
- **Seed:** 3000 + number of the split, as in stage C+D.
- **Runs:** two per split (training sets 1 and 2), one split after the other from split 0 to 9.

## 3. When to stop

Only about 2 GPU hours are left, so ten splits may not be possible.

- The notebook stops by the **clock**, not by the scores: a split is started only if there is enough time for both of its runs.
- The analysis uses every split with both runs. No split is dropped because its score looks odd.
- If the session is cut off by a machine error, it may be continued. After the analysis **no further** split is run.
- The first five splits (0 to 4) form one complete 5-fold split, so every image is in the test part exactly once.

## 4. Calculation

- **Main number of this stage:** the gain in Macro-F1 of DeiT-S/16 over all test clusters (22 classes), computed as in stage C+D, on the splits that are complete. The 95% interval comes from 10,000 resamples of clusters and splits. The corrected *t* interval is always given.
- In addition: the score with and without relatives; the gain on the related images; the share of errors removed; the gain after merging to fresh/rotten; the difference between the two training sets on the control images.
- **Comparison with other networks:** the gains of ResNet18, ConvNeXt-Tiny and MobileNetV2 are computed again on **exactly these splits**, and the differences are taken split by split, with the corrected *t* interval. Description only, not a hypothesis.
- Ranking: the number of splits in which DeiT-S/16 is better than ConvNeXt-Tiny and ResNet18, with and without relatives.

## 5. What will be written for each result

| Result | Text in the paper |
|---|---|
| In any case | State the number of complete splits and the reason (GPU hours). State clearly that this stage was made after other results were known. The main number of the second experiment remains the mean of ResNet18 and ConvNeXt-Tiny; DeiT-S/16 is not mixed into it |
| At least 5 splits, the 95% interval and the *t* interval both above 0 | "Relatives also raise the score of a vision transformer trained in full", mentioned in the abstract or in the conclusion |
| At least 5 splits, the 95% interval above 0 but the *t* interval contains 0 | The same, with "not certain" added |
| At least 5 splits, the 95% interval contains 0 | "No effect was seen in a vision transformer", mentioned in the abstract, and the conclusion speaks only of convolutional networks |
| 3 or 4 splits | Report the number of every split and the *t* interval, call it a preliminary result, do not mention it in the abstract |
| Fewer than 3 splits | Only recorded in the code repository. Keep the sentence in the limitations that no vision transformer was trained in full |
| The gain is quite different from that of the convolutional networks | Say by how much it is larger or smaller on the same splits. Do not present an explanation of the cause as a result |
| The score of DeiT-S/16 is lower than that of the convolutional networks | Say so plainly, and mention that the recipe was not tuned for this network |

DeiT-S/16 is pretrained on ImageNet-1K only. Whatever the result, the paper must still say that no large network and no network pretrained on more data was tried.

Every other calculation is exploratory and must be marked as such.
