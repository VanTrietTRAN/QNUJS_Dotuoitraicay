# DG37, stage A: plan for a review of 300 image pairs by eye, fixed before anyone saw the images

*English translation, made after the runs. The original text, in Vietnamese, is the one whose hash `c83f81c2015c384b` is stored with the runs; it is kept in the repository `NNA11111111/DG37_Dotuoitraicay` (commit 98d3482). File names are given as they are in this repository.*

Written on 25 December 2026, after all training results were known and **before** anyone had looked at any pair.

From the moment the first viewer starts, **this file and the list of pairs are not changed**. The review page and the result files record the hash of this file (first 16 characters of the SHA-256).

## 1. Questions

1. Of the scored images for which the computer says "there is a near-duplicate in the leaky training set", how many percent are right?
2. How many images related to the scored images are left in the clean training set?
3. Do pairs just outside the hash threshold show the same image?
4. Are pairs that link a fresh and a rotten image one image with two labels, or wrong links?

## 2. The pairs

Taken from the data of the experiment with random splits (33,981 images, package `bd1ea6036a60c50c`). Chosen at random with a script, seed 371.

| Group | Pairs | Source |
|---|---|---|
| L. Related | 110 | Distinct images that were scored at the level "near-duplicate only" and have a directly linked image in the leaky training set. The pair consists of this image and the leaky training image with the smallest sum of pHash and dHash distances, in the first split in which the image was scored |
| S. Missed | 100 | All distinct images that were scored, paired with the most similar image by DINOv2 in the **clean** training set, in the first split in which the image was scored. Four levels of similarity: from 0.98 (30 pairs), 0.95–0.98 (35), 0.90–0.95 (25), below 0.90 (10) |
| N. Outside the threshold | 40 | Pairs with a pHash distance of exactly 6 and a dHash distance of at most 8 that lie in two different clusters. At most one image pair for every pair of clusters |
| H. Two labels | 30 | Pairs linked by hashes, same kind of produce, one fresh and one rotten image. At most one pair per cluster |
| K. Check of the viewer | 20 | 10 pairs that certainly show the same image (an original of dataset A and its rotated or shifted version, known from the file name); 10 pairs that are certainly different (same kind of produce, same label, one image from dataset A and one from dataset C, chosen at random) |

## 3. What the viewer answers

One of four answers for each pair:

1. **Same image:** the same shot, possibly rotated, flipped, cropped, shifted, resized, with changed brightness or added noise.
2. **Same item, other image:** the same item or group of items in the same place, but another shot.
3. **Different:** another item.
4. **Not sure.**

The page does not tell to which group a pair belongs, nor the file names, labels or similarity. Every viewer has a different random order. There should be two viewers who do not talk before both have finished. Viewers do not open the key file before they have finished.

## 4. Calculation

- **Groups L, N, H:** share of "same image" and share of "same image or same item", with 95% Wilson intervals.
- **Group S:** the share for every level of similarity, then a sum weighted by the actual number of images at each level. The 95% interval comes from 10,000 simulations, one Beta distribution (yes + 0.5; no + 0.5) per level.
- **"Not sure"** counts as "no". The number with "not sure" counted as "yes" is reported as well.
- **Group K:** a viewer must be right in at least 18 of 20. Below that the result is still reported, but the paper must say so clearly.
- **Two viewers:** report the share of agreement and kappa over the four answers. Pairs with different answers are looked at again together and one answer is agreed; the main numbers use the agreed answers and are given with the numbers of each viewer. With only one viewer, the text says that it was one person.

## 5. What will be written for each result

| Result | Text in the paper |
|---|---|
| In any case | Report the numbers of all four groups and replace the sentence "not reviewed by eye" |
| Many wrong pairs in group L | Say that the gain on related images is diluted, because some of them have no real version in training |
| Many missed pairs in group S | Say that the clean training set still leaks, so the true gain is probably larger than the measured one |
| Group S close to 0 | Say that no substantial remainder was seen among the most similar images. Do not say "the training set is completely clean", because only one most similar image was looked at |
| Group H mostly "different" | Say that clusters with mixed labels come from wrong links |
| Group H mostly "same image" | Say that the datasets contain images with two labels |

The clustering is not changed and no training is repeated only because of this result. That would need a new plan.
