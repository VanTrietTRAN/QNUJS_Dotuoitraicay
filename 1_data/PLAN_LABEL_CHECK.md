# DG37: second look at the labels of images that are always misclassified

*English translation, made after the runs. The original text, in Vietnamese, is the one whose hash `6df1858aef6e8233` is stored with the runs; it is kept in the repository `NNA11111111/DG37_Dotuoitraicay` (commit 98d3482). File names are given as they are in this repository.*

Written on 29 December 2026, after comments by the mentor on the same day. At that time all training results **were known** and **nobody** had looked at the images. From the moment a viewer starts, this file and `label_check_list.csv` are not edited.

## Question

In experiment 2 there are 83 images (94 scored cases) that all four 24-class models misclassify when the training set has no relatives of the image. Without them the gain is 1.20 instead of 1.72 points. How many of these images have a wrong original label?

## Viewing

- 123 images: the 83 above, mixed with 40 control images with the same composition of labels, drawn at random from the images that all four models classify correctly. The page does not tell which image belongs to which group and shows no original label, file name or prediction.
- Two viewers work separately, with different orders of the images. For every image they answer two questions: the kind of produce, and fresh or rotten. Both questions have the option "not sure". Every image is shown for at least 3 seconds before an answer can be chosen.
- Anyone who has read the appendix of the comments of 29 December 2026 or `label_check_key.csv` has seen the labels, and this must be recorded.

## Reading of the results, fixed before the viewing

1. **A viewer passes** with the right choice of fresh/rotten for at least 34 of the 40 control images. A viewer who does not pass is still reported, but the answers are not used for conclusions.
2. **Original label wrong:** both viewers choose the same definite answer, different from the original label, for fresh/rotten or for the kind of produce. The two parts are counted separately.
3. **Original label right:** both viewers choose the original label in both parts.
4. Everything else is **unclear**.
5. Report the agreement of the two viewers (share of equal answers and kappa) for fresh/rotten, over all 123 images.
6. Compute the gain of the two 24-class networks again in two ways: without the images with wrong labels; and with their labels corrected and the images scored again. Say clearly that these analyses were added later.

## Text in the paper

- Whatever the result, report: the number of wrong labels, the number of unclear ones, the agreement, and the two numbers of item 6.
- Only always misclassified images and 40 control images are looked at, so nothing is inferred about the share of wrong labels in the whole datasets.
- If only one viewer passes, say that it was one person and call the labels "suspected to be wrong".
