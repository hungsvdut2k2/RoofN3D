# Experiment 4: Mask2Former on a quarter of the data

Written on 29 December 2026, before any run was started.

**Question.** Our networks draw lines between roofs, and then the roofs are split along the lines. Their main error is that neighbours are
merged where a line is missing. Mask2Former (Cheng et al. 2022) has no lines: it answers with a list of masks, one per roof. Is it
good enough on a small set to be worth a full training?

## Setup

| Run | What it is | Epochs |
|---|---|---|
| `mask2former-42` | Mask2Former, the same images as the short runs of [experiment 2](exp02-ideas.md) | 16 |
| `long-control-42` | The U-Net control of experiment 2, trained 3 times as long | 48 |
| `long-mask2former-42` | Mask2Former, trained 3 times as long | 48 |

The 16-epoch controls exist already: honest F1 .159 to .170 in four runs, mean .164.

- **Why two lengths?** Mask2Former usually needs more training than a U-Net. One short run could not tell "worse" from "not finished".
- **The same for all:** a fixed quarter of the training patches, enlarged 2 times, random rotation, batch 8, a 10 times smaller learning rate
  for the last quarter of the epochs. The *last* epoch is scored on the dev region, 1 view. The test tile is not used.
- **Mask2Former:** Swin-T encoder, weights from COCO (photos with 80 kinds of objects). One network finds planes and sections.
  It has 300 queries, so it can find at most 300 roofs in a crop. The height map enters in the first layer. Learning rate 1e-4 (encoder 1e-5), weight decay
  .05 and clipping .01 as in the paper.
- **Not the same:** the encoder and its starting weights differ too. The runs compare two complete methods, not only "lines or masks".

**From masks to scores.** The dev region is cut into crops that overlap by half. All masks are painted into one map: whole roofs before those
cut by the side of a crop, then by score. A pixel belongs to at most one roof, as for the U-Net, because many overlapping guesses would raise the
recall for free. After that the scoring is the same code. "Honest" also means the same: the two settings (lowest score, share of a mask
that must be free; 15 combinations, the U-Net has 24) are chosen on one half of the region and scored on the other.

Command: `python scripts/compare_ideas.py mask2former-42 long-control-42 long-mask2former-42`

## Rule for judging, fixed beforehand

The score is honest F1, the mean of planes and sections. The spread of the four short controls, .011, stands for chance. Gap = Mask2Former minus control
of the same length (for 16 epochs the control mean, .164).

1. The gap after 48 epochs is +.011 or more: **promising.** Both long runs are repeated with seed 7. If the gap is again +.011 or more, a full
   training is worth it.
2. The gap after 48 epochs is below +.011, but at least .011 better than after 16 epochs: **not finished.** Mask2Former is catching up, and this
   experiment cannot say where it ends.
3. Otherwise: **no full training in this form.** This would not show that the method cannot work, only that nothing speaks for it at this size.

## Checks before the runs

`python scripts/check_masks.py`. Pass when: no training crop has more roofs than queries; perfect answers score far above our best model (.236);
at least 95 % of the roofs of 8 memorised crops are found.

### What the checks said (29 December, before any training run)

| Check | Result | Passed? |
|---|---|---|
| Roofs per training crop (878 crops) | median 39, at most 189; the limit is 300 | yes |
| Perfect answers, F1 | planes .985, sections .939 | yes |
| Roofs found in 8 memorised crops | 91.3 % after 400 steps, 92.4 % after 1000 | **no**, 95 % was asked |

The last check was extended after it failed, to show which roofs are missed. "Limit" is the share that would be found if the true mask itself
were drawn on the network's grid, which has one cell per 4 x 4 enlarged (2 x 2 original) pixels.

| Size of the roof in original pixels | Roofs | Found | Limit |
|---|---|---|---|
| below 16 | 28 | 50 % | 21 % |
| 16 to 64 | 39 | 74 % | 67 % |
| 64 to 256 | 106 | 98 % | 96 % |
| 256 and more | 170 | 100 % | 100 % |

So nearly all misses are tiny roofs, which the coarse grid can hardly draw. No sign of an error in the code was found, and 95 % was out of reach
because of the grid. **We start the runs although this check did not pass.** The rule for judging stays as it was. The weakness is real, and it counts
against Mask2Former in the scores.

## Results

**The comparison is not finished**, so the rule above has not been applied. Finished: `mask2former-42` (16 epochs). `long-control-42` was paused at
epoch 10 of 48, and `long-mask2former-42` has not started.

### 16 epochs on a quarter of the data, dev region, last epoch, 1 view

| | Honest F1 | AP | AP50 | AP75 | AR |
|---|---|---|---|---|---|
| Planes | .1850 | .1534 | .3493 | .1308 | .2491 |
| Sections | .2211 | .1923 | .3794 | .1856 | .2694 |
| Mean | **.2030** | | | | |

The mean of the four U-Net controls of the same length is .164, so the gap is +.039. AP and AR use the setting that is best on the whole dev region
(lowest score .05, free share .5), so they are slightly optimistic; honest F1 is not. This is one seed.

This run was not scored after every epoch. Only its training loss exists: 42.0 (epoch 1), 32.4 (5), 30.9 (10), 29.9 (16).

### Full training started before the rule was met

After this result we started one training on all patches (`all-mask2former-42`, 16 epochs) without waiting for the 48-epoch runs. This is a
departure from the rule. This run is scored on the dev region after every epoch. No final result yet.
The first machine (an L4) ended after epoch 3 and is not continued. The training that counts runs from epoch 1 on a T4 of Kaggle, as the job
`roof3d-full-mask2former`. It uses 16-bit floats and 2 x 4 crops per step instead of 8, so its loss is divided by the roofs in 4 crops, and its
numbers can differ a little from an L4 run.

Command: `python scripts/kaggle_run.py full-mask2former "all-mask2former-42 '--extra=--batch-size 4 --grad-accum-steps 2'"`

**To continue this work:** when the job has ended, `uvx kaggle kernels output <user>/roof3d-full-mask2former -p runs/kaggle/full-mask2former` gets the
model (`last.pt`), the scores of every epoch (`log.jsonl`) and the final scores (`metrics.json`). The job is private, so its owner must share it.
Still to do: compare the final honest F1 with the U-Net trained on all data (.229 and .234), then finish the two 48-epoch runs and apply the rule.
