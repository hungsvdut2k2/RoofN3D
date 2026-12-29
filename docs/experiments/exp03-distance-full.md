# Experiment 3: a full training with the edge-distance output

Written on 29 December 2026, before the runs were started.

**Question.** In short runs on a quarter of the data, the extra output "how far is this pixel from the nearest roof
edge?" raised the honest F1 on the dev region from .164 to .188 ([experiment 2](exp02-ideas.md)). Is the gain still there after a full training?

## Setup: two runs that differ in one thing

| Run | What it is |
|---|---|
| `full-control-42` | The best network so far, without the new output |
| `full-distance-42` | The same with the edge-distance output and its loss, weight 3 as in experiment 2 |

- **Data:** all training patches. The dev region is used for scoring. The test tile is not used.
- **Both:** EfficientNet-B3 with ImageNet weights, enlarged 2 times, height branch, seed 42, 35 epochs, with a 10 times smaller learning
  rate after epoch 29. The *last* epoch is scored.
- **Why a new control?** The best model so far (`zoom2-height`, honest F1 .236) also had 35 epochs, but in stages: 13 without
  enlarging, 8 without the height branch, a learning rate that went down and up again. The new runs do everything from the start. So a
  difference to .236 could come from the training plan. A difference to the new control cannot.
- **Machine:** one Kaggle session with two T4 GPUs, one run on each, at the same time.

Command: `python scripts/kaggle_run.py full-42 "full-control-42" "full-distance-42"`

## Rule for judging, fixed beforehand

The score is honest F1 with faint-line splitting (`shared`), 1 view, the mean of planes and sections, as in experiment 2.
How much full runs differ by chance is not known. The best estimate is the spread of the four short controls, .011.

1. `full-distance-42` is .011 or more above `full-control-42`: **the gain survives a full training, seen with one seed.** Before it is
   claimed in a paper, both runs are repeated with another seed.
2. The difference is between 0 and .011: **unclear**, it could be chance.
3. It is not above the control: **no gain in a full training.**

`full-distance-42` becomes the new best model only if case 1 holds and it is also above .236. The idea's own way of splitting roofs (`own`) is
reported, but does not decide.

## Results

Finished on 29 December 2026 after about 5 hours. Both runs did all 35 epochs. Dev region, last epoch, 1 view:

| Run | Honest F1 (`shared`) | Planes | Sections | Own splitting (`own`) |
|---|---|---|---|---|
| `full-control-42` | .2287 | .2182 | .2392 | |
| `full-distance-42` | **.2335** | .2242 | .2427 | .2227 |
| Difference | +.0048 | +.0061 | +.0035 | |

**By the rule this is case 2: unclear.** The gain is less than half of the .011 that chance could explain. It is also five times smaller
than in the short runs (+.0237).

**There is no new best model.** Both runs are below `zoom2-height` (.236), which was trained in stages. With one seed, that does not show that
training in stages is better.

What else was seen:

- The plain F1 during training (lines thickened by 6 pixels, not used for judging) was higher with the idea in each of the last five epochs, by .004 to .008. These
  epochs belong to the same two runs, so they are not independent evidence.
- Splitting roofs by the idea's own edge map was worse than faint-line splitting, as the table shows.

A possible reason, not tested: the extra output helps most when there is little data or time, and the full training learns the
same thing without it. Only more seeds can tell a gain of about .005 from chance.
