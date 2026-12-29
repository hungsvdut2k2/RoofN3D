# Experiment 2: three ideas for thin lines, tested small

Written on 29 December 2026, before any of these runs was scored.

**Question.** In the best model so far, about 45 % of the dev roofs melt together with a neighbour because
the thin line between them was missed. Which of three ideas deserves a full training?

| Name | What changes | Why it could help |
|---|---|---|
| `cldice` | An extra loss (clDice, Shit et al. 2021) compares the *middle* of the lines | A gap in a line costs much, a line that is a pixel too thin costs little |
| `distance` | An extra output: how far is this pixel from the nearest roof edge (up to 2.4 m)? | Even where a line is faint, the roof should get "shallower" towards it |
| `embedding` | An extra output: 8 numbers per pixel, alike within a roof and different for touching roofs (after De Brabandere et al. 2017) | Two roofs can be told apart without seeing a line |

## Setup: every run is the same except for one thing

- **Data:** a fixed quarter of the training patches (every second row and column of each region). The dev
  region is used for scoring. The test tile is not used.
- **Model:** as in the best run: EfficientNet-B3 with ImageNet weights, enlarged 2 times, with the height branch.
- **Length:** 16 epochs of the quarter (about 4 epochs of all data), with a 10 times smaller learning rate after epoch 12.
  The *last* epoch is scored, so no run can profit from picking a lucky epoch.
- **Score:** "honest" F1 with faint-line splitting, 1 view: settings are chosen on one half of the dev region and
  scored on the other half. It is the mean for roof planes and building sections.
- `distance` and `embedding` can also split roofs in their own way (`own`). That is reported, but the
  decision uses the score that is the same for all (`shared`).
- The weight of each extra loss is set from its size, not from scores: `scripts/overfit.py --idea <name>`, 80 steps on
  8 crops, with first guesses .5, 2 and .1. They added 4 to 12 %, 11 to 17 % and 7 to 11 % to the main loss. The weights
  are now 1, 3 and .2, so that each idea adds roughly 10 to 30 %.

| Runs | Purpose |
|---|---|
| `control-42`, `control-7`, `control-1` | The same training with three seeds. Their spread is the noise |
| `random-42` | Random start instead of ImageNet weights. We already know this is worse (.150 against .174 in full runs) |
| `cldice-42`, `distance-42`, `embedding-42` | One idea each |

Command: `scripts/colab.sh job ideas scripts/compare_ideas.py --out ../runs/ideas <names>`

**Two kinds of machine** (added at 06:54 on 29 December, before any run was scored): some runs go to Kaggle
(`scripts/kaggle_run.py`), to finish sooner. Both have T4 GPUs, but the installed software can differ. So
`control-42` runs on both. Its Kaggle copy, `control-42-kaggle`, counts as a fourth control in the rule below: if the
machine changes the score, the spread grows and an idea has to gain more to pass.

## Rule for judging, fixed beforehand

*Spread* = highest minus lowest control.

1. **Can the test see a real gain?** `random-42` must be below the lowest control by at least the spread. If not,
   the test is too noisy and says nothing about the ideas.
2. **An idea passes** if it is above the highest control *and* above the mean of the controls by at least the spread.
3. **Repeat:** the best one or two passing ideas run again with seed 7. An idea is **confirmed** if it also beats
   `control-7` and its mean over both seeds is above the mean of the controls by at least the spread.
4. If no idea passes, the best one is repeated only if it is above the mean of the controls. The conclusion is then
   "no gain visible at this size", not "the idea does not work".

A short test on a quarter of the data can miss gains that need long training. A full training is a separate decision.

## Results

**The edge-distance output is confirmed: .188 on average over two seeds, against .164 without it (+.024, about 14 %).**
clDice and the embedding did not pass. All scores are honest F1 on the dev region, 1 view.

| Run | Machine | `shared` | Planes | Sections | `own` |
|---|---|---|---|---|---|
| `control-42` | Colab | .165 | .155 | .174 | |
| `control-42-kaggle` | Kaggle | .170 | .163 | .176 | |
| `control-7` | Kaggle | .159 | .149 | .168 | |
| `control-1` | Kaggle | .163 | .159 | .168 | |
| `random-42` | Kaggle | .054 | .054 | .055 | |
| `cldice-42` | Colab | .163 | .149 | .176 | |
| `embedding-42` | Kaggle | .131 | .120 | .143 | .054 |
| **`distance-42-kaggle`** | Kaggle | **.194** | .182 | .206 | .192 |
| **`distance-7`** | Colab | **.181** | .174 | .188 | .190 |

The controls have a mean of .1640 and a spread of .0109 (.1586 to .1695). Applying the rule:

1. **Can the test see a real gain?** Yes: `random-42` is .104 below the lowest control.
2. **Which ideas pass?** An idea needs at least .1749. Only `distance` (.1942) does. `cldice` (.1626) is just below the mean of
   the controls and `embedding` (.1312) is well below the lowest one.
3. **Repeat:** `distance-7` (.1811) beats `control-7` (.1586), and the mean over both seeds (.1877) is .0237 above the
   mean of the controls, about twice the spread. **Confirmed.**

What this does not show:

- That the gain survives a full training. These runs saw a quarter of the data for 16 short epochs.
- That clDice and the embedding cannot work. Each had one seed, one weight and one length.
- Which splitting is better for `distance`: `own` is lower with seed 42 (.192 against .194) and higher with seed 7 (.190 against .181).
- Why it helps. Whether fewer neighbouring roofs melt together was not measured.

Departures from the plan, none of which changes a score that was counted:

- The first Colab queue was stopped after `cldice-42`, because Kaggle was already doing the rest. A partial copy of
  `distance-42` from Colab (about 5 epochs, never scored) is not counted. In Weights & Biases it is marked as stopped.
- `distance-7` was started before all controls were scored, to save time. The rule then asked for this run anyway.
