# Experiment 01: baseline

**Status:** the run `baseline-f1` was stopped by hand after epoch 26 of 150 because the score no longer
improved. Best: epoch 13, dev_F1 .1503. See [why it stopped improving](#why-baseline-f1-stopped-improving).
The final model was scored on the test tile once, on 29 December 2026: see "Final test score". `baseline-f1` replaced `baseline`, which was stopped after epoch 17
because it chose its best epoch by the loss instead of by the scores we report.

## What it reproduces

The best published result we found on Roof3D: *PLANES4LOD2* (Schuegraf et al., ISPRS Journal 211, 2024),
model "DepthAtt-EfficientUnetB3-Topo". No code was released, so this is our implementation from the
paper, using open-source parts (`segmentation_models_pytorch`, `torchvision`, `scikit-image`,
`pycocotools`). The authors' repository `dlrPHS/GPUB` only contains a README, maps and a viewer script.

| Published result (AP / AR / F1) | Roof planes | Building sections |
|---|---|---|
| U-Net ResNet34, RGB only | .115 / .279 / .163 | .183 / .371 / .245 |
| DepthAtt-EfficientUnetB3 | .138 / .303 / .190 | **.207 / .398 / .272** |
| DepthAtt-EfficientUnetB3-Topo | **.149 / .312 / .202** | .197 / .361 / .255 |
| Our first baseline (`baseline-f1`) | .129 / .224 / .163 | .208 / .275 / .237 |
| **Ours, final** (`zoom2-height`; see the limits at the end) | **.248 / .368 / .297** | **.349 / .484 / .405** |

**AP** (average precision) and **AR** (average recall) run from 0 to 1. AR asks "how many real roofs did
we find?"; AP also punishes invented roofs. A roof counts as found when prediction and truth overlap
enough (**IoU** = shared area / combined area, at ten thresholds from 0.50 to 0.95).

## How it works

1. **Input:** a patch of 512 x 512 pixels with 4 numbers per pixel: red, green, blue, and height. The
   height image is called a DSM (digital surface model).
2. **Network:** gives each pixel one of 4 classes: background, roof, line between two planes, line
   between two building sections.
3. **Instances:** the lines cut the roof area into pieces; each piece is one roof plane or section.
4. **Score:** patches are joined to one large tile first, then the pieces are compared with the truth.

### Scores after every epoch

After each epoch the model is scored on the dev region: AP, AR and F1 for planes and for sections, and the
pixel IoU of each class. One number has to decide which epoch is best: `dev_F1`, the average of the plane F1
and the section F1. F1 is high only when both AP and AR are high. Training stops after 20 epochs without a
better `dev_F1`. The lines are thickened by 6 pixels here, as in the paper, for every epoch. IoU is recorded
but does not decide: a model can colour the roof pixels well and still fail to separate the roofs.

Reading order for the code: `data/tiles.py`, `data/labels.py`, `models/unet.py`,
`eval/postprocess.py`, `training/trainer.py`, `evaluate.py` (all in `src/roof3d`).

## Run it

On this computer (only the first command is needed once):

```bash
uv sync
uv run python -m roof3d.data.prepare
uv run pytest
```

On a Colab GPU:

```bash
scripts/colab.sh start L4
scripts/colab.sh train baseline-f1
scripts/colab.sh stop
```

`stop` matters: a rented machine uses units until it is stopped. While training runs, the results so far
are copied to `runs/baseline-f1` every hour; the Mac must stay awake for this. If the Colab machine
disappears, `start` a new one and give the same `train` command: it continues from the last copy.
To keep a copy of every epoch in Google Drive as well (folder `roof3d/runs/<name>`), run
`colab drivemount -s roof3d` between `start` and `train`, once per machine, and approve it in the browser.
Colab asks for that approval again for every new machine, so nobody can connect Drive while you are away.
A new machine with Drive connected continues from the newest copy. The Mac should still stay connected:
Colab only lists training without a connection for its Pro+ plan.
The job scores the model on the dev region only. The test tile is for the final score, once
(`scripts/final_score.py`).
RGB-only comparison: `scripts/colab.sh train rgb --no-use-dsm --no-topo-loss`.

### Trial run `timing-2` (27 December 2026)

| Epoch | Training loss | Dev loss | Seconds |
|---|---|---|---|
| 1 | 2.231 | 2.828 | 516 |
| 2 | 1.998 | 2.346 | 462 |

Test AP after 2 epochs: planes .008, sections .003. This only shows that every step works; it is not a
result to compare with the paper. At this speed 150 epochs take 19 to 22 hours, about 25 to 28 units.

**Open problem:** an earlier run with the same settings stopped in epoch 1 because the dev loss became NaN
(not a number). It did not happen again in a diagnostic run or in `timing-2`, and the cause is unknown.
If it returns, the trainer saves the weights and images that caused it in `failed.pt` on the Colab
machine: copy that file before stopping the machine.

### Pilot run `baseline`, epochs 1 to 15 (27 December 2026)

Scores of the best checkpoint (epoch 14) on the dev region, not the test tile, so they cannot be compared
directly with the paper:

| Dev region | AP | AR | F1 | Pieces predicted / real |
|---|---|---|---|---|
| Roof planes (lines thickened by 3) | .104 | .177 | .131 | 2768 / 3669 |
| Building sections (lines thickened by 6) | .127 | .194 | .154 | 1477 / 2612 |

An epoch took about 7 minutes. Setting up the machine took 46 minutes, 36 of them for the dataset download.
The pilot used 3.5 units.

### Why `baseline-f1` stopped improving

Checked on 28 December 2026 with the saved models of epochs 13 and 26 and the dev region only.

**The score is flat and noisy, not steadily falling.** Mean dev_F1 is .135 over epochs 9-13 and .137 over
epochs 14-26 (range .128 to .150). Epoch 13 is a high point, so comparing with it alone looks like a decline.

| Question | Result |
|---|---|
| Is the line thickness of 6 the cause? | No. Epoch 26 scores below epoch 13 at every thickness tried (0, 1, 2, 3, 6) |
| Is it overfitting? | Not the main cause. From epoch 13 to 26, fewer true lines are found in the real *training* regions too (region 9: .56 to .49), as on dev (.65 to .57). 24 patches per region, 2 pixels tolerance |
| What did change? | The model draws fewer section lines: 2.1 % of dev pixels at epoch 13, 1.5 % at epoch 26, true 3.0 %. Neighbouring sections then merge |
| Did it forget the lines? | Mostly no. Multiplying the line probabilities by 5 lifts epoch 26 from .136 to .152; epoch 13 reaches .155 at best (x2). Both then score about the same |
| Are the network's running averages wrong? | No sign of it on 25 training patches: line recall .378 and .359 at epoch 13, .371 and .354 at epoch 26 (running averages, batch statistics) |
| Does one loss term push lines away? | Not shown. Cross-entropy asks for more lines, dice and topology for fewer, at both epochs |

**Main finding:** the network has not learned the lines in real images well, not even in images it trained on.
The synthetic region 3 is nearly solved (recall .95), so the average training loss still falls.

**Not known yet:** why. Candidates: the encoder starts from random weights, or the public labels are too
imprecise for lines 2 pixels wide. The multipliers were tried on dev, so those scores are slightly too good.

### Next test: `pretrained-b3` (13 epochs, started 28 December 2026)

Question: does the model learn real images poorly because its encoder starts from random weights? Only the
start changes: the encoder gets ImageNet weights and the colour scaling that belongs to them
(`--pretrained`). This is our own variant, not the paper's.

Decided beforehand: compare the mean dev_F1 of epochs 9-13 with the .135 of `baseline-f1`. Clearly above
.150 means pretraining helps; about the same points to the labels. It is one run each, so a small
difference could be chance.

Result: mean dev_F1 of epochs 9-13 is .174 (best .182 at epoch 9), so pretraining helps.

### Next test: `pretrained-b3-lrdrop` (epochs 14-17, started 28 December 2026)

Question: do the scores level off because the learning rate stays too high? It continues
`pretrained-b3` after epoch 13 with a 10 times smaller learning rate (`--lr-drop-after 13`).

Decided beforehand: compare the mean dev_F1 of epochs 14-17 with the .174 of epochs 9-13. Clearly higher,
with smaller jumps, means the learning rate should drop in longer runs too; about the same points to the
labels or the model. There is no run that continues without the drop, so a small gain could also come
from the extra epochs.

Result (on an L4, which computes in bfloat16; epochs 1-13 used float16 on a T4):

| | Epochs 9-13 | Epochs 14-17 |
|---|---|---|
| Mean dev_F1 | .174 | .183 |
| Lowest to highest | .161 to .182 | .182 to .184 |

- The jumps are almost gone, so the high learning rate caused them. Longer runs should lower it.
- The gain is small (.009; .002 over the best earlier epoch), and there is no upward trend within the four
  epochs. So the learning rate does not explain most of the distance to the paper's .229 (other images).
- Final dev F1 with lines thickened by the paper's 6 pixels: planes .167, sections .198 (mean .182).
  With 3 pixels: .191 and .200 (mean .196), without new training. The 3 was chosen on these same
  images, so .196 is slightly too good.
- One epoch took 289 s on the L4 and 425 s on the T4: 1.5 times faster, for about 1.4 times the units.

### What the model gets wrong (28 December 2026)

Best model (`pretrained-b3-lrdrop`, epoch 17), dev region only, lines thickened by 3 pixels.

![Photo, true sections (yellow), predicted sections (cyan), true sections on the height map](exp01-dev-mistakes.png)

What happened to each true roof:

| | Planes (3669) | Sections (2612) |
|---|---|---|
| Found (IoU at least .5) | 39 % | 37 % |
| Merged with a neighbour | 46 % | 45 % |
| Seen as ground | 11 % | 15 % |
| Poor outline, or split | 4 % | 3 % |

The same count for the first and the best model so far (29 December 2026, dev region). The exact definition is `fates` in
`scripts/render_regions.py`; it repeats the table above. The splitting settings of `zoom2-height` (8 views) were chosen on this
region, so its numbers are slightly too good.

| | Planes: `baseline-f1` | Planes: `zoom2-height` | Sections: `baseline-f1` | Sections: `zoom2-height` |
|---|---|---|---|---|
| Found | 37 % | 49 % | 33 % | 49 % |
| Merged with a neighbour | 44 % | 33 % | 47 % | 32 % |
| Seen as ground | 11 % | 10 % | 15 % | 13 % |
| Poor outline, or split | 8 % | 8 % | 5 % | 6 % |

F1 when one part of the prediction is replaced by the truth:

| | Planes | Sections |
|---|---|---|
| As predicted | .191 | .200 |
| True roof area, predicted lines | .199 | .207 |
| Predicted roof area, true lines | .467 | .431 |

- **The missing lines cost by far the most.** Predicted section lines are about 82 % correct, but only 56 % of the true ones
  are found (24 patches, 2 pixels tolerance).
- **Small roofs are the hard ones.** Planes under 15 m2 (21 % of all) are found in at most 3 % of cases,
  those above 40 m2 in 60 %. Section borders with a height step above 1 m are drawn in 78 % of cases when the
  smaller roof is above 40 m2, in 27 % when it is below 15 m2. A bigger step does not help.
- **It is not overfitting.** Real training regions score about the same as dev.
- **About 20 % of section borders show no clear height or colour difference** (our own limits: 0.5 m step,
  0.25 m bend, 20 of 255 in colour). The model draws 27 % of them.
- **The labels are not shifted** by more than about 1 to 2 pixels. Some are missing: training patch 2500
  shows many garden houses without labels. How often this happens is not known; 213 of the 525 patches of
  region 11 have no label at all, which can also be correct (no buildings).
- Doubling the line probabilities gives mean F1 .203 instead of .196, chosen on dev, so slightly too good.

### Next test: `pretrained-b3-zoom2` (epochs 14-21, started 28 December 2026 on a T4)

Question: are thin lines and small roofs missed because they cover too few pixels? With `--zoom 2` the
network sees everything twice as large. It still gets 512 x 512 inputs, so each one shows half as far around.

Checks on the Mac before renting a GPU:

| Check | Result |
|---|---|
| Can it memorise 8 crops at 2x? | Yes: every class at least .988 IoU after 300 steps |
| `pretrained-b3` (epoch 13) used at 2x without more training | dev_F1 .012 instead of .176: it does not recognise lines at this scale |
| Training time and memory per step | the same as at 1x |
| Dev scoring | about 8 times slower, because each patch needs 9 crops |
| Rehearsal: branch, 5 training steps, scoring | works from start to end |

It starts from epoch 13 of `pretrained-b3`, like `pretrained-b3-lrdrop`. Because the lines must be learned again
at the new scale, it first trains 4 epochs with the high learning rate and then 4 with the 10 times smaller one:

```bash
uv run python scripts/branch_run.py runs/pretrained-b3 runs/pretrained-b3-zoom2
scripts/colab.sh start T4   # an L4 was not available
scripts/colab.sh train pretrained-b3-zoom2 --pretrained --zoom 2 --epochs 21 --lr-drop-after 17
scripts/colab.sh stop
```

Decided beforehand: compare the mean dev_F1 of epochs 18-21 with the .183 of `pretrained-b3-lrdrop`.

- **.200 or more:** zoom helps; use it for the final model.
- **.183 or less, and not rising:** zoom does not help; keep 1x.
- **Anything else is unclear.** Then look at the final F1 with lines thickened by 3 pixels, because 6 pixels
  swallow small roofs: .213 or more (1x: .196) makes a longer run worth it.

The limits are our choice: we never repeated a run, so the difference that chance alone makes is unknown. The zoom
run also gets 4 more epochs. At 1x the scores were already level from epoch 9, so that should matter little.

#### Result: zoom alone barely helps

Mean dev_F1 of epochs 18-21: **.193**, so "unclear" by the rule. Final scores of epoch 21 on the dev region:

| F1 | Planes, 3 px lines | Planes, 6 px | Sections, 6 px |
|---|---|---|---|
| 1x (`pretrained-b3-lrdrop`) | .191 | .167 | .198 |
| 2x (`pretrained-b3-zoom2`) | .190 | .179 | **.211** |

`evaluate.py` did not calculate the section F1 with 3 px lines. Even the best line thickness for each task gives
a mean of only .201, below the .213 we asked for. The run needed about 5 units; the estimate was 2.4.

### Towards .213 on the dev region: every try

The number to beat: the mean of plane and section F1 with 3 px lines is .196 at 1x. The target is **.213**.
All tries use the same 81 dev images, so with many tries the best one is partly luck. That is why every try is
listed here, also the failed ones, and why each rule was written before its result was known.

| # | Try | Reason | Rule | Result |
|---|---|---|---|---|
| 1 | `decoding`: average 8 views and both models; split roofs where a line is only faintly predicted (`scripts/tune_decoding.py`) | missed lines cost the most, and a line often has some probability without winning | keep a part only if the F1 on roofs that did not choose the settings ("honest") rises by .005 or more | **splitting at faint lines: kept.** Views and averaging: dropped. Details below |
| 2 | `zoom2-height`: 14 more epochs at 2x with the full-size height branch (`HeightDetail`) | the network sees heights only on a 32 times smaller grid, too coarse for a ridge | keep the branch if its final F1 beats try 3 by .005 or more | **kept**: .253 against .243 (honest .236 against .228) |
| 3 | `zoom2-longer`: the same 14 epochs without the branch | shows whether the branch or the longer training helped | keep if better than `pretrained-b3-zoom2` | **better**: .243 against .232 (honest .228 against .220), so longer training helps by itself |
| 4 | `zoom2-height-seed7`: try 2 again with seed 7 (another order of the training images; the same start at epoch 21) | shows how much a score changes by chance | none, it only measures. If it differs from try 2 by more than .010, the gain of the branch is not certain | stopped after epoch 28 of 35 to do the final scoring earlier; it was not scored, so the chance variation is only partly known (see "What each change brought") |
| 5 | `zoom2-height-55`: 20 more epochs after try 2, learning rate back up, then 10 times smaller again after epoch 49 | 14 more epochs helped in both tries | keep if the honest F1 is .005 or more above try 2; if not, stop training | not started, for the same reason |

Tries 2 and 3 are scored with the splitting of try 1; the search now also covers thresholds down to .03, because
.1 was the lowest one tried and often the best.

Result of try 1 (mean of plane and section F1). "Best" uses the best of 20 settings per task on the whole dev region,
so it is flattered. "Honest" chooses the settings on one half and scores the other half:

| Model | 3 px lines, as before | Most likely class: best / honest | Faint lines count: best / honest |
|---|---|---|---|
| 2x, 1 view | .196 | .202 / .191 | **.232 / .220** |
| 2x, 8 views | .203 | .208 / .195 | .235 / .220 |
| 1x, 1 view | .196 | .198 / .188 | .205 / .192 |
| 1x, 8 views | .195 | .198 / .188 | .216 / .207 |
| Both models, 8 views | .198 | .206 / .196 | .233 / .216 |

The network often sees a missing line, but gives it only 10 to 40 %, so "roof" wins. Counting such pixels as lines adds
.029 (honest) to the 2x model and only .004 to the 1x model. So the zoom does help, but only together with this step.
Compare honest scores only with each other: each is the mean of two half regions, which is a bit lower
than the score of the whole region (.191 against .202 for the same method).

Result of tries 2 and 3, scored in the same way:

| Model | 3 px lines, as before | Most likely class: best / honest | Faint lines count: best / honest |
|---|---|---|---|
| Try 2, height branch, 1 view | .225 | .230 / .221 | **.253 / .236** |
| Try 2, 8 views | .228 | .233 / .223 | .259 / .242 |
| Try 3, no branch, 1 view | .212 | .218 / .208 | .243 / .228 |
| Try 3, 8 views | .222 | .226 / .216 | .250 / .234 |
| Tries 2, 3 and the old model averaged, 8 views | .218 | .223 / .213 | .250 / .235 |

Even the old way of scoring (3 px lines) is now above .213. Each result is one training run, so a difference of .01 can
still be partly chance; try 4 measures that. The first start of try 2 failed after seconds, because the machine repeated the
job before it (fixed in `scripts/colab.sh`); nothing was trained in it.

For the final model, 8 views are used only if their honest F1 is .005 or more above 1 view.

### Final test score (after the zoom test, once)

Choose the model and the line thickness on the dev region, then score the test tile a single time.

It runs on Colab, like all model work, with `scripts/final_score.py`. The same command first scores the dev region
and must repeat the known dev scores; only then does it score the test tile. The model, the views, the line threshold and the thickness are written down
here first; the result does not change them.

**Fixed settings, written before the test tile was scored.** All were chosen on the dev region:

| | Model | Views | Planes: line threshold, radius | Sections: line threshold, radius | Dev F1: planes / sections / mean |
|---|---|---|---|---|---|
| Final model | `zoom2-height`, epoch 34 | 8 | .1, 0 px | .07, 1 px | .248 / .270 / .259 |
| First baseline, for comparison | `baseline-f1` | 1 | most likely class, 6 px (the paper) | most likely class, 6 px | - |

8 views follow from the rule above: honest .242 against .236 for 1 view. The dev F1 is flattered, because model and settings
were chosen on the same images.

An earlier 2-epoch trial of the program (`timing-2`) was also scored on the test tile (AP .008 / .003). Nothing was chosen from it.

**Result, 29 December 2026** (`runs/final-test/metrics.json`). The same command first gave the known dev scores again.

| Test tile, F1 | Planes | Sections | Mean |
|---|---|---|---|
| Paper, best score for each task (two different models) | .202 | .272 | .237 |
| Paper, DepthAtt-EfficientUnetB3-Topo | .202 | .255 | .229 |
| Our first baseline | .163 | .237 | .200 |
| **Our final model** | **.297** | **.405** | **.351** |

What to keep in mind:

- We count 803 sections and 1714 planes, the paper 932 and 1949. If all the missing roofs were real misses, and AP and AR both
  fell in proportion, we would get about .261 / .349, mean .305. That is a rough estimate, still above the paper.
- It is one training run. The repeat with another seed was stopped early, so the chance variation is only partly known
  (see "What each change brought").
- No overlap between the test tile and the training regions was found, and the scoring follows the papers where they describe it.
  See the two checks below.
- The test tile is now used. Later models need to be compared on the dev region, or on new images.

### Check 1: does the test tile overlap the training regions?

**None found.** The 2024 paper also says that the testing region does not geographically overlap with the training data.
The files contain no map positions, so `scripts/find_overlap.py` compares the images: it cuts the test tile and the dev region
into squares of 77 m, slides each over all training regions and measures how well the edges in brightness and height agree
(1 = identical).

| Searched | In | Squares | Median of the best agreement | Highest | Most squares agreeing on one shift |
|---|---|---|---|---|---|
| Copy of a training piece with other contrast and noise (control) | training | 24 | .88 | - | 24 |
| The same with 4 % other size (control) | training | 24 | .84 | - | - |
| **Test tile** | training | 175 | .33 | .58 | 2 |
| Test tile | dev | 175 | .24 | .43 | 3 |
| Dev region | training | 100 | .31 | .70 | 1 |

Turned by quarter turns, mirrored, or resized (0.5 to 2 times), only single squares reach .6 (highest .66), never two with the same
shift. The three best matches of the test tile and of dev, looked at by eye, show different places.
Not covered: overlaps narrower than about 115 m, other angles, and a real second photo of the same place from another date (the
controls are changed copies). Overlap among the training regions was not checked; it does not affect the test score.

### Check 2: is our scoring the same as the paper's?

Read from our code and the papers, without scoring again. "2023" is the dataset paper by the same group; the 2024 paper says it uses
the same tiling scheme for all its tests.

| | Papers | Ours |
|---|---|---|
| Overlap thresholds | .50 to .95 in steps of .05 (2023) | same |
| F1 | 2 x AP x AR / (AP + AR), from the averaged AP and AR (both) | same; the formula also reproduces the published F1 values |
| What is scored | the whole tile, predictions averaged where patches overlap (2023) | same |
| Number of predictions | all count, not only the best 100 (2023) | same |
| Sections under 4 m2 | dropped (2024) | same |
| Mean of planes and sections | not reported | our own summary number, for them and for us |
| **Ranking of predictions for AP** | **not stated** | mean "not background" probability |
| **Outlines** | predictions and truth as polygons, predictions simplified by 0.5 m (2024) | pixel masks, not simplified |
| **Number of true roofs** | 1949 planes, 932 sections (2023) | 1714 and 803 |

Could the last three favour us?

- **Ranking:** only AP depends on it. Without any useful ranking, AP cannot fall below about precision x recall. Calculated from the
  recorded AR and counts, our F1 would then still be at least about .216 / .281 (mean .249), above the paper's best .202 / .272.
- **Missing roofs:** the most important one. If all of them were real misses, F1 would be about .261 / .349 (mean .305).
  AR would be .324 / .417, only slightly above the paper's best .312 / .398.
- **Both at their worst together:** about .190 / .242 (mean .216), below the paper. We think this is unlikely, but it is not excluded.
- **Outlines:** not measured. 0.5 m is less than 2 pixels.

So the lead over the paper is likely, not proven: only the authors' predictions or their scoring code could settle it. The gain over
our own baseline (.200 to .351) uses one scoring for both, so none of this affects it.

### What each change brought

Dev region, mean of plane and section F1. Compare only within a row. "Honest" is explained under try 1.

| Change | Paper | Before -> after | Scoring | Measured on its own? |
|---|---|---|---|---|
| Encoder starts from ImageNet weights | 2023: random start; 2024: not stated | .135 -> .174 | 6 px lines, mean of epochs 9-13 | yes, one run each |
| Learning rate 10 times smaller at the end | not mentioned | .174 -> .183 | 6 px, mean of epochs 9-13 and 14-17 | no, mixed with 4 more epochs |
| Image enlarged 2 times | 0.3 m pixels | .183 -> .193 | 6 px, mean of the last 4 epochs | no, mixed with 4 more epochs |
| Faint lines count (`split_by_probability`) | most likely class, 6 px lines | .191 -> .220 on the 2x model, .188 -> .192 on the 1x model, .221 -> .236 on the final one | honest | yes, without training |
| 14 more epochs at 2x | 2023: 150 epochs | .220 -> .228 | honest, faint lines | yes, one run |
| Height branch at full size (`HeightDetail`) | heights only on a 32 times smaller grid | .228 -> .236 | honest, faint lines | yes, but see below |
| 8 turned and mirrored views averaged | not mentioned | .236 -> .242 | honest, faint lines | yes, without training |
| **All together** | | **.150 -> .259** (test: .200 -> .351) | each model with its own settings | mixes everything |

- "Before" is always our version of the paper's model, not the authors' own. It scored .200 on the test tile, the paper .229.
- **The gain of the height branch is not certain.** With the paper's 6 px lines, epochs 22-28 average .188 with it (seed 42),
  .195 with it (seed 7) and .182 without. Both runs with it are higher, but the two seeds differ by as much as the branch seems to bring.
- **Standard practice:** ImageNet weights, lower learning rate at the end, enlarging, longer training, averaging views.
- **Our own design from known ideas:** watershed on predicted boundary probabilities is known, for example for
  [field boundaries](https://arxiv.org/abs/1910.12023). Joining height at several scales is known too: the 2023 paper's Fuse-UResNet34
  does it. A short search did not find our exact versions (a low line threshold with regrowth along the likeliest line; slopes and local
  height in a branch that starts at zero). That is not enough to call them new.

## Choices the papers leave open

| Not stated in the 2024 paper | We use | Why |
|---|---|---|
| Learning rate, epochs | 0.001 x 0.99 per epoch, 150 | the group's 2023 paper |
| Pretrained weights | none in `baseline-f1` | the 2023 paper |
| Batch size | 8 | our choice |
| Gradient clipping | norm at most 10 | our safeguard; only unusually large gradients should be affected |
| Early stopping | after 20 epochs without a better `dev_F1` | our safeguard, saves Colab units |
| Width of the training lines | 2 pixels (radius 1) | best in the test below |
| How predictions are ranked for AP | mean "not background" probability | our choice |

Known differences: we skip the paper's final outline simplification (0.5 m), and the exact layer sizes
of the height branch are partly guessed. The images given to the topology loss are not normalised the
way VGG19 was trained; the paper does not say what it does.

## What limits the score

We gave the post-processing *perfect* class maps from the test tile, to see the best possible AP:

| Lines thickened by | Sections AP | Planes AP |
|---|---|---|
| 0 pixels | .894 | .869 |
| 1 | .886 | .796 |
| 3 | .844 | .661 |
| 6 (the paper) | .740 | .406 |

Thick lines close gaps but swallow small planes. `evaluate.py` therefore chooses the thickness on a
separate **dev region** (training patches 1319-1399, never trained on) and also reports the paper's 6.
Because the thickness is chosen there, the dev AP itself is slightly too good.

## Limits when comparing with the paper

- **We count fewer roofs than the 2023 paper (its Table 2) everywhere, not only in the test tile:**

  | Our count / the paper's | Sections | Planes | Area in km2 |
  |---|---|---|---|
  | Test tile | 803 / 932 (86 %) | 1714 / 1949 (88 %) | 0.31 / 0.3 |
  | Public training regions (4-11) | 42947 / 49604 (87 %) | 61575 / 70859 (87 %) | 17.3 / 17.3 |
  | Synthetic (3) | 2350 / 2944 (80 %) | 21917 / 32649 (67 %) | 3.6 / 3.6 |
  | Manual training regions (0-2) | 870 / 1074 (81 %) | 2815 / 3609 (78 %) | 1.0 / 1.5 |

  Which regions belong to which group is our guess, from the areas. The area of the test tile fits, so a missing
  part of the tile is unlikely. Joining the patches is not the cause either: with the overlap limit anywhere
  from .1 to .9 we get 1708 to 1740 planes. Most likely the paper counted differently, for example
  the original polygons before they became pixels. That is not confirmed; only the authors can say.
- If the paper also *scored* against its larger number, our recall would be up to 12 % (planes) or 14 % (sections)
  too high in comparison: a plane AR of .30 would be about .26. Mention this next to the final score.
- The dev region also selects the checkpoint. The test tile is only used for the final score.
- We did not check whether the training regions overlap each other. For the test tile, see check 1.

## Experiment tracking

Every run started with `scripts/colab.sh train <name>` is also sent to Weights & Biases (W&B), a website
that shows all runs in one table and draws their loss curves over each other. It stores the settings, the
losses and dev scores of every epoch, the final scores and the prediction picture; not the dataset or the model files.

- Sign in once per computer: `uv run wandb login --relogin`
- Upload an existing run: `uv run python -m roof3d.track runs/<name>`
- The upload runs on this computer, so the W&B key is never copied to Colab, and a W&B problem cannot
  stop the training. Its messages are in `runs/<name>/track.log`.
