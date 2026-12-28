# Checklist before a long training run

A long run starts only when every row says "passed". Fill it in again when the network, loss, labels or
training settings change. Decisions use the training and dev images only, never the test tile.

| # | Question | Measurement | Pass when | Status for `baseline-f1` |
|---|---|---|---|---|
| 1 | Are labels, post-processing and scoring right? | Score the *perfect* class maps | AP far above the paper's .149 / .197 | **Passed:** planes .869, sections .894 |
| 2 | Can the model learn at all? | `scripts/overfit.py`: memorise 8 crops | Every class above .95 IoU | **Passed:** lines .98, roofs .996 after 600 steps |
| 3 | Do we know time, memory and cost? | 2 full epochs on Colab | It fits, and the cost is accepted | **Measured:** 7.2 min per epoch and 46 min of setup in the pilot, 13.9 of 15 GB. With scores after every epoch, epoch 1 of `baseline-f1` took 8.1 min. All 150 epochs would need about 20 hours and 27 units; early stopping can end it sooner. The user accepted the full run |
| 4 | Is the dev loss trustworthy? | Compare scoring with running averages and with batch statistics | Both give similar IoU | **Passed** after 2 epochs: plane line .262 and .257, section line .132 and .088. Very short runs (200 steps) give misleadingly low scores |
| 5 | Do the numbers stay finite? | 15-epoch pilot on Colab in 16-bit | No NaN, or its cause is found | **Passed:** 15 epochs without a NaN; 2 of about 6,100 steps were skipped because a gradient overflowed in 16-bit. The cause of the one earlier NaN is still unknown; if it returns, training stops and saves `failed.pt` |
| 6 | How large are normal gradients? | Record the gradient norm in the pilot | Clipping limit chosen from the data | **Passed:** typical norm 0.85 to 1.4. The largest was 13.0 in epoch 1 and at most 9.8 after it, so a limit of 10 only touches rare spikes |
| 7 | Does it work on new images? | Dev loss, IoU and AP in the pilot | Still improving after 15 epochs | **Passed:** dev loss 3.58 to 1.86, best in epoch 14; gains are now small and uneven. From epoch 2 (`timing-2`) to epoch 14: AP planes .006 to .104, sections .003 to .127; IoU roof .626 to .709, plane line .266 to .385, section line .132 to .269 |
| 8 | Can we continue after a disconnect? | Continue the pilot's checkpoint on a new machine | The epoch count and loss carry on | **Passed:** on the Mac, 1 epoch + restart + 2 epochs gives exactly the same weights as 3 epochs. On Colab, `baseline` continued after epoch 16 on a new machine and finished epoch 17 with a similar loss (1.86 before, 1.84 after). Colab ended the first machine within an hour after the Mac went to sleep, so the Mac must stay awake and online |
| 9 | Is progress safe outside Colab? | Copy checkpoints during training | At most 1 hour of work can be lost | **Passed:** two hourly copies arrived during the pilot, and the first was opened and checked. The Mac must stay awake |
| 10 | When do we stop? | Fix the early stopping rule beforehand | The rule is written down | **Passed:** stop after 20 epochs without a better `dev_F1` (`patience`), or at 150 epochs. `best.pt` is the epoch with the highest `dev_F1` and is used for scoring. The loss no longer decides, because it is not what we report |

**How `baseline-f1` ended:** stopped by hand after epoch 26, best epoch 13 (dev_F1 .1503); see
[the findings](exp01-baseline.md#why-baseline-f1-stopped-improving). Row 7 passed on the average over all
images, which hid that the real images were learned much less well than the synthetic ones.
