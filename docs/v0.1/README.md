# v0.1: where a model trained on normal driving breaks

Version 0.1 trained PilotNet on expert centre-line driving only and measured where it fails. Its results led to two changes used in v0.2: evaluation in blocks, and data recollected on many backgrounds. Times and decisions are in the [run log](../run-log.md).

## First run (one background, 2026-12-11)

**Data:** 20 sessions × 1,000 frames of PD driving on the centre line, without noise, each session from a different start node; split by session 14 / 3 / 3 into train / validation / test. **Model:** PilotNet (252k parameters, 66×200 YUV input), 30 epochs, seeds 0–2. **Evaluation:** the fixed protocol in `src/evaluation/protocol.py` (final start nodes, 15 start cells, one lap per node).

On held-out test frames the steering error (MAE) is 0.051–0.052, about one sixth of the 0.300 of always predicting zero. Driving is a different matter:

| | Laps | Recovery | Offset 0 | Offset ±1 | Offset ±2 |
|---|---|---|---|---|---|
| PD expert | 6/6 | 90/90 | 100% | 100% | 100% |
| CNN, 3 seeds | 7/18 | 195/270 (72%) | 94% | 78% | 56% |

![Recovery per start cell](figures/v01_final_recovery_grid.png)

*Recovery rate per start cell, three seeds pooled. The PD expert recovers from every cell.*

Recovery falls with the offset, and the heading matters as much: starts facing away from the centre (offset and heading of the same sign) recover 43% of the time, starts facing it 86%.

![States visited](figures/v01_final_visited_states.png)

*Blue: CTE of the training frames. Orange: CTE of the states the model passed through in evaluation (this includes the off-centre recovery starts).*

The training data stays within −0.5 to 1.9. Looking only at laps started from the centre, the two seeds that failed drifted to −4.35…1.49 and −4.04…4.45, while the seed that completed every lap stayed within −0.46…1.70. Runs that broke down were in states the data never covered. This shows the two occur together; it does not by itself show which causes which.

![Recovery paths](figures/v01_final_trajectories.png)

*Seed 0, two failed and two successful recoveries from offset ±2, with the PD expert's path from the same start.*

| Recovery, success | Recovery, failure | Lap, failure |
|---|---|---|
| ![](figures/v01_final_recovery_success.gif) | ![](figures/v01_final_recovery_fail.gif) | ![](figures/v01_final_lap_fail.gif) |

The 11 failed laps ended in two places: the middle of the sharp first curve (node 15, 5 times, all seed 1) and the end of the long gentle curve (nodes 48–50, 6 times, 5 of them seed 0).

![Learning curves](figures/v01_final_learning_curves.png)

## What changed after the first run

**One evaluation per checkpoint is not enough.** Re-running seed 2 on the same starts gave laps 6/6, then 4/6, 0/6, 0/6; a full rerun of its development evaluation moved recovery from 43% to 67%. Outcomes cluster within one simulator launch, so the launch, not the episode, is the unit of variation.

**The background changes with every launch.** The simulator draws new scenery each time it starts, and no seed option worked. The first model had seen a single background.

**A stale-frame bug** made 9–23% of consecutive frames identical; it was fixed before any later data was collected.

From then on, data was collected on a new background per session, and every comparison ran in blocks (one launch, all models, same starts). v0.1 was recollected this way on 20 backgrounds (`v01mb`, seeds 0–4) and is the base data of v0.2. In the v0.2 final evaluation, the recollected v0.1 recovers 61.3% (offset ±2: 40%) and completes 77 of 120 laps.

## Limits

One track, a scripted expert rather than human driving, and lane edges at about ±2 measured by eye on one straight.
