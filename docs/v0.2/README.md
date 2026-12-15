# v0.2 results in detail

Every test, figure and demonstration behind the [main README](../../README.md). Verdict rule and setup are summarised there; every decision and its time is in the [run log](../run-log.md).

## How the extra data was collected

![How the extra frames were collected](figures/collection.png)

*Bar = steering executed; white tick = label saved. With DART and DAgger they differ: the car is steered by noise or by the model, but the label is what the expert would do.*

Collected 2026-12-11 17:34 to 2026-12-12 01:19. Each seed has its own 10k extra frames; each session runs on a fresh simulator launch (new background).

| Condition | Sessions × frames (5 seeds) | Session \|CTE\| 95th pct, median (range) | Re-placed after leaving the track |
|---|---|---|---|
| +10k normal | 50 × 1,000 | 0.98 (0.92–1.08) | 0 |
| +10k recovery starts | 50 × 1,000 | 1.41 (0.87–2.03) | n/a |
| +10k DART | 50 × 1,000 | 2.57 (2.01–3.74) | 210 |
| +10k DAgger, round 1 | 25 × 1,000 | 1.03 (0.86–3.88) | 28 |
| +10k DAgger, round 2 | 25 × 1,000 | 0.99 (0.90–1.51) | 6 |

- Recovery starts: random node, offset up to ±2.5, heading up to ±20°, expert drives back.
- DART: σ = 0.6, chosen on short development drives (95th pct 1.70). In 1,000-step sessions the car went farther (2.57), probably because noise accumulates; not checked.
- DAgger: the v0.1 model drives 5k frames; the model retrained on that data drives 5k more. The expert labels every frame.
- When the car left the track, it was placed back at the nearest node's centre.

## 1. Starts inside the training range

Offset {0, ±1, ±2} × heading {0°, ±15°}, 15 cells. 12 blocks, 9,984 episodes.

| Condition | Recovery | vs +10k normal [98.3% CI] | Verdict |
|---|---|---|---|
| v0.1 (no extra data) | 61.3% | | not compared |
| +10k normal | 59.6% | | control |
| +10k recovery starts | 91.3% | +31.8 [22.7, 40.7] | correct |
| +10k DAgger | 95.3% | +35.8 [27.0, 43.9] | correct |
| +10k DART | 99.9% | +40.4 [34.0, 47.1] | correct |
| PD expert | 100% | | |

- More normal driving changed nothing (61.3% → 59.6%). Which states are in the data matters, not how much data.

![Recovery by start offset](figures/v02_recovery_by_offset.png)

- The gap opens with the offset. At ±2 and 15°: +10k normal 34%, recovery starts 77%, DAgger 90%, DART 100%.
- Even from the centre with a 15° heading, +10k normal fails about one start in five.

![Open-loop error vs closed-loop recovery](figures/v02_openloop_vs_closedloop.png)

- The +10k normal models have the **lowest** steering error on held-out frames and recover **worst**.
- DART has the highest error (0.038–0.043) and recovers from almost every start. Codevilla et al. (2018) found the same gap in CARLA.

Lap completion (exploratory): v0.1 77/120, +10k normal 100/120, recovery starts 116/119 (one lap lost telemetry), DART 116/120, DAgger 114/120, PD 24/24.

## 2. Starts outside the training range

Offset {±2.5, ±3, ±3.5} × heading {0°, ±20°, ±30°}, 30 cells, beyond the recovery-start data. The verdict counts the 646 starts the PD expert recovered from in the same block.

| Condition | Recovery | vs +10k normal [98.3% CI] | Verdict | All 30 cells |
|---|---|---|---|---|
| +10k normal | 18.1% | | | 19.2% |
| +10k recovery starts | 48.1% | +30.0 [19.8, 40.9] | correct | 43.6% |
| +10k DAgger | 76.3% | +58.2 [37.8, 75.7] | correct | 74.6% |
| +10k DART | 98.7% | +80.5 [75.7, 85.6] | correct | 97.0% |
| PD expert | | | | 89.9% |

![Out-of-range start](figures/p2_oor_compare.gif)

*Demonstration: 3 right of centre, heading 20° further right. Evaluation at this start: normal 0/20, recovery starts 9/20, DAgger 17/20, DART 20/20, PD 4/4.*

![Paths from one start](figures/p2_oor_paths.png)

*Every evaluation path from the same start (node 81): 5 seeds × 4 blocks per method.*

![Recovery rate per start cell](figures/p2_oor_grid.png)

- Recovery starts fall from 91% inside the range to 48% outside: the model learned the recoveries it practised.
- Failures concentrate on starts facing away from the centre (−3.5, −30°: recovery starts 0%, DAgger 7%, DART 51%).

![Recovery by distance](figures/p2_oor_by_distance.png)

- At 3.5: normal 14%, recovery starts 34%, DAgger 65%, DART 92%, PD 83%.
- DART is above the PD expert at every distance (97.0% vs 89.9% overall); not investigated further.

![Recovery time](figures/v02_recovery_time.png)

*Share of episodes recovered within t seconds. Part 1 includes the offset-0 starts (3 of 15 cells), counted as recovered at 0 s.*

- Out of range, DART also recovers fastest: 85% within 3 s, PD 56%, DAgger 52%, recovery starts 28%.

## 3. Disturbances while driving

- **Pulse:** steering at full lock for 0.2 / 0.3 / 0.4 s at steps 60, 160, 260 of a lap, sides alternating. Success = |CTE| < 1 held for 20 steps within 100 steps.
- **Bias:** ±0.2 / 0.35 / 0.5 added to every steering command for a whole lap. Success = lap completed.
- Verdicts count the 64 pulses and 26 bias laps that the PD expert survived in the same block (99.2% CI).

| Condition | Pulse | vs normal | Verdict | Bias | vs normal | Verdict |
|---|---|---|---|---|---|---|
| +10k normal | 32.8% | | | 10.8% | | |
| +10k recovery starts | 60.9% | +28.1 [10.2, 50.6] | correct | 65.0% | +54.2 [10.8, 85.7] | correct |
| +10k DAgger | 70.9% | +38.1 [12.1, 69.8] | correct | 42.8% | +31.9 [−11.4, 75.0] | no verdict |
| +10k DART | 97.0% | +64.2 [34.6, 91.1] | correct | 90.8% | +80.0 [41.1, 100] | correct |

![Steering pulse](figures/p2_pulse.gif)

*Demonstration, first pulse of a lap: 0.4 s at full lock (orange band). Evaluation for this pulse: normal 1/20, DART 20/20, PD 4/4.*

![Disturbance strength](figures/p2_disturbance_by_level.png)

- The strongest levels defeat the expert too (about 50%).
- DART stays within about 12 %p of the expert at every level.
- +10k normal completes no lap at bias 0.35 or 0.5.
- Later pulses often throw the expert off as well (node 24, 0.3 s: back from 2 of 12 pulses, off track in all 4 laps), which is why verdicts count only cases the expert survived.

![Bias lap](figures/p2_bias.png)

*Demonstration, +0.35 bias, node 90. Evaluation at node 90 and bias 0.35, both directions: normal 0/20, DART 14/20, PD 4/4.*

## 4. Unseen tracks

Two tracks the models never saw (warren, minimonaco), the part-1 start grid plus laps, 4 blocks per track. The expert recovered from every start.

| Condition | Recovery | vs +10k normal [98.3% CI] | Verdict |
|---|---|---|---|
| +10k normal | 32.6% | | |
| +10k recovery starts | 32.8% | +0.3 [−11.0, 11.1] | wrong |
| +10k DAgger | 21.9% | −10.7 [−28.9, 2.6] | no verdict |
| +10k DART | 25.2% | −7.4 [−23.8, 5.5] | no verdict |

![Unseen tracks](figures/p2_unseen_tracks.png)

| Track | Recovery: normal / recovery starts / DAgger / DART | Laps completed |
|---|---|---|
| minimonaco | 13 / 13 / 15 / 13% | 23 / 90 / 75 / 100% |
| warren | 52 / 53 / 29 / 37% | 68 / 40 / 18 / 0% |

![Unseen track: warren](figures/p2_warren.gif)

*Demonstration on warren. Evaluation laps: +10k normal 27/40, DART 0/40.*

- **warren:** the models really leave the track. DART, the best on the training track, completes 0 of 40 laps.
- **minimonaco:** recovery is low for all, yet DART completes every lap. The models drive about 1.9 from the track's reference line, so they rarely meet the 0.5 recovery threshold; the metric misreads this track.

![minimonaco](figures/p2_minimonaco.png)

*Demonstration on minimonaco. Evaluation laps: normal 9/40, DART 40/40, PD 8/8. DART's offset readout stays near −1.2 while it drives in the lane.*

- A "lap" on these tracks is 108 nodes, the length of one training-track lap and about 36% of these tracks.

## All 15 comparisons

![Every verdict](figures/v02_verdicts.png)

*Dot = one block's difference from +10k normal; black = verdict mean and interval; dashed = ±15 %p.*

## Why the methods rank this way

![How far each dataset went](figures/v02_visited_cte.png)

*Share of training frames farther than a distance from the centre (log scale). Blue band: part-1 starts; red band: out-of-range starts.*

- Extra normal frames stay as narrow as the base data.
- Recovery-start frames stop at 2.5, the edge of their start range, which is where that method collapses.
- About 1% of DAgger frames reach almost 4; DART spreads a few percent of its frames over 2.5–3.5, the out-of-range starts.
- A new track changes the scene, not the distance, and none of these datasets covers that.

## Demonstration videos

Single runs on a fresh background, not evaluation. One representative seed per method (closest to its method's mean: normal s3, recovery starts s0, DART s1, DAgger s0). Starts were chosen from the evaluation records; each caption quotes the evaluation rate for that case. Full-length MP4s are attached to the v0.2 release.

| Clip | Shows |
|---|---|
| `same_start_compare.gif` | Part 1 start (node 24, +2, −15°), four methods |
| `p2_oor_compare.gif` | Out-of-range start (node 81, +3, +20°), four methods + PD |
| `p2_pulse.gif` | 0.4 s full-lock pulse, normal / DART / PD |
| `p2_warren.gif` | 108-node drive on warren, normal / DART / PD |
| release: bias, minimonaco, collection | the remaining clips |

## Exploratory comparisons (no verdict)

Listed before the run as exploratory; not part of any prediction.

- DART vs recovery starts in part 1: +8.6 %p; DART vs DAgger: +4.6 %p (intervals overlap 0 in the exploratory summary).

## References

- Bojarski et al., *End to End Learning for Self-Driving Cars*, 2016. [arXiv:1604.07316](https://arxiv.org/abs/1604.07316)
- Ross, Gordon and Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (DAgger), AISTATS 2011. [arXiv:1011.0686](https://arxiv.org/abs/1011.0686)
- Laskey et al., *DART: Noise Injection for Robust Imitation Learning*, CoRL 2017. [arXiv:1703.09327](https://arxiv.org/abs/1703.09327)
- Codevilla et al., *On Offline Evaluation of Vision-based Driving Models*, ECCV 2018. [arXiv:1809.04843](https://arxiv.org/abs/1809.04843)
