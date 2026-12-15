# Run log: decisions, pre-registrations and corrections

A dated summary of the project's working log (kept privately, in Korean). Times are local (HKT). Code comments that cite a date point to an entry here. Every prediction and verdict rule was written down, and committed, before the data it judges existed; the commit times are listed with each pre-registration. They refer to the original working repository, which stays private; this public repository starts from a single commit.

Verdict labels in the judgement files are Korean: 맞음 = correct, 틀림 = wrong, 판정 없음 = no verdict.

## 2026-12-11: environment and protocol (before any training)

**Simulator.** DonkeySim v25.10.06 runs natively on an M1 MacBook through gym-donkeycar (GitHub commit a1f4ca69; the PyPI release is older). About 20 steps/s, 1.3 s reset, at most 0.46 GB for sim + Python. The synchronous step mode sent no telemetry, so control is asynchronous at ~20 Hz.

**Our own CTE.** After a teleport the simulator's `activeNode` stays at 0 and its `cte` is meaningless (e.g. 37.95). Cross-track error and progress are computed from the 108 track nodes instead (correlation −0.991 with the simulator's CTE in normal driving; places a ±4 offset as −3.97 / 4.00).

**Expert.** A scripted PD controller (kp 1.0, kd 5.0, throttle 0.2) that reads the true CTE. Over 400 steps: mean |CTE| 0.277, no departures. All training data comes from this controller, not from human driving.

**Evaluation protocol (fixed before training, `src/evaluation/protocol.py`).**
- Off track: |CTE| > 4.0. The lane edges are at about ±2 (measured by eye on one straight); 4 is the edge of the grass. PD never exceeded 3.63 on the start grid.
- Start grid: lateral offset {0, ±1, ±2} × heading {0°, ±15°}, 15 cells. Larger cells made even PD cross 4.0.
- Recovery: within 10 s, |CTE| < 0.5 held for 1 s, before ever leaving the track. Lap: 108 nodes from the centre without leaving the track, within 40 s.
- Start nodes: development {5, 72, 100, 14, 32, 42} and final {24, 90, 105, 62, 81, 48}, paired by curve type so both sets are equally hard. Data-collection starts stay ≥3 nodes away from all of them.

## 2026-12-11: v0.1 (one background)

20 sessions × 1,000 PD frames, sessions split 14 / 3 / 3 for train / validation / test. PilotNet (252,219 parameters, 66×200 YUV input, top 40 rows cropped), MSE, Adam 1e-3, batch 128, 30 epochs, best validation MAE. No tuning on evaluation results.

Result (final nodes, seeds 0–2, one evaluation each): laps 7/18, recovery 195/270 (72.2%); by offset 94 / 78 / 56%; starts facing away from the centre 43.1% vs facing it 86.1%. Test MAE 0.051–0.052, against 0.300 for always predicting 0.

**11:10, run-to-run variance.** Re-running the same seed-2 checkpoint on the same starts gave laps 6/6, then 4/6, 0/6, 0/6. Outcomes cluster within one simulator launch. Decision: never judge from one evaluation run per checkpoint.

## 2026-12-11: evaluation overhaul

**Background changes on every launch** (three launches compared at the same pose). No working seed option was found. Decision: treat the background as a random factor. Collect each session in a fresh launch; evaluate in **blocks**: one launch, every model, the same starts in shuffled order, so models are compared on the same background.

**Stale-frame bug fixed.** The client counted a frame before decoding it; 9–23% of consecutive frames were identical. After the fix: 0/300. All later data and evaluations use the fixed client.

**v0.1 recollected** on 20 backgrounds (`v01mb`, seeds 0–4). Development pilot, 6 blocks: 61.2% [53.1, 69.0] vs 63.5% [43.7, 78.9] for the one-background models, not distinguishable.

**Block-count rule** (fixed before the pilot): estimate seed, block and condition×block variance; choose the smallest k with power ≥ 0.8. On the first pilot no k ≤ 12 reached 0.8 for a +10 %p difference, so the rule stopped and the plan was revised (below).

## 2026-12-11 17:30: v0.2 pre-registration (committed 17:34, before collection)

- **Question.** With the same 10k extra frames, do methods that put off-centre states into the data (recovery starts, DART, DAgger) raise the recovery rate over adding normal driving?
- **Conditions.** +10k normal, +10k recovery starts, +10k DART, +10k DAgger, seeds 0–4. Each seed collects its own extra data on 10 new backgrounds. Base data `v01mb` (20k), labels always clean PD steering, training from scratch.
  - Recovery starts: random node, offset U(−2.5, 2.5), heading U(−20°, 20°), 200 PD steps.
  - DART: PD steering + Gaussian noise (redrawn every 10 steps). σ chosen automatically before collection: the value in {0.1, 0.2, 0.3, 0.45, 0.6, 0.8} whose |CTE| 95th percentile on development nodes is closest to 2.0 → σ = 0.6 (`manifests/dart_sigma.json`).
  - DAgger: the v0.1 model drives 5k frames, retrain on base + 5k, that model drives 5k more. The model always drives (β = 0); PD labels every frame.
- **Predictions.** P1 recovery starts > normal, P2 DART > normal, P3 DAgger > normal, on recovery rate at the final nodes.
- **Verdict rule.** Bonferroni over three comparisons (1 − 0.05/3 intervals), two-stage bootstrap (blocks paired, seeds within condition). Correct: mean difference ≥ δ and lower bound > 0. Wrong: upper bound < 0, or the whole interval inside (−δ, +δ). Otherwise no verdict. Judged once, after all blocks.
- **δ and k** from a second development pilot with the v0.2 models: δ tried in order 0.10, 0.15, 0.20; smallest k in {6, 9, 12, 15, 18, 24} with power ≥ 0.8 for all three comparisons. Result: δ = 0.15, k = 12 (`results/blocks/pilot2_dev/choose_k.json`).
- **Known bias.** Checkpoints are chosen by validation MAE on centre-line driving, which favours the normal condition (against the predictions).

## 2026-12-12 22:41: v0.2 part 1 verdict

12 final blocks, 9,984 episodes, PD 100% in every block. All three predictions correct: +31.8 %p [22.7, 40.7], +40.4 [34.0, 47.1], +35.8 [27.0, 43.9] (98.3% intervals).

Block 9 stopped once (the simulator sent a 1×1 image) and was resumed on a new launch; the judgement merges the two parts into one block.

## 2026-12-12 23:55: part 2 becomes a main evaluation

Part 1's starts lay inside the range the recovery-start data was collected on, so it could not show that recovery was learned rather than memorised. Part 2 was designed **after** seeing part 1, at full scale: out-of-range starts, disturbances while driving, unseen tracks. v0.1 models are left out. Random steering noise was rejected as a disturbance because it is what DART trains on; image noise asks a different question.

## 2026-12-13 00:10: part 2 pre-registration (committed 00:03, before any part-2 episode)

- **A. Out-of-range starts.** Offset {±2.5, ±3, ±3.5} × heading {0°, ±20°, ±30°}, 30 cells, final nodes, 12 blocks.
- **B. Disturbances.** One lap from the centre. Pulse: steering forced to ±1 at steps 60, 160, 260 for 0.2 / 0.3 / 0.4 s, sides alternating; success = |CTE| < 1.0 held for 20 steps within 100 steps after the pulse ends. Bias: ±0.2 / 0.35 / 0.5 added to executed steering for the whole lap (side flips by block); success = lap completed. 12 blocks.
- **C. Unseen tracks.** The part-1 start grid plus laps on two tracks that pass a PD gate (PD recovers every start and completes every lap), tried in a fixed order. Cars are placed 0.5 higher on these tracks (they stick in the road surface otherwise). 4 blocks per track.
- **Predictions.** In each part, each of the three methods > +10k normal.
- **Rule.** As in part 1, δ = 0.15; Bonferroni within each part: A 0.05/3, B 0.05/6 (two metrics), C 0.05/3; 20,000 bootstrap draws.
- **Disturbance levels changed in smoke, before any real block (00:05).** Pulses of 0.5 and 0.75 s threw PD itself off track, and bias 0.3 was too easy, so the levels became 0.2/0.3/0.4 s and 0.2/0.35/0.5.

## 2026-12-13 01:10: all 30 out-of-range cells, judged on PD-recovered starts

The planned pre-filter (drop any cell PD failed on any development node) removed 15 of 30 cells, mostly because of one node, and left almost no right-side starts. Decision: run all 30 cells; the primary metric counts only starts that PD recovered from in the same block (`oor_pd_ok`); all-cell rates are reported outside the verdict family. The aborted 15-cell block was not judged; the new judging code was tested once on it and its verdict lines were seen (all correct). Nothing was changed afterwards.

## 2026-12-13 23:30: simulator hang

Block 7 of part A hung at launch for 9 h 44 min with no episodes; the watcher was only reading status lines. The block was restarted, and the watcher now kills a block after 15 minutes without a new episode.

## 2026-12-14 08:10: part 2 A verdict

646 PD-recovered starts. +10k normal 18.1%; recovery starts 48.1% (+30.0 [19.8, 40.9], correct); DAgger 76.3% (+58.2 [37.8, 75.7], correct); DART 98.7% (+80.5 [75.7, 85.6], correct). All 30 cells: 19.2 / 43.6 / 74.6 / 97.0%, PD 89.9%.

## 2026-12-14 10:50: disturbance pre-filter dropped (same logic as A)

The pre-filter kept no pulse level and only bias 0.2. All levels are run; the primary metrics count pulses PD got back from and bias laps PD completed in the same block. The pre-filtered run was not judged (the judging code was tested once on it; no verdict). The laptop lid was closed 08:41–10:39 and the machine slept; only blocks of the dropped run were affected.

## 2026-12-14 16:25: part 2 B verdict

64 of 108 pulses and 26 of 36 bias laps were PD successes. Pulse: normal 32.8%; recovery starts 60.9% (+28.1 [10.2, 50.6]); DAgger 70.9% (+38.1 [12.1, 69.8]); DART 97.0% (+64.2 [34.6, 91.1]), all correct. Bias: normal 10.8%; recovery starts 65.0% (+54.2 [10.8, 85.7], correct); DAgger 42.8% (+31.9 [−11.4, 75.0], no verdict); DART 90.8% (+80.0 [41.1, 100], correct). 99.2% intervals.

## 2026-12-14 20:30: track gate, battery sleep

minimonaco and warren passed the PD gate; thunderhill did not finish it in time. The machine slept on low battery 18:53–20:24; minimonaco block 1 overlapped it and was rerun (the partial block is kept, not judged).

## 2026-12-15 05:50: part 2 C verdict, part 2 complete

Recovery on both tracks: normal 32.6%; recovery starts 32.8% (+0.3 [−11.0, 11.1], wrong: inside ±15); DART 25.2% (−7.4 [−23.8, 5.5], no verdict); DAgger 21.9% (−10.7 [−28.9, 2.6], no verdict). PD 100% in all 8 blocks.

Interpretation, added after the verdict: on minimonaco most recovery failures are 10 s timeouts, not departures. Over 1,665 recovery episodes longer than 150 steps, the median CTE of the last 3 s is −1.87 to −1.91 for every method: all models follow the same line about 1.9 to the left of the node reference line, which likely does not match the visible lane. The pre-registered metric was kept. Warren failures are real departures (DART completed 0 of 40 laps).

## 2026-12-15: corrections

- **Part-1 rates.** Rates first reported for part 1 (60.5 / 92.0 / 99.95 / 95.7%) came from an exploratory summary that counted the resumed block 9 as two blocks. In the judgement's units they are 59.6 / 91.3 / 99.9 / 95.3%, v0.1 61.3%. Verdicts and differences are unchanged.
- **Lap length on new tracks.** A "lap" is 108 nodes on every track: one lap of the training track (215 units), about 36% of warren (144 of 395) and minimonaco (196 of 551).

## Demonstration videos (not evaluation)

Clips are single runs on a fresh background with representative seeds (normal s3, recovery starts s0, DART s1, DAgger s0). Starts were chosen from the evaluation data, and each caption gives the evaluation rate for that case. For the pulse clip, the first take (node 24, 0.3 s) separated nothing: at the second pulse PD left the track too; in evaluation there, PD got back from 2 of 12 pulses and left the track in all 4 laps. The pulse used in the video (node 81, 0.4 s, first pulse) is one where evaluation separates the methods: normal got back 1/20, DART 20/20, PD 4/4.

## 2026-12-15 (after publishing): system figure and CNN analyses

Added the system diagram and a figure of one frame passing through PilotNet. Ran two exploratory analyses after all verdicts, not pre-registered: VisualBackProp maps for the seed-0 model of each method on three held-out frames, and steering error against the expert on the seed-4 recovery-start frames by distance from the centre. All models respond to the lane lines and road edge; they differ in the steering they give. DAgger's large error on these frames despite its 95% recovery in test 1 is reported as is.

