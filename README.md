# Vision Driving Recovery Data

**Portfolio page:** https://jkhlim125.github.io/project-driving.html

Recovery data for a camera-only driving CNN (PilotNet): four ways of adding the same 10,000 training frames, compared on how well the model recovers after drifting off the lane. Tested in the DonkeySim simulator on starts, disturbances and tracks outside its training data, with every verdict rule fixed before the evaluation.

**Links:** [Detailed results](docs/v0.2/README.md) · [Run log](docs/run-log.md) · [v0.1 baseline](docs/v0.1/README.md) · [Release: models and videos](../../releases/tag/v0.2)

![Same start, four models](docs/v0.2/figures/same_start_compare.gif)

*Same start (2 right of centre, 15° toward it), four models. In evaluation at this start: +10k normal 0/20, the other three 20/20 each.*

## Highlights

- **Off-centre data teaches recovery on the training track.** Inside the practised range, recovery rises from 59.6% (+10k normal) to 91–100% with recovery starts, DAgger or DART.
- **Outside the practised range the methods separate:** recovery starts 48%, DAgger 76%, DART 99%, against 18% for +10k normal.
- **None helps on unseen tracks** (22–33% vs 33%). The data fixes where the car is, not what the scene looks like.
- **Low steering error on held-out frames does not mean good driving.** The +10k normal models have the lowest error and recover worst.

## Credit

- Personal project. I designed the questions, experiments and evaluation, and did the analysis. That included redesigning the evaluation after finding that one run per checkpoint was unreliable (6/6 laps in one run, 0/6 in another).
- External: DonkeySim and [gym-donkeycar](https://github.com/tawnkramer/gym-donkeycar) (MIT); PilotNet (Bojarski et al. 2016); DAgger (Ross et al. 2011) and DART (Laskey et al. 2017). This compares published methods; it is not a new method.
- Code under the MIT License.

## Result

| Test (metric) | +10k normal | +10k recovery starts | +10k DAgger | +10k DART |
|---|---|---|---|---|
| 1. Starts inside the training range (recovered) | 59.6% | 91.3% ✓ | 95.3% ✓ | 99.9% ✓ |
| 2. Starts outside the range (recovered) | 18.1% | 48.1% ✓ | 76.3% ✓ | 98.7% ✓ |
| 3a. Steering pulse (back in lane) | 32.8% | 60.9% ✓ | 70.9% ✓ | 97.0% ✓ |
| 3b. Steering bias (lap completed) | 10.8% | 65.0% ✓ | 42.8% – | 90.8% ✓ |
| 4. Unseen tracks (recovered) | 32.6% | 32.8% ✗ | 21.9% – | 25.2% – |

*Prediction in every row: the method beats +10k normal. ✓ correct, ✗ wrong, – no verdict. Tests 2–3 count only the cases the PD expert itself survived. Intervals and all figures: [detailed results](docs/v0.2/README.md).*

![All tests at a glance](docs/v0.2/figures/v02_overview.png)

*Left to right: further from what the models practised. Dot = one seed in one block, bar = mean, whisker = 95% interval.*

The data explains the ranking: recovery-start frames stop at 2.5 from the centre, where that method collapses, while DAgger and DART frames reach the farther starts ([figure](docs/v0.2/README.md#why-the-methods-rank-this-way)).

## Method

![System: collect, train, evaluate, judge](docs/v0.2/figures/system.svg)

*Solid boxes were built for this project; dashed ones are external.*

- **Model:** PilotNet turns one 160×120 camera frame into one steering value (5 convolutional and 4 fully connected layers, 252k parameters). It never sees the distance from the centre, the map or earlier frames, so it can steer back only from scenes like those it was trained on ([one frame through it](docs/v0.2/README.md#the-system-and-the-model)).
- **Training:** from scratch, mean squared error to the expert's steering, on 14k base frames + 10k extra; 5 seeds per condition.
- **Expert:** a PD controller on the true distance from the centre (CTE). It labels every saved frame.
- **Extra data:** the expert drives the centre again (control), returns from random off-centre starts, drives with steering noise (DART), or labels while the model drives (DAgger).
- **Recovery:** back within 0.5 of the centre, held for 1 s, within 10 s, without leaving the track (|CTE| > 4).
- **Blocks:** the background changes on every launch, so each block is one launch with all models on the same starts. 12 blocks, set by a power analysis.
- **Verdict (pre-registered in [`predictions.json`](predictions.json), [`predictions_p2.json`](predictions_p2.json)):** correct if the difference is ≥ 15 %p and its interval excludes 0; wrong if the interval is below 0 or inside ±15 %p; otherwise no verdict.

## Run

M1 MacBook, Python 3.11. Simulator: `DonkeySimMac.zip` from the [gym-donkeycar v25.10.06 release](https://github.com/tawnkramer/gym-donkeycar/releases/tag/v25.10.06), unzipped into `~/portfolio-data/vision-driving/sim/v25.10.06/`.

```bash
uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python -r requirements.lock

# re-check the verdicts from the committed records (no simulator, a few minutes)
.venv/bin/python -m src.evaluation.v02_rules judge --tag final --delta 0.15
.venv/bin/python -m src.evaluation.p2_rules --family A --tags p2a_oor30
.venv/bin/python -m src.evaluation.p2_rules --family B --tags p2b_dist6
.venv/bin/python -m src.evaluation.p2_rules --family C --tags p2c_minimonaco-track,p2c_warren-track

# re-run everything, one simulator at a time (~3.5 h, ~29 h, ~53 h)
zsh scripts/queue_night1.sh && zsh scripts/queue_v02.sh && zsh scripts/queue_p2.sh
```

## Layout

```
src/               simulator client, PD expert, PilotNet, training, evaluation and verdict rules
scripts/           data collection, run queues, figures, videos, exploratory CNN analyses
manifests/         per-session collection records, DART sigma, track gate
predictions*.json  pre-registered predictions and verdict rules
results/blocks/    every evaluation episode (jsonl) and the judgement files
results/saliency/  exploratory CNN analyses (no verdict)
docs/              detailed results, v0.1, run log
```

## Limits

- One simulator, one scripted expert, slow driving. Not tested on a real car.
- The second evaluation (tests 2–4) was designed after the first verdicts; two of its choices changed mid-run ([run log](docs/run-log.md)).
- DART's noise resembles the disturbances in test 3, and it uses one untuned noise level.
- Unseen tracks: two tracks, four blocks each.
- Checkpoints are chosen by validation error on centre-line driving, which favours the control.
