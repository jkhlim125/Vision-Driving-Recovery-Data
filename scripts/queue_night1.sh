#!/bin/zsh
# Night 1 of the evaluation overhaul (docs/run-log.md 2026-12-11):
#   1) collect v01mb_normal: 20 sessions x 1000 frames, fresh sim (= new background) per session
#   2) train v01mb_s0..s4 (PilotNet, same settings as v01)
#   3) pilot: 6 dev blocks, each = one sim launch evaluating 5 new + 3 old (one-background) models + PD
#   4) analyse: variance components and k (blocks) for v0.2
# Every step skips work that is already done, so re-running this script resumes after an interruption.
# Run from repo root:  caffeinate -i zsh scripts/queue_night1.sh
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
D=~/portfolio-data/vision-driving
ST=logs/night1_status.txt
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a $ST; }

say "start (commit $(git rev-parse --short HEAD))"
say "collect v01mb_normal"
$PY -m scripts.collect --name v01mb_normal --sessions 20 --frames 1000 >> logs/night1_collect.log 2>&1 \
  || { say "FAILED collect"; exit 1; }
n=$(python3 -c "import json;print(len(json.load(open('manifests/v01mb_normal.json'))['sessions']))")
[[ $n -eq 20 ]] || { say "FAILED collect: $n sessions"; exit 1; }

for s in 0 1 2 3 4; do
  if [[ -f $D/runs/v01mb_s$s/best.pt && -f results/v01mb_s$s/curve.csv ]]; then say "train v01mb_s$s already done"; continue; fi
  say "train v01mb_s$s"
  $PY -m src.training.train_bc --data v01mb_normal --run v01mb_s$s --seed $s >> logs/night1_train.log 2>&1 \
    || { say "FAILED train v01mb_s$s"; exit 1; }
done

models=()
for s in 0 1 2 3 4; do models+=(--model v01mb_s$s=$D/runs/v01mb_s$s/best.pt); done
for s in 0 1 2; do models+=(--model v01_s$s=$D/runs/v01_s$s/best.pt); done
models+=(--model pd=pd)
for b in 0 1 2 3 4 5; do
  say "pilot block $b"
  $PY -m src.evaluation.block_eval --tag pilot_dev --split dev --block $b "${models[@]}" >> logs/night1_pilot.log 2>&1 \
    || { say "FAILED pilot block $b"; exit 1; }
done

say "analyse"
$PY -m src.evaluation.analyze_blocks --tag pilot_dev --power v01mb --vs v01 >> logs/night1_analyse.log 2>&1 \
  || { say "FAILED analyse"; exit 1; }
say "done"
