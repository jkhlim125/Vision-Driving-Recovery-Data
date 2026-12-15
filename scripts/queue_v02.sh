#!/bin/zsh
# v0.2 queue (docs/run-docs/run-log.md 2026-12-11 17:30 pre-registration, predictions.json):
#   0) DART noise calibration on dev nodes
#   1) per seed 0..4: added data, 10 sessions x 1000 frames each on fresh backgrounds
#        normal, recovery-start, DART; DAgger = 5k driven by v01mb_sK, retrain, 5k driven by the retrained model
#   2) train 20 models from scratch on v01mb_normal (20k) + the condition's 10k
#   3) second dev pilot: 6 dev blocks x (20 v0.2 models + PD)
#   4) choose (delta, k) by the fixed rule; none -> stop (exit 3) and re-plan with the user
#   5) final evaluation: k final blocks x (20 v0.2 + 5 v01mb + PD), then judge P1-P3 once
# Every step skips finished work (block_eval resumes unfinished blocks itself), so re-running resumes.  Run from repo root:
#   caffeinate -i zsh scripts/queue_v02.sh > logs/v02_queue.out 2>&1
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
D=~/portfolio-data/vision-driving
ST=logs/v02_status.txt
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a $ST; }
nsess() { python3 -c "import json,os;p='manifests/$1.json';print(len(json.load(open(p))['sessions']) if os.path.exists(p) else 0)"; }

collect() {  # name expected-sessions args...
  local name=$1 want=$2; shift 2
  if [[ $(nsess $name) -ge $want ]]; then return 0; fi
  say "collect $name"
  $PY -m scripts.collect_v02 --name $name --sessions $want "$@" >> logs/v02_collect.log 2>&1 || { say "FAILED collect $name"; exit 1; }
  [[ $(nsess $name) -ge $want ]] || { say "FAILED collect $name: $(nsess $name) sessions"; exit 1; }
}
train() {  # run data seed
  if [[ -f $D/runs/$1/best.pt && -f results/$1/curve.csv ]]; then return 0; fi
  say "train $1"
  $PY -m src.training.train_bc --data $2 --run $1 --seed $3 >> logs/v02_train.log 2>&1 || { say "FAILED train $1"; exit 1; }
}

say "start (commit $(git rev-parse --short HEAD))"
say "calibrate dart"
$PY -m scripts.calibrate_dart >> logs/v02_calib.log 2>&1 || { say "FAILED calibrate"; exit 1; }
SIGMA=$(python3 -c "import json;print(json.load(open('manifests/dart_sigma.json'))['sigma'])")
say "dart sigma $SIGMA"

for s in 0 1 2 3 4; do
  collect v02_normal_s$s 10 --mode normal --seed $s
  collect v02_recovery_s$s 10 --mode recovery --seed $s
  collect v02_dart_s$s 10 --mode dart --seed $s --sigma $SIGMA
  collect v02_dagger_r1_s$s 5 --mode dagger --seed $s --policy $D/runs/v01mb_s$s/best.pt
  train v02daggerr1_s$s v01mb_normal,v02_dagger_r1_s$s $s
  collect v02_dagger_r2_s$s 5 --mode dagger --seed $((s + 100)) --policy $D/runs/v02daggerr1_s$s/best.pt
  train v02normal_s$s v01mb_normal,v02_normal_s$s $s
  train v02recovery_s$s v01mb_normal,v02_recovery_s$s $s
  train v02dart_s$s v01mb_normal,v02_dart_s$s $s
  train v02dagger_s$s v01mb_normal,v02_dagger_r1_s$s,v02_dagger_r2_s$s $s
done

V02=()
for c in normal recovery dart dagger; do for s in 0 1 2 3 4; do V02+=(--model v02${c}_s$s=$D/runs/v02${c}_s$s/best.pt); done; done
for b in 0 1 2 3 4 5; do
  say "pilot2 block $b"
  $PY -m src.evaluation.block_eval --tag pilot2_dev --split dev --block $b "${V02[@]}" --model pd=pd >> logs/v02_pilot2.log 2>&1 \
    || { say "FAILED pilot2 block $b"; exit 1; }
done
$PY -m src.evaluation.analyze_blocks --tag pilot2_dev >> logs/v02_analyse.log 2>&1

say "choose k"
$PY -m src.evaluation.v02_rules choose-k --tag pilot2_dev >> logs/v02_analyse.log 2>&1
rc=$?
if [[ $rc -eq 3 ]]; then say "STOP: no (delta, k) reaches power 0.8 - re-plan with the user"; exit 3; fi
[[ $rc -eq 0 ]] || { say "FAILED choose k"; exit 1; }
K=$(python3 -c "import json;print(json.load(open('results/blocks/pilot2_dev/choose_k.json'))['chosen']['k'])")
DELTA=$(python3 -c "import json;print(json.load(open('results/blocks/pilot2_dev/choose_k.json'))['chosen']['delta'])")
say "chosen k=$K delta=$DELTA"

V01=()
for s in 0 1 2 3 4; do V01+=(--model v01mb_s$s=$D/runs/v01mb_s$s/best.pt); done
for (( b = 0; b < K; b++ )); do
  say "final block $b / $K"
  $PY -m src.evaluation.block_eval --tag final --split final --block $b "${V02[@]}" "${V01[@]}" --model pd=pd >> logs/v02_final.log 2>&1 \
    || { say "FAILED final block $b"; exit 1; }
done
say "analyse final"
$PY -m src.evaluation.analyze_blocks --tag final >> logs/v02_analyse.log 2>&1 || { say "FAILED analyse final"; exit 1; }
$PY -m src.evaluation.v02_rules judge --tag final --delta $DELTA >> logs/v02_analyse.log 2>&1 || { say "FAILED judge"; exit 1; }
say "done"
