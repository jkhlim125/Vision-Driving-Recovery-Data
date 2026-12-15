#!/bin/zsh
# v0.2 main evaluation part 2 (outside the training range). Rules: predictions_p2.json, docs/run-log.md 2026-12-13.
#   A  12 blocks x all 30 out-of-range cells (PD runs alongside) -> judge A
#   B  calibrate-dist (PD, dev nodes) -> 12 blocks pulse/bias -> judge B
#   C  gate tracks in the pre-registered order, first two that pass -> 4 blocks each -> judge C
# Resumable: finished calibrations and episodes are skipped. A block that crashes is retried once (new launch).
# Run: caffeinate -i zsh scripts/queue_p2.sh >> logs/p2_queue.out 2>&1
cd "$(dirname $0)/.."
PY=.venv/bin/python
D=~/portfolio-data/vision-driving
ST=logs/p2_status.txt
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a $ST; }

M=()
for c in normal recovery dart dagger; do for s in 0 1 2 3 4; do M+=(--model v02${c}_s$s=$D/runs/v02${c}_s$s/best.pt); done; done
M+=(--model pd=pd)

blk() {  # part tag block [env]
  local env=()
  [[ -n "$4" ]] && env=(--env $4)
  for try in 1 2; do
    $PY -m src.evaluation.p2 block --part $1 --tag $2 --block $3 $env "${M[@]}" >> logs/p2_$1.log 2>&1 && return 0
    say "retry $2 block $3 (try $try failed)"
    pkill -f "donkey_sim.app/Contents/MacOS/donkey_sim"; sleep 5
  done
  return 1
}

# ---- A
for (( b = 0; b < 12; b++ )); do
  say "A block $b / 12"
  blk A p2a_oor30 $b || { say "FAILED A block $b"; exit 1; }
done
$PY -m src.evaluation.p2_rules --family A --tags p2a_oor30 >> logs/p2_judge.log 2>&1 && say "A judged" || say "FAILED judge A"

# ---- B
if [[ ! -f manifests/p2_dist.json ]]; then
  say "B calibrate-dist"
  $PY -m src.evaluation.p2 calibrate-dist >> logs/p2_B.log 2>&1 || { say "SKIP B: no disturbance level passes PD"; }
fi
if [[ -f manifests/p2_dist.json ]]; then
  for (( b = 0; b < 12; b++ )); do
    say "B block $b / 12"
    blk B p2b_dist6 $b || { say "FAILED B block $b"; exit 1; }
  done
  $PY -m src.evaluation.p2_rules --family B --tags p2b_dist6 >> logs/p2_judge.log 2>&1 && say "B judged" || say "FAILED judge B"
fi

# ---- C
TRACKS=(donkey-minimonaco-track-v0 donkey-thunderhill-track-v0 donkey-warren-track-v0 donkey-roboracingleague-track-v0
        donkey-avc-sparkfun-v0 donkey-waveshare-v0 donkey-circuit-launch-track-v0 donkey-mountain-track-v0
        donkey-warehouse-v0 donkey-generated-roads-v0)
USED=()
for t in $TRACKS; do
  (( ${#USED} >= 2 )) && break
  if [[ ! -f manifests/p2_track_$t.json ]]; then
    say "C gate $t"
    ( $PY -m src.evaluation.p2 gate-track $t >> logs/p2_C.log 2>&1 ) &
    pid=$!; ( sleep 900; kill $pid 2>/dev/null ) & w=$!
    wait $pid; kill $w 2>/dev/null
    pkill -f "donkey_sim.app/Contents/MacOS/donkey_sim"; sleep 5
  fi
  if [[ -f manifests/p2_track_$t.json ]] && grep -q '"pass": true' manifests/p2_track_$t.json; then
    USED+=($t)
  else
    say "C track $t not used (gate failed or timed out)"
  fi
done
if (( ${#USED} == 0 )); then say "C dropped: no track passed the gate"; say "done"; exit 0; fi
TAGS=""
for t in $USED; do
  tag=p2c_${${t#donkey-}%-v0}
  TAGS="$TAGS,$tag"
  for (( b = 0; b < 4; b++ )); do
    say "C $t block $b / 4"
    blk C $tag $b $t || { say "FAILED C $t block $b"; exit 1; }
  done
done
$PY -m src.evaluation.p2_rules --family C --tags ${TAGS#,} >> logs/p2_judge.log 2>&1 && say "C judged" || say "FAILED judge C"
say "done"
