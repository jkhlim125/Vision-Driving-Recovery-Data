#!/bin/zsh
# Watch the part-2 queue. Exits (one notification) on a failure/judgement/end line, on queue exit, or after
# restarting a stalled block: no new episode for 15 min while a block process runs -> kill it (queue retries once).
cd "$(dirname $0)/.."
n0=$(wc -l < logs/p2_status.txt)
while true; do
  n=$(wc -l < logs/p2_status.txt)
  if (( n > n0 )); then
    new=$(tail -n $((n - n0)) logs/p2_status.txt); n0=$n
    echo "$new" | grep -qE "FAILED|STOP|SKIP|retry|judged|dropped|done" && { echo "$new"; exit 0; }
  fi
  pgrep -f "scripts/queue_p2.sh" >/dev/null || { echo "QUEUE PROCESS GONE"; tail -3 logs/p2_status.txt; exit 1; }
  pid=$(pgrep -f "src.evaluation.p2 block" | head -1)
  if [[ -n $pid ]]; then
    f=$(ls -t results/blocks/p2*/block*/episodes.jsonl results/blocks/p2*/block*/block.json 2>/dev/null | head -1)
    age=$(( $(date +%s) - $(stat -f %m "$f") ))
    if (( age > 900 )); then
      echo "$(date '+%m-%d %H:%M') STALL: no new episode for $((age / 60)) min ($f), killing block pid $pid"
      kill $pid; sleep 3; pkill -f "donkey_sim.app/Contents/MacOS/donkey_sim"
      exit 0
    fi
  fi
  sleep 60
done
