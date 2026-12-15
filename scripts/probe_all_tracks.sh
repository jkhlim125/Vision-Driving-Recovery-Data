#!/bin/zsh
# Probe every non-training DonkeySim track, one process each (see scripts/probe_tracks.py).
cd "$(dirname $0)/.."
for t in donkey-minimonaco-track-v0 donkey-thunderhill-track-v0 donkey-warren-track-v0 donkey-roboracingleague-track-v0 \
         donkey-avc-sparkfun-v0 donkey-waveshare-v0 donkey-circuit-launch-track-v0 donkey-mountain-track-v0 \
         donkey-warehouse-v0 donkey-generated-roads-v0; do
  .venv/bin/python -m scripts.probe_tracks $t 2>&1 | grep -v Warn | grep "^donkey" || echo "$t FAILED_OR_TIMEOUT"
  pkill -f "donkey_sim.app/Contents/MacOS/donkey_sim"; sleep 3
done
