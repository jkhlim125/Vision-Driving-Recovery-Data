"""Probe other DonkeySim tracks for the unseen-track check (follow-up (c)). Not an evaluation.

For each track: launch, read node map, place the car at a few nodes (centre and +/-2 offset) and let the PD
expert drive; report node count/spacing, own-CTE at placement, PD lap progress and off-track events.
Usage: .venv/bin/python -m scripts.probe_tracks [env_id ...]
"""
import json
import signal
import sys
import time

import numpy as np

from src.envs.donkey import DonkeyClient
from src.envs.expert import PDExpert

TRACKS = ["donkey-minimonaco-track-v0", "donkey-thunderhill-track-v0", "donkey-warren-track-v0", "donkey-roboracingleague-track-v0",
          "donkey-avc-sparkfun-v0", "donkey-waveshare-v0", "donkey-circuit-launch-track-v0",
          "donkey-mountain-track-v0", "donkey-warehouse-v0", "donkey-generated-roads-v0"]


def drive(env, node, lat, steps):
    obs = env.place(node, lat, 0.0)
    pd = PDExpert()
    c0, prog0, travelled, last, maxc = obs.cte, obs.progress, 0.0, obs.progress, 0.0
    for s in range(steps):
        obs, ok = env.step(pd.steer(obs.cte), pd.throttle)
        if not ok:
            return {"status": "no_telemetry", "step": s}
        dp = (obs.progress - last) % env.total_nodes
        travelled += dp if dp < 5 else 0
        last = obs.progress
        maxc = max(maxc, abs(obs.cte))
        if abs(obs.cte) > 4.0:
            return {"status": "offtrack", "step": s, "cte0": round(c0, 2), "nodes": round(travelled, 1)}
    return {"status": "ok", "cte0": round(c0, 2), "nodes": round(travelled, 1), "max_abs_cte": round(maxc, 2),
            "final_abs_cte": round(abs(obs.cte), 2)}


def main():
    """One track per process (a stuck scene load cannot block the rest): run with a single env id,
    results are appended to logs/probe_tracks.jsonl."""
    signal.alarm(240)
    out = {}
    for tid in sys.argv[1:2]:
        t = time.perf_counter()
        try:
            env = DonkeyClient(env_id=tid, place_lift=0.5)
        except Exception as e:  # noqa: BLE001
            out[tid] = {"error": repr(e)[:200]}
            print(tid, out[tid], flush=True)
            continue
        try:
            n = env.total_nodes
            sp = np.linalg.norm(np.diff(np.vstack([env.nodes, env.nodes[:1]]), axis=0), axis=1)
            r = {"nodes": n, "spacing_med": round(float(np.median(sp)), 2), "spacing_max": round(float(sp.max()), 2),
                 "closed_gap": round(float(sp[-1]), 2)}
            r["runs"] = [dict(node=k, lat=lat, **drive(env, k, lat, 400)) for k in (0, n // 3, 2 * n // 3) for lat in (0.0, 2.0)]
            out[tid] = r
        except Exception as e:  # noqa: BLE001
            out[tid] = {"error": repr(e)[:200]}
        finally:
            env.close()
        print(tid, json.dumps(out[tid]), f"{time.perf_counter() - t:.0f}s", flush=True)
        time.sleep(2)
    with open("logs/probe_tracks.jsonl", "a") as f:
        for k, v in out.items():
            f.write(json.dumps({"track": k, **v}) + "\n")


if __name__ == "__main__":
    main()
