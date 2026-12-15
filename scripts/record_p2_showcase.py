"""Record raw clips for the v0.2 part-2 videos (outside the training range). Not part of the evaluation.

One sim launch per track (the background changes every launch, so a clip can differ from the evaluation rate of
that start; each clip's status is written to clips.json and shown in the video, never picked by outcome).
Models: the same representative seeds as scripts/record_showcase.py.

  --track train      out-of-range start n081 lat +3 yaw +20 (the start of p2_oor_paths.png), all methods + PD;
                     a pulse lap (0.4 s, node 81; the video shows the first pulse) and a bias lap (0.35, node 90) for normal and DART (+ PD)
  --track warren | minimonaco   one 108-node drive (the protocol's lap; ~36% of these tracks) from node 0 for normal and DART (+ PD), place_lift 0.5 as in part 2 C

Usage: .venv/bin/python -m scripts.record_p2_showcase --track train [--out v02_p2]
Writes ~/portfolio-data/vision-driving/runs/showcase/<out>/<clip>.npz and clips_<track>.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.envs.donkey import DonkeyClient
from src.envs.expert import PDExpert
from src.evaluation import p2
from src.evaluation import protocol as P
from src.evaluation.evaluate import CNNPolicy, PDPolicy
from scripts.record_showcase import MODELS, run

DATA = Path("~/portfolio-data/vision-driving").expanduser()
TRACKS = {"train": None, "warren": "donkey-warren-track-v0", "minimonaco": "donkey-minimonaco-track-v0"}
OOR_START = (81, 3.0, 20.0)
PULSE_NODE, PULSE_LEVEL = 81, 0.4   # first pulse in evaluation: normal back 1/20, DART 20/20, PD 4/4
# (12-15: a first take at node 24 / 0.3 s is kept on disk; its 2nd pulse threw PD off as well, 8/12 PD misses there)
BIAS_NODE, BIAS_LEVEL = 90, 0.35


def disturbed(env, policy, node, mode, level, side=1):
    """Same disturbance as p2.run_disturbed_lap, plus camera frames. trace columns as record_showcase
    (cte, yaw_err, executed steer, x, y, speed); extra arrays: model steer and pulse-on flag."""
    obs = env.place(node, 0.0, 0.0)
    policy.reset()
    ref = PDExpert()
    n_pulse = int(round(level * 20)) if mode == "pulse" else 0
    sched = {a: (side if i % 2 == 0 else -side) for i, a in enumerate(p2.PULSE_AT)} if mode == "pulse" else {}
    frames, trace, pd_s, model_s, on = [], [], [], [], []
    travelled, last, status, active_until, active_side, end_at = 0.0, obs.progress, None, -1, 0, None
    for s in range(int(P.LAP_MAX_SEC * 25)):
        m = policy(obs)
        if s in sched:
            active_until, active_side = s + n_pulse, sched[s]
        pulse = s < active_until
        ex = float(active_side) if pulse else float(np.clip(m + (side * level if mode == "bias" else 0.0), -1, 1))
        frames.append(obs.image)
        pd_s.append(ref.steer(obs.cte))
        model_s.append(m)
        on.append(pulse)
        trace.append((obs.cte, obs.yaw_err, ex, obs.pos[0], obs.pos[1], obs.speed))
        obs, ok = env.step(ex, P.THROTTLE)
        if not ok:
            status = status or "no_telemetry"
            break
        dp = (obs.progress - last) % env.total_nodes
        travelled += dp if dp < 5 else 0
        last = obs.progress
        if status is None:
            if abs(obs.cte) > P.OFFTRACK_CTE:
                status, end_at = f"offtrack@{s + 1}", s + 16
            elif travelled >= P.LAP_NODES:
                status, end_at = f"completed@{s + 1}", s + 1
        if end_at is not None and s + 1 >= end_at:
            break
    frames.append(obs.image)
    pd_s.append(ref.steer(obs.cte))
    model_s.append(np.nan)
    on.append(False)
    trace.append((obs.cte, obs.yaw_err, np.nan, obs.pos[0], obs.pos[1], obs.speed))
    return (np.stack(frames), np.array(trace, np.float32), np.array(pd_s, np.float32),
            np.array(model_s, np.float32), np.array(on), status or "timeout")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=list(TRACKS), required=True)
    ap.add_argument("--out", default="v02_p2")
    ap.add_argument("--only", default="", help="record only clips whose name starts with this")
    a = ap.parse_args()
    out = DATA / "runs" / "showcase" / a.out
    out.mkdir(parents=True, exist_ok=True)
    pols = {g: CNNPolicy(str(DATA / "runs" / m / "best.pt")) for g, m in MODELS.items()}
    pols["pd"] = PDPolicy()
    env_id = TRACKS[a.track]
    env = DonkeyClient(env_id=env_id, place_lift=p2.PLACE_LIFT) if env_id else DonkeyClient()
    try:
        bg = env.bg_signature(save_png=str(out / f"bg_{a.track}.png"))
        np.savez(out / f"track_{a.track}.npz", nodes=np.asarray(env.nodes))
        if a.track == "train":
            n, lat, y = OOR_START
            clips = [(f"oor_{p2.sid(n, lat, y)}_{g}", g, ("start", n, lat, y))
                     for g in ("normal", "recovery", "dagger", "dart", "pd")]
            clips += [(f"pulse{PULSE_LEVEL}_n{PULSE_NODE:03d}_{g}", g, ("pulse", PULSE_NODE, PULSE_LEVEL))
                      for g in ("normal", "dart", "pd")]
            clips += [(f"bias{BIAS_LEVEL}_n{BIAS_NODE:03d}_{g}", g, ("bias", BIAS_NODE, BIAS_LEVEL))
                      for g in ("normal", "dart", "pd")]
        else:
            clips = [(f"lap_{a.track}_n000_{g}", g, ("lap", 0)) for g in ("normal", "dart", "pd")]
        clips = [c for c in clips if c[0].startswith(a.only)]
        log = []
        for name, g, spec in clips:
            t = time.perf_counter()
            extra = {}
            if spec[0] == "start":
                fr, tr, pd_s, status = run(env, pols[g], spec[1], spec[2], spec[3], "recovery", P.RECOVER_MAX_STEPS + 40)
                meta = {"node": spec[1], "lat": spec[2], "dyaw": spec[3], "kind": "oor"}
            elif spec[0] == "lap":
                fr, tr, pd_s, status = run(env, pols[g], spec[1], 0.0, 0.0, "completion", 1200)
                meta = {"node": spec[1], "lat": 0.0, "dyaw": 0.0, "kind": "completion"}
            else:
                fr, tr, pd_s, ms, on, status = disturbed(env, pols[g], spec[1], spec[0], spec[2])
                extra = {"model_steer": ms, "pulse_on": on}
                meta = {"node": spec[1], "lat": 0.0, "dyaw": 0.0, "kind": spec[0], "level": spec[2], "side": 1}
            meta.update({"clip": name, "group": g, "model": MODELS.get(g, "pd"), "status": status,
                         "steps": len(tr) - 1, "bg": bg, "track": a.track})
            np.savez_compressed(out / f"{name}.npz", frames=fr, trace=tr, pd_steer=pd_s, meta=json.dumps(meta), **extra)
            log.append(meta)
            print(f"{name}: {status}, {len(tr) - 1} steps, {time.perf_counter() - t:.0f}s", flush=True)
        (out / f"clips_{a.track}{'_' + a.only if a.only else ''}.json").write_text(json.dumps(log, indent=1))
    finally:
        env.close()


if __name__ == "__main__":
    main()
