"""Record raw showcase episodes for v0.2 videos (one sim launch = one background for every clip).

Not part of the evaluation: nothing here feeds a verdict. Starts were chosen from the final evaluation
(results/blocks/final) where the normal-data model failed in all 20 episodes (5 seeds x the 4 blocks that use
node 24) and each of the three other methods recovered in all 20. Each group uses the seed whose final recovery rate is closest to
its group mean (normal s3, recovery s0, DART s1, DAgger s0).

Usage: .venv/bin/python -m scripts.record_showcase [--out NAME]
Writes ~/portfolio-data/vision-driving/runs/showcase/<NAME>/<clip>.npz (frames, trace, pd_steer, meta)
and track.npz (centre nodes).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.envs.donkey import DonkeyClient
from src.envs.expert import PDExpert
from src.evaluation import protocol as P
from src.evaluation.evaluate import CNNPolicy, PDPolicy

DATA = Path("~/portfolio-data/vision-driving").expanduser()
MODELS = {"normal": "v02normal_s3", "recovery": "v02recovery_s0", "dart": "v02dart_s1", "dagger": "v02dagger_s0"}
COMPARE_STARTS = [(24, 2.0, -15.0), (48, 0.0, 15.0)]
AFTER_RECOVER, AFTER_OFFTRACK = 40, 15


def run(env, policy, node, lat, dyaw, kind, max_steps):
    obs = env.place(node, lat, dyaw)
    policy.reset()
    ref = PDExpert()
    frames, trace, pd_s = [], [], []
    hold, status, end_at, travelled, last = 0, None, None, 0.0, obs.progress
    for s in range(max_steps):
        steer = policy(obs)
        frames.append(obs.image)
        pd_s.append(ref.steer(obs.cte))
        trace.append((obs.cte, obs.yaw_err, steer, obs.pos[0], obs.pos[1], obs.speed))
        obs, ok = env.step(steer, P.THROTTLE)
        if not ok:
            status = status or "no_telemetry"
            break
        dp = (obs.progress - last) % env.total_nodes
        travelled += dp if dp < 5 else 0
        last = obs.progress
        if status is None:
            if abs(obs.cte) > P.OFFTRACK_CTE:
                status, end_at = f"offtrack@{s + 1}", s + 1 + AFTER_OFFTRACK
            elif kind == "recovery":
                hold = hold + 1 if abs(obs.cte) < P.RECOVER_CTE else 0
                if hold >= P.RECOVER_HOLD:
                    status, end_at = f"recovered@{s + 1 - P.RECOVER_HOLD}", s + 1 + AFTER_RECOVER
            elif travelled >= P.LAP_NODES:
                status, end_at = f"completed@{s + 1}", s + 1
        if end_at is not None and s + 1 >= end_at:
            break
    frames.append(obs.image)
    pd_s.append(ref.steer(obs.cte))
    trace.append((obs.cte, obs.yaw_err, np.nan, obs.pos[0], obs.pos[1], obs.speed))
    return np.stack(frames), np.array(trace, np.float32), np.array(pd_s, np.float32), status or "timeout"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="v02")
    args = ap.parse_args()
    out = DATA / "runs" / "showcase" / args.out
    out.mkdir(parents=True, exist_ok=True)
    pols = {g: CNNPolicy(str(DATA / "runs" / m / "best.pt")) for g, m in MODELS.items()}
    pols["pd"] = PDPolicy()
    env = DonkeyClient()
    try:
        bg = env.bg_signature(save_png=str(out / "bg.png"))
        np.savez(out / "track.npz", nodes=np.asarray(env.nodes))
        clips = [(f"cmp_{P.start_id(*st)}_{g}", g, st, "recovery", P.RECOVER_MAX_STEPS + 40)
                 for st in COMPARE_STARTS for g in ("normal", "recovery", "dart", "dagger", "pd")]
        clips += [("lap_dart_n024", "dart", (24, 0.0, 0.0), "completion", 420)]
        clips += [(f"lap_normal_n062_try{i}", "normal", (62, 0.0, 0.0), "completion", 420) for i in range(3)]
        log = []
        for name, g, (n, lat, y), kind, mx in clips:
            t = time.perf_counter()
            fr, tr, pd_s, status = run(env, pols[g], n, lat, y, kind, mx)
            meta = {"clip": name, "group": g, "model": MODELS.get(g, "pd"), "node": n, "lat": lat, "dyaw": y,
                    "kind": kind, "status": status, "steps": len(tr) - 1, "bg": bg}
            np.savez_compressed(out / f"{name}.npz", frames=fr, trace=tr, pd_steer=pd_s, meta=json.dumps(meta))
            log.append(meta)
            print(f"{name}: {status}, {len(tr) - 1} steps, {time.perf_counter() - t:.0f}s", flush=True)
        (out / "clips.json").write_text(json.dumps(log, indent=1))
    finally:
        env.close()


if __name__ == "__main__":
    main()
