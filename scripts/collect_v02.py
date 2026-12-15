"""v0.2 added-data collection: one (condition, seed) = `sessions` x `frames`, fresh sim (= new background) per session.

Usage (from repo root):
  .venv/bin/python -m scripts.collect_v02 --mode normal   --seed 0 --name v02_normal_s0
  .venv/bin/python -m scripts.collect_v02 --mode recovery --seed 0 --name v02_recovery_s0
  .venv/bin/python -m scripts.collect_v02 --mode dart     --seed 0 --name v02_dart_s0 --sigma 0.3
  .venv/bin/python -m scripts.collect_v02 --mode dagger   --seed 0 --name v02_dagger_r1_s0 --policy <ckpt> --sessions 5

Every frame is labelled with the clean PD steering for the state in that frame (privileged CTE). What differs is who
drives, i.e. which states get visited (docs/run-log.md 2026-12-11 v0.2 plan):
  normal   : PD drives from the centre line (control: no off-centre states on purpose)
  recovery : placed at a random node (> 3 nodes from any eval node), lateral offset U(-2.5, 2.5), heading U(-20, 20) deg,
             PD drives 200 steps (~10 s) back; repeated until the session has `frames` frames
  dart     : PD steering + Gaussian noise held for HOLD steps is executed; label = PD steering before noise
  dagger   : the model being trained drives (beta = 0, PD never drives); label = PD steering
If |CTE| > 4 (off track) during normal/dart/dagger, the car is put back on the centre line at the nearest node and
driving continues (count stored as `resets`). In recovery mode an off-track ends that placement.
Writes ~/portfolio-data/vision-driving/raw/<name>/s<k>/{*.jpg, labels.csv, bg.png} and manifests/<name>.json; resumes.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

from PIL import Image

from scripts.collect import allowed_start_nodes
from src.envs.donkey import DonkeyClient
from src.envs.expert import KD, KP, THROTTLE, PDExpert
from src.evaluation import protocol as P
from src.evaluation.evaluate import git_commit

ROOT = Path(__file__).resolve().parents[1]
RAW = Path("~/portfolio-data/vision-driving/raw").expanduser()
REC_LAT, REC_YAW, REC_STEPS = 2.5, 20.0, 200
HOLD = 10   # DART noise is resampled every 10 steps (~0.5 s); i.i.d. per-step noise is averaged out by the car


class Driver:
    """Returns (executed steer, label steer) for one observation."""

    def __init__(self, mode, rng, sigma=0.0, policy=None):
        self.mode, self.rng, self.sigma, self.policy = mode, rng, sigma, policy
        self.pd = PDExpert()
        self.t, self.noise = 0, 0.0

    def reset(self):
        self.pd.reset()
        if self.policy:
            self.policy.reset()

    def __call__(self, obs):
        label = self.pd.steer(obs.cte)
        if self.mode == "dart":
            if self.t % HOLD == 0:
                self.noise = self.rng.gauss(0.0, self.sigma)
            self.t += 1
            return max(-1.0, min(1.0, label + self.noise)), label
        if self.mode == "dagger":
            return max(-1.0, min(1.0, self.policy(obs))), label
        return label, label


def run_session(env, drv, mode, node, frames, rng, pool, sdir):
    rows, resets, placements = [], 0, 0

    def place_random():
        n = rng.choice(pool)
        lat, yaw = rng.uniform(-REC_LAT, REC_LAT), rng.uniform(-REC_YAW, REC_YAW)
        return env.place(n, lat, yaw), (n, round(lat, 3), round(yaw, 2))

    if mode == "recovery":
        obs, start = place_random()
        placements, ep_step = 1, 0
    else:
        obs, start, ep_step = env.place(node, 0.0, 0.0), (node, 0.0, 0.0), 0
    drv.reset()
    for i in range(frames):
        act, label = drv(obs)
        Image.fromarray(obs.image).save(sdir / f"{i:05d}.jpg", quality=95)
        rows.append([f"{i:05d}.jpg", round(label, 5), round(act, 5), round(obs.cte, 4), round(obs.yaw_err, 3),
                     round(obs.progress, 3), round(obs.speed, 3), placements if mode == "recovery" else 0])
        obs, ok = env.step(act, THROTTLE)
        if not ok:
            raise RuntimeError(f"telemetry lost in {sdir} step {i}")
        ep_step += 1
        off = abs(obs.cte) > P.OFFTRACK_CTE
        if mode == "recovery" and (off or ep_step >= REC_STEPS):
            resets += off
            obs, _ = place_random()
            placements, ep_step = placements + 1, 0
            drv.reset()
        elif mode != "recovery" and off:
            resets += 1
            obs = env.place(int(obs.progress) % env.total_nodes, 0.0, 0.0)
            drv.reset()
    with (sdir / "labels.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "steer", "executed", "cte", "yaw_err", "progress", "speed", "placement"])
        w.writerows(rows)
    return rows, resets, placements, start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["normal", "recovery", "dart", "dagger"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--sessions", type=int, default=10)
    ap.add_argument("--frames", type=int, default=1000)
    ap.add_argument("--sigma", type=float, default=0.0)
    ap.add_argument("--policy", help="dagger: checkpoint that drives")
    a = ap.parse_args()
    if a.mode == "dart" and a.sigma <= 0:
        raise SystemExit("dart needs --sigma")
    if a.mode == "dagger" and not a.policy:
        raise SystemExit("dagger needs --policy")
    out = RAW / a.name
    out.mkdir(parents=True, exist_ok=True)
    mpath = ROOT / "manifests" / f"{a.name}.json"
    manifest = {"name": a.name, "kind": f"v02_{a.mode}", "mode": a.mode, "seed": a.seed, "sigma": a.sigma,
                "hold": HOLD if a.mode == "dart" else None, "policy": a.policy,
                "recovery_range": {"lat": REC_LAT, "yaw": REC_YAW, "steps": REC_STEPS} if a.mode == "recovery" else None,
                "expert": {"kp": KP, "kd": KD, "throttle": THROTTLE}, "frames_per_session": a.frames,
                "bg_per_session": True, "sessions": [], "created": time.strftime("%Y-%m-%d %H:%M"), "commit": git_commit()}
    done = {}
    if mpath.exists():
        old = json.loads(mpath.read_text())
        done = {s["id"]: s for s in old.get("sessions", [])}
        manifest["sessions"] = list(done.values())
    policy = None
    if a.mode == "dagger":
        from src.evaluation.evaluate import CNNPolicy
        policy = CNNPolicy(a.policy)
    env = None
    try:
        for k in range(a.sessions):
            sid = f"s{k:02d}"
            if sid in done:
                continue
            # per-session rng: same (mode, seed, session) -> same starts and noise draws, independent of resume
            rng = random.Random(f"{a.mode}-{a.seed}-{k}")
            if env is not None:
                env.close()
                time.sleep(2.0)
            env = DonkeyClient()
            pool = allowed_start_nodes(env.total_nodes)
            node = rng.choice(pool)
            sdir = out / sid
            sdir.mkdir(exist_ok=True)
            bg = env.bg_signature(save_png=str(sdir / "bg.png"))
            drv = Driver(a.mode, rng, a.sigma, policy)
            t0 = time.perf_counter()
            rows, resets, placements, start = run_session(env, drv, a.mode, node, a.frames, rng, pool, sdir)
            sec = time.perf_counter() - t0
            absc = sorted(abs(r[3]) for r in rows)
            manifest["sessions"].append({"id": sid, "start": start, "frames": len(rows), "bg": bg, "sec": round(sec, 1),
                                         "hz": round(len(rows) / sec, 2), "resets": resets,
                                         "placements": placements if a.mode == "recovery" else None,
                                         "abs_cte_p95": round(absc[int(0.95 * (len(absc) - 1))], 3)})
            mpath.write_text(json.dumps(manifest, indent=1))
            print(f"{a.name} {sid}: {len(rows)} frames {sec:.0f}s resets={resets} |cte|p95={absc[int(0.95 * (len(absc) - 1))]:.2f}",
                  flush=True)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
