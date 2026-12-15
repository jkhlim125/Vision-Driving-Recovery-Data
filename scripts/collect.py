"""PD expert normal driving only (no noise), saved per session.

Usage (from repo root):
  caffeinate -i .venv/bin/python -m scripts.collect --name v01mb_normal --sessions 20 --frames 1000

Since the 2026-12-11 evaluation overhaul every session launches a fresh simulator, so every session has its
own background (the generated_track background changes per launch). `--one-sim` reproduces the old
single-background behaviour (v01_normal was collected that way). Each session stores a background signature
(bg.png + colour stats in the manifest).

Each session starts on the centre line (offset 0, heading 0) at a different node, then the PD expert
drives `frames` steps. Writes ~/portfolio-data/vision-driving/raw/<name>/s<k>/{00000.jpg,..., labels.csv}
and manifests/<name>.json (sessions, start nodes, counts, expert gains, code commit).
Label of frame t = steering the expert sent right after seeing frame t.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

from PIL import Image

from src.envs.donkey import DonkeyClient
from src.envs.expert import KD, KP, THROTTLE, PDExpert
from src.evaluation import protocol as P

ROOT = Path(__file__).resolve().parents[1]
RAW = Path("~/portfolio-data/vision-driving/raw").expanduser()


def allowed_start_nodes(total: int):
    bad = set()
    for n in P.DEV_NODES + P.FINAL_NODES:
        for d in range(-P.EXCLUDE_RADIUS, P.EXCLUDE_RADIUS + 1):
            bad.add((n + d) % total)
    return [n for n in range(total) if n not in bad]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--sessions", type=int, default=20)
    ap.add_argument("--frames", type=int, default=1000)
    ap.add_argument("--one-sim", action="store_true", help="old behaviour: one sim launch (one background)")
    args = ap.parse_args()
    out = RAW / args.name
    out.mkdir(parents=True, exist_ok=True)
    env = DonkeyClient()
    pool = allowed_start_nodes(env.total_nodes)
    starts = [pool[round(i * len(pool) / args.sessions) % len(pool)] for i in range(args.sessions)]
    manifest = {"name": args.name, "kind": "pd_normal_no_noise", "expert": {"kp": KP, "kd": KD, "throttle": THROTTLE},
                "frames_per_session": args.frames, "bg_per_session": not args.one_sim, "sessions": [],
                "created": time.strftime("%Y-%m-%d %H:%M")}
    done = {}
    mpath = ROOT / "manifests" / f"{args.name}.json"
    if mpath.exists():   # resume: keep finished sessions
        old = json.loads(mpath.read_text())
        done = {s["id"]: s for s in old.get("sessions", [])}
        manifest["sessions"] = list(done.values())
    try:
        manifest["commit"] = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                                     stderr=subprocess.DEVNULL).decode().strip()
    except subprocess.CalledProcessError:
        manifest["commit"] = "uncommitted"
    fresh = True
    try:
        for k, node in enumerate(starts):
            sid = f"s{k:02d}"
            if sid in done:
                continue
            sdir = out / sid
            sdir.mkdir(exist_ok=True)
            if not args.one_sim and not fresh:   # new launch = new background
                env.close()
                time.sleep(2.0)
                env = DonkeyClient()
            fresh = False
            bg = env.bg_signature(save_png=str(sdir / "bg.png"))
            pd = PDExpert()
            obs = env.place(node, 0.0, 0.0)
            rows, t0, off = [], time.perf_counter(), 0
            for i in range(args.frames):
                steer = pd.steer(obs.cte)
                Image.fromarray(obs.image).save(sdir / f"{i:05d}.jpg", quality=95)
                rows.append([f"{i:05d}.jpg", round(steer, 5), round(obs.cte, 4), round(obs.yaw_err, 3),
                             round(obs.progress, 3), round(obs.speed, 3), round(obs.pos[0], 3), round(obs.pos[1], 3)])
                obs, ok = env.step(steer, THROTTLE)
                if not ok:
                    raise RuntimeError(f"telemetry lost in session {k} step {i}")
                off += abs(obs.cte) > P.OFFTRACK_CTE
            with (sdir / "labels.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["image", "steer", "cte", "yaw_err", "progress", "speed", "x", "z"])
                w.writerows(rows)
            sec = time.perf_counter() - t0
            manifest["sessions"].append({"id": sid, "start_node": node, "frames": len(rows), "bg": bg,
                                         "sec": round(sec, 1), "hz": round(len(rows) / sec, 2), "offtrack_steps": off})
            (ROOT / "manifests").mkdir(exist_ok=True)
            (ROOT / "manifests" / f"{args.name}.json").write_text(json.dumps(manifest, indent=1))
            print(f"session {k} node {node}: {len(rows)} frames {sec:.0f}s offtrack_steps={off}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
