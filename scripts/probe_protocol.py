"""Protocol measurement (no learning): road width images, PD recovery range, lap time.

Usage (from logs/): ../.venv/bin/python ../scripts/probe_protocol.py --tag protocol
Outputs: logs/<tag>_episodes.jsonl (one line per recovery episode), logs/<tag>_summary.json,
         ~/portfolio-data/vision-driving/smoke/<tag>_width/*.jpg (road width check frames)
CTE here is our own map-based CTE (Unity units, sign = -sim cte). PD: steer = +(1.0*cte + 5.0*dcte), throttle 0.2.
"""
import argparse
import json
import math
import os
import threading
import time
from pathlib import Path

import gymnasium as gym
import gym_donkeycar  # noqa: F401
import numpy as np
from PIL import Image

from probe_env2 import CONF, Tap, node_pose, yaw_quat
from probe_env4 import SCALE, own_cte

KP, KD, THR = 1.0, 5.0, 0.2
FAIL_CTE = 8.0      # stop episode beyond this (well past any candidate threshold)
OK_CTE = 0.5        # recovered when |cte| < OK_CTE for HOLD steps
HOLD = 20
MAX_STEPS = 200     # 10 s at ~20 step/s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="protocol")
    ap.add_argument("--limit", type=float, default=1800.0)
    ap.add_argument("--nodes", default="5,14,42,81")
    ap.add_argument("--offsets", default="0,1,-1,2,-2,3,-3,4,-4")
    ap.add_argument("--yaws", default="0,15,-15,30,-30")
    args = ap.parse_args()
    out_ep = Path(f"{args.tag}_episodes.jsonl")
    out_sum = Path(f"{args.tag}_summary.json")
    width_dir = Path(f"~/portfolio-data/vision-driving/smoke/{args.tag}_width").expanduser()
    width_dir.mkdir(parents=True, exist_ok=True)
    summary = {"pd": {"kp": KP, "kd": KD, "throttle": THR}, "fail_cte": FAIL_CTE, "ok_cte": OK_CTE,
               "hold_steps": HOLD, "max_steps": MAX_STEPS}

    def save(phase):
        summary["last_phase_done"] = phase
        out_sum.write_text(json.dumps(summary, indent=1, default=str))
        print("PHASE DONE:", phase, time.strftime("%H:%M:%S"), flush=True)

    def watchdog():
        os.system("pkill -f 'donkey_sim.app/Contents/MacOS/donkey_sim'")
        print("WATCHDOG", flush=True)
        os._exit(3)

    wd = threading.Timer(args.limit, watchdog)
    wd.daemon = True
    wd.start()
    env = gym.make("donkey-generated-track-v0", conf=CONF)
    env.reset()
    tap = Tap(env.unwrapped.viewer.handler)
    h = tap.h
    tap.wait_tel(0)
    total = int(tap.tel["totalNodes"])
    raw = [node_pose(tap, i) for i in range(total)]
    nodes = np.array([[float(m["pos_x"]), float(m["pos_z"])] for m in raw])

    def cte_now():
        return own_cte(nodes, tap.tel["pos_x"] * SCALE, tap.tel["pos_z"] * SCALE)

    def place(idx, lat, dyaw):
        h.reset()
        time.sleep(0.4)
        p = raw[idx]
        yaw = 2 * math.degrees(math.atan2(float(p["Qy"]), float(p["Qw"])))
        rx, rz = math.cos(math.radians(yaw)), -math.sin(math.radians(yaw))
        msg = {"msg_type": "set_position", "pos_x": str(float(p["pos_x"]) + lat * rx), "pos_y": str(p["pos_y"]),
               "pos_z": str(float(p["pos_z"]) + lat * rz)}
        msg.update({k: str(v) for k, v in yaw_quat(yaw + dyaw).items()})
        h.send_control(0.0, 0.0)
        h.client.queue_message(msg)
        time.sleep(0.5)

    def pd_step(prev):
        c, prog = cte_now()
        d = 0.0 if prev is None else c - prev
        b = tap.n_tel
        h.send_control(float(np.clip(KP * c + KD * d, -1, 1)), THR)
        ok = tap.wait_tel(b)
        return ok, c, prog

    # A) road width: frames at increasing lateral offsets on a straight (node 100), both sides
    width = []
    for lat in (0, 1, 2, 3, 4, 5, 6, 7, -3, -5, -7):
        place(100, lat, 0)
        c, _ = cte_now()
        Image.fromarray(h.image_array).save(width_dir / f"n100_lat{lat:+d}.jpg", quality=95)
        width.append({"lat": lat, "own_cte": round(c, 2), "hit": tap.tel.get("hit")})
    summary["width_frames"] = {"dir": str(width_dir), "rows": width}
    save("A_width")

    # B) lap time from the normal start (2 laps), PD on own cte
    h.reset()
    time.sleep(0.5)
    prev, prog0, laps, t0, steps, ctes = None, None, [], time.perf_counter(), 0, []
    last_prog, travelled = None, 0.0
    while len(laps) < 2 and steps < 2000:
        ok, c, prog = pd_step(prev)
        prev = c
        steps += 1
        ctes.append(abs(c))
        if last_prog is not None:
            dp = (prog - last_prog) % total
            if dp < 5:
                travelled += dp
        last_prog = prog
        if travelled >= total * (len(laps) + 1):
            laps.append({"steps": steps, "sec": round(time.perf_counter() - t0, 2)})
    summary["lap"] = {"laps": laps, "abs_cte_mean": round(float(np.mean(ctes)), 3),
                      "abs_cte_p99": round(float(np.percentile(ctes, 99)), 3),
                      "abs_cte_max": round(float(np.max(ctes)), 3), "hit": tap.tel.get("hit")}
    save("B_lap")

    # C) recovery grid
    nodes_sel = [int(x) for x in args.nodes.split(",")]
    offs = [float(x) for x in args.offsets.split(",")]
    yaws = [float(x) for x in args.yaws.split(",")]
    n_done = 0
    with out_ep.open("w") as f:
        for idx in nodes_sel:
            for lat in offs:
                for dyaw in yaws:
                    place(idx, lat, dyaw)
                    c0, _ = cte_now()
                    prev, hold, rec_step, maxc, hits, steps = None, 0, None, abs(c0), set(), 0
                    t0 = time.perf_counter()
                    status = "timeout"
                    for s in range(MAX_STEPS):
                        ok, c, prog = pd_step(prev)
                        prev = c
                        steps += 1
                        if not ok:
                            status = "no_telemetry"
                            break
                        maxc = max(maxc, abs(c))
                        if tap.tel.get("hit") not in (None, "none"):
                            hits.add(tap.tel["hit"])
                        if abs(c) > FAIL_CTE:
                            status = "fail_cte"
                            break
                        hold = hold + 1 if abs(c) < OK_CTE else 0
                        if hold >= HOLD:
                            rec_step = s + 1 - HOLD
                            status = "recovered"
                            break
                    row = {"node": idx, "lat": lat, "dyaw": dyaw, "cte0": round(c0, 2), "status": status,
                           "recover_steps": rec_step, "recover_sec": None if rec_step is None else round(rec_step / 20, 2),
                           "max_abs_cte": round(maxc, 2), "hits": sorted(hits), "steps": steps,
                           "wall_sec": round(time.perf_counter() - t0, 2)}
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    n_done += 1
    summary["grid_episodes"] = n_done
    save("C_grid")
    wd.cancel()
    os.system("pkill -f 'donkey_sim.app/Contents/MacOS/donkey_sim'")
    os._exit(0)


if __name__ == "__main__":
    main()
