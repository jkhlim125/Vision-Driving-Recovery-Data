"""Stage 0 probe: launch DonkeySim, connect, measure steps/s, reset, teleport, signals, memory.

Usage: .venv/bin/python scripts/probe_env.py --out logs/probe_<name>.json [--env donkey-generated-track-v0]
Writes a JSON summary; sim stdout/unity log go to logs/.
"""
import argparse
import json
import os
import threading
import time

import gymnasium as gym
import gym_donkeycar  # noqa: F401  (registers envs)
import numpy as np
import psutil

SIM = os.path.expanduser(
    "~/portfolio-data/vision-driving/sim/v25.10.06/DonkeySimMac/donkey_sim.app/Contents/MacOS/donkey_sim"
)


class MemSampler(threading.Thread):
    def __init__(self, pids):
        super().__init__(daemon=True)
        self.pids, self.peak, self.stop = pids, {"sim": 0, "py": 0, "total": 0}, False

    def run(self):
        while not self.stop:
            try:
                sim = psutil.Process(self.pids["sim"]).memory_info().rss
                py = psutil.Process(self.pids["py"]).memory_info().rss
                for k, v in (("sim", sim), ("py", py), ("total", sim + py)):
                    self.peak[k] = max(self.peak[k], v)
            except psutil.Error:
                pass
            time.sleep(0.2)


def run_steps(env, n, throttle=0.3):
    infos, t0 = [], time.perf_counter()
    for i in range(n):
        steer = 0.5 * np.sin(i / 15)
        obs, rew, term, trunc, info = env.step(np.array([steer, throttle], dtype=np.float32))
        infos.append(info)
        if term or trunc:
            break
    dt = time.perf_counter() - t0
    return {"steps": len(infos), "sec": round(dt, 3), "steps_per_sec": round(len(infos) / dt, 2),
            "obs_shape": list(obs.shape), "ended_early": bool(term or trunc)}, infos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="donkey-generated-track-v0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--limit", type=float, default=360.0)
    args = ap.parse_args()

    conf = {"exe_path": SIM, "port": 9091, "start_delay": 8.0, "max_cte": 8.0, "log_level": 30,
            "body_style": "donkey", "body_rgb": (128, 128, 128), "car_name": "probe", "font_size": 50,
            "racer_name": "probe", "country": "KR", "bio": "stage0 probe", "guid": "probe-0",
            "frame_skip": 1}
    res = {"env": args.env, "sim": SIM}

    def watchdog():  # hard stop: kill sim and exit if the probe hangs
        os.system("pkill -f 'donkey_sim.app/Contents/MacOS/donkey_sim'")
        print("WATCHDOG: probe exceeded time limit", flush=True)
        os._exit(3)

    def save(phase):
        res["last_phase_done"] = phase
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1, default=str)
        print("PHASE DONE:", phase, flush=True)

    wd = threading.Timer(args.limit, watchdog)
    wd.daemon = True
    wd.start()
    t0 = time.perf_counter()
    env = gym.make(args.env, conf=conf)
    obs, _ = env.reset()
    res["connect_sec"] = round(time.perf_counter() - t0, 2)
    viewer = env.unwrapped.viewer
    handler = viewer.handler
    sim_pid = env.unwrapped.proc.proc1.pid
    mem = MemSampler({"sim": sim_pid, "py": os.getpid()})
    mem.start()

    # capture raw telemetry keys and unknown messages
    raw = {"telemetry_keys": set(), "other": []}
    orig_recv = handler.on_recv_message

    def spy(msg):
        if msg.get("msg_type") == "telemetry":
            raw["telemetry_keys"].update(msg.keys())
            raw["last_tel"] = {k: v for k, v in msg.items() if k not in ("image", "image_b")}
        else:
            raw["other"].append({k: v for k, v in msg.items() if k not in ("image",)})
        orig_recv(msg)

    handler.on_recv_message = spy

    # 1) baseline 120x160 async stepping
    res["obs_shape_reset"] = list(obs.shape)
    res["run_120x160"], infos = run_steps(env, args.steps)
    keys = ["cte", "speed", "forward_vel", "hit", "pos", "lap_count", "last_lap_time"]
    res["info_sample_last"] = {k: infos[-1].get(k) for k in keys}
    res["info_ranges"] = {
        "cte_min_max": [float(min(i["cte"] for i in infos)), float(max(i["cte"] for i in infos))],
        "speed_max": float(max(i["speed"] for i in infos)),
        "hit_values": sorted({str(i["hit"]) for i in infos}),
    }

    res["peak_rss_mb"] = {k: round(v / 2**20) for k, v in mem.peak.items()}
    res["telemetry_keys"] = sorted(raw["telemetry_keys"])
    save("1_steps_120x160")
    # 2) reset timing and start position repeatability
    pos_after = []
    for _ in range(3):
        t = time.perf_counter()
        env.reset()
        env.step(np.array([0.0, 0.0], dtype=np.float32))
        info = env.step(np.array([0.0, 0.0], dtype=np.float32))[-1]
        pos_after.append({"sec": round(time.perf_counter() - t, 2), "pos": [round(p, 3) for p in info["pos"]],
                          "cte": round(float(info["cte"]), 3)})
    res["reset_trials"] = pos_after

    res["peak_rss_mb"] = {k: round(v / 2**20) for k, v in mem.peak.items()}
    res["telemetry_keys"] = sorted(raw["telemetry_keys"])
    save("2_reset")
    # 3) node_position query and set_position teleport
    tele = {}
    raw["other"].clear()
    handler.client.queue_message({"msg_type": "node_position", "index": "30"})
    time.sleep(1.0)
    tele["node_position_reply"] = [m for m in raw["other"] if "node" in m.get("msg_type", "")]
    before = env.step(np.array([0.0, 0.0], dtype=np.float32))[-1]["pos"]
    reply = tele["node_position_reply"][0] if tele["node_position_reply"] else None
    target = ({k: reply[k] for k in reply if k != "msg_type"} if reply else
              {"pos_x": str(before[0] + 2.0), "pos_y": str(before[1]), "pos_z": str(before[2] + 2.0)})
    msg = {"msg_type": "set_position"}
    msg.update({k: str(v) for k, v in target.items()})
    tele["set_position_sent"] = msg
    handler.client.queue_message(msg)
    time.sleep(1.0)
    after = [env.step(np.array([0.0, 0.0], dtype=np.float32))[-1] for _ in range(5)][-1]
    tele["pos_before"] = [round(p, 3) for p in before]
    tele["pos_after"] = [round(p, 3) for p in after["pos"]]
    tele["cte_after"] = round(float(after["cte"]), 3)
    tele["car_rot_after"] = [round(float(x), 2) for x in after["car"]]
    res["teleport"] = tele

    res["peak_rss_mb"] = {k: round(v / 2**20) for k, v in mem.peak.items()}
    res["telemetry_keys"] = sorted(raw["telemetry_keys"])
    save("3_teleport")
    # 4) higher render resolution
    handler.send_cam_config(img_w=320, img_h=240)
    time.sleep(1.0)
    env.reset()
    r, _ = run_steps(env, args.steps // 2)
    res["run_240x320"] = r

    res["peak_rss_mb"] = {k: round(v / 2**20) for k, v in mem.peak.items()}
    res["telemetry_keys"] = sorted(raw["telemetry_keys"])
    save("4_res_240x320")
    # 5) synchronous step mode (if accepted)
    handler.send_cam_config(img_w=160, img_h=120)
    time.sleep(0.5)
    env.reset()
    handler.client.queue_message({"msg_type": "step_mode", "step_mode": "synchronous", "time_step": "0.05"})
    time.sleep(0.5)
    try:
        r, _ = run_steps(env, args.steps // 2)
        res["run_sync_120x160_dt0.05"] = r
    except Exception as e:  # noqa: BLE001
        res["run_sync_120x160_dt0.05"] = {"error": repr(e)}

    mem.stop = True
    mem.join()
    res["peak_rss_mb"] = {k: round(v / 2**20) for k, v in mem.peak.items()}
    res["telemetry_keys"] = sorted(raw["telemetry_keys"])
    res["last_telemetry"] = raw.get("last_tel")
    res["other_msg_types"] = sorted({m.get("msg_type", "?") for m in raw["other"]})
    env.close()
    wd.cancel()
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
