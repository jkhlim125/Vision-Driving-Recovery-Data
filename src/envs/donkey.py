"""DonkeySim client used by collection and evaluation.

One object = one simulator process. Gives camera image + telemetry per step, our own map-based CTE
(the sim's cte/activeNode are wrong after teleport, see docs/run-log.md 2026-12-11), and placement at a
track node with lateral / heading offsets.

CTE convention here: Unity units, sign = -(sim cte). Node spacing is 2.0 units, 108 nodes per lap.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import gymnasium as gym
import gym_donkeycar  # noqa: F401  (registers envs)
import numpy as np

SIM_PATH = os.path.expanduser(
    "~/portfolio-data/vision-driving/sim/v25.10.06/DonkeySimMac/donkey_sim.app/Contents/MacOS/donkey_sim"
)
ENV_ID = "donkey-generated-track-v0"
TEL_SCALE = 8.0  # telemetry pos = unity pos / 8


def _conf(port: int) -> dict:
    return {"exe_path": SIM_PATH, "port": port, "start_delay": 8.0, "max_cte": 100.0, "log_level": 30,
            "body_style": "donkey", "body_rgb": (128, 128, 128), "car_name": "vd", "font_size": 50,
            "racer_name": "vd", "country": "KR", "bio": "vision-driving", "guid": "vd-0", "frame_skip": 1}


@dataclass
class Obs:
    image: np.ndarray       # (120, 160, 3) uint8 RGB
    cte: float              # own CTE (unity units)
    progress: float         # fractional node index along the lap
    speed: float
    yaw_err: float          # car yaw minus track yaw at nearest segment, degrees in (-180, 180]
    pos: tuple              # unity (x, z)
    hit: str
    t: float                # wall clock


def _install_seed_hook(seed):
    """Send `set_random_seed` to the sim menu right before the scene is loaded (None = sim default)."""
    from gym_donkeycar.envs.donkey_sim import DonkeyUnitySimHandler as H
    if not hasattr(H, "_vd_orig_scene_names"):
        H._vd_orig_scene_names = H.on_recv_scene_names

    def hooked(self, message):
        if H._vd_seed is not None:
            self.blocking_send({"msg_type": "set_random_seed", "seed": str(H._vd_seed)})
            time.sleep(0.5)
        H._vd_orig_scene_names(self, message)

    H._vd_seed = seed
    H.on_recv_scene_names = hooked


class DonkeyClient:
    def __init__(self, port: int = 9091, bg_seed: int | None = None, env_id: str = ENV_ID, place_lift: float = 0.0):
        """place_lift: extra height for set_position. 0 on generated_track (all v0.1/v0.2 data and evaluation);
        other tracks need ~0.5 or the car sticks in the road surface after placement (docs/run-log.md 2026-12-12)."""
        _install_seed_hook(bg_seed)
        self.bg_seed = bg_seed
        self.env_id = env_id
        self.place_lift = place_lift
        self.env = gym.make(env_id, conf=_conf(port))
        self.env.reset()
        self.h = self.env.unwrapped.viewer.handler
        self.sim_pid = self.env.unwrapped.proc.proc1.pid
        self._tel, self._n = None, 0
        self._other = []
        orig = self.h.on_recv_message

        def spy(msg):
            # Let the original handler decode the image first, then bump the frame counter, so that
            # step() never reads the previous frame's image (stale-frame bug before 2026-12-11).
            orig(msg)
            if msg.get("msg_type") == "telemetry":
                self._tel = {k: v for k, v in msg.items() if k not in ("image", "image_b")}
                self._n += 1
            else:
                self._other.append(msg)

        self.h.on_recv_message = spy
        self._wait(0, 10.0)
        self.total_nodes = int(self._tel["totalNodes"])
        self.nodes_raw = [self._node_pose(i) for i in range(self.total_nodes)]
        self.nodes = np.array([[float(m["pos_x"]), float(m["pos_z"])] for m in self.nodes_raw])
        self.node_yaw = np.array([2 * math.degrees(math.atan2(float(m["Qy"]), float(m["Qw"])))
                                  for m in self.nodes_raw])

    # ---- low level -------------------------------------------------------------------------
    def _wait(self, n_before: int, timeout: float = 2.0) -> bool:
        t = time.perf_counter() + timeout
        while self._n <= n_before:
            if time.perf_counter() > t:
                return False
            time.sleep(0.0005)
        return True

    def _node_pose(self, idx: int, timeout: float = 2.0) -> dict:
        self._other.clear()
        self.h.client.queue_message({"msg_type": "node_position", "index": str(idx)})
        t = time.perf_counter() + timeout
        while time.perf_counter() < t:
            for m in self._other:
                if m.get("msg_type") == "node_position" and int(m.get("index", -1)) == idx:
                    return m
            time.sleep(0.005)
        raise TimeoutError(f"no node_position reply for {idx}")

    def own_cte(self, x: float, z: float):
        """Signed distance to the closed centre polyline and fractional node index."""
        p = np.array([x, z])
        a, b = self.nodes, np.roll(self.nodes, -1, axis=0)
        ab = b - a
        t = np.clip(((p - a) * ab).sum(1) / (ab * ab).sum(1), 0, 1)
        d = np.linalg.norm(p - (a + ab * t[:, None]), axis=1)
        i = int(d.argmin())
        cross = ab[i, 0] * (p - a[i])[1] - ab[i, 1] * (p - a[i])[0]
        return float(np.sign(cross) * d[i]), i + float(t[i]), i

    def obs(self) -> Obs:
        tel = self._tel
        x, z = tel["pos_x"] * TEL_SCALE, tel["pos_z"] * TEL_SCALE
        cte, prog, i = self.own_cte(x, z)
        yaw_err = (float(tel["yaw"]) - self.node_yaw[i] + 180.0) % 360.0 - 180.0
        return Obs(image=self.h.image_array.copy(), cte=cte, progress=prog, speed=float(tel.get("speed", 0.0)),
                   yaw_err=float(yaw_err), pos=(x, z), hit=str(tel.get("hit", "none")), t=time.time())

    # ---- control ---------------------------------------------------------------------------
    def step(self, steer: float, throttle: float) -> tuple[Obs, bool]:
        """Send one control and wait for the next telemetry frame (~20 Hz)."""
        n = self._n
        self.h.send_control(float(np.clip(steer, -1, 1)), float(throttle))
        ok = self._wait(n)
        return self.obs(), ok

    def reset(self) -> Obs:
        self.h.reset()          # sends reset_car, sleeps 1 s
        time.sleep(0.4)
        self._wait(self._n)
        return self.obs()

    def place(self, node: int, lat: float = 0.0, dyaw: float = 0.0) -> Obs:
        """Reset, then put the car at `node` shifted `lat` units to the right of travel, heading + dyaw."""
        self.reset()
        p = self.nodes_raw[node]
        yaw = self.node_yaw[node]
        rx, rz = math.cos(math.radians(yaw)), -math.sin(math.radians(yaw))
        r = math.radians(yaw + dyaw) / 2
        msg = {"msg_type": "set_position", "pos_x": str(float(p["pos_x"]) + lat * rx), "pos_y": str(float(p["pos_y"]) + self.place_lift),
               "pos_z": str(float(p["pos_z"]) + lat * rz),
               "Qx": "0", "Qy": str(math.sin(r)), "Qz": "0", "Qw": str(math.cos(r))}
        self.h.send_control(0.0, 0.0)
        self.h.client.queue_message(msg)
        time.sleep(0.5)
        self._wait(self._n)
        return self.obs()

    def bg_signature(self, save_png: str | None = None, node: int = 62) -> dict:
        """Identify the current background: standstill centre frame at `node` + simple colour stats.

        The generated_track background changes on every sim launch (docs/run-log.md 2026-12-11, overhaul step 1),
        so every collection session and evaluation block records one of these.
        """
        import hashlib
        self.place(node)
        time.sleep(0.3)
        img = self.obs().image
        if save_png:
            from PIL import Image
            Image.fromarray(img).save(save_png)
        return {"node": node,
                "bottom_rgb": [round(float(v), 1) for v in img[-60:].reshape(-1, 3).mean(0)],
                "top_rgb": [round(float(v), 1) for v in img[:40].reshape(-1, 3).mean(0)],
                "md5": hashlib.md5(img.tobytes()).hexdigest()[:10]}

    def close(self):
        try:
            self.env.close()
        finally:
            os.system("pkill -f 'donkey_sim.app/Contents/MacOS/donkey_sim'")
