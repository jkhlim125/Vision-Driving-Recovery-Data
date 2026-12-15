"""Pick the DART noise size before v0.2 collection (rule in docs/run-log.md 2026-12-11 v0.2 plan):
the sigma in GRID whose PD + held-noise driving from the dev nodes gives a 95th-percentile |CTE| closest to 2.0.

Usage (from repo root): .venv/bin/python -m scripts.calibrate_dart
Writes manifests/dart_sigma.json. Skips if it already exists.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np

from scripts.collect_v02 import HOLD, Driver
from src.envs.donkey import DonkeyClient
from src.envs.expert import THROTTLE
from src.evaluation import protocol as P
from src.evaluation.evaluate import git_commit

ROOT = Path(__file__).resolve().parents[1]
GRID = (0.1, 0.2, 0.3, 0.45, 0.6, 0.8)
TARGET, STEPS = 2.0, 150


def main():
    out = ROOT / "manifests" / "dart_sigma.json"
    if out.exists():
        print("exists:", out.read_text())
        return
    env = DonkeyClient()
    res = {}
    try:
        bg = env.bg_signature()
        for sigma in GRID:
            ctes, resets = [], 0
            for node in P.DEV_NODES:
                drv = Driver("dart", random.Random(f"calib-{sigma}-{node}"), sigma)
                obs = env.place(node, 0.0, 0.0)
                drv.reset()
                for _ in range(STEPS):
                    act, _ = drv(obs)
                    obs, ok = env.step(act, THROTTLE)
                    if not ok:
                        raise RuntimeError("telemetry lost")
                    ctes.append(abs(obs.cte))
                    if abs(obs.cte) > P.OFFTRACK_CTE:
                        resets += 1
                        obs = env.place(int(obs.progress) % env.total_nodes, 0.0, 0.0)
                        drv.reset()
            res[sigma] = {"abs_cte_p95": round(float(np.percentile(ctes, 95)), 3),
                          "abs_cte_mean": round(float(np.mean(ctes)), 3), "resets": resets}
            print(sigma, res[sigma], flush=True)
    finally:
        env.close()
    chosen = min(GRID, key=lambda s: abs(res[s]["abs_cte_p95"] - TARGET))
    out.write_text(json.dumps({"sigma": chosen, "hold": HOLD, "target_p95": TARGET, "grid": res, "bg": bg,
                               "steps_per_node": STEPS, "commit": git_commit(),
                               "time": time.strftime("%Y-%m-%d %H:%M")}, indent=1))
    print("chosen sigma", chosen)


if __name__ == "__main__":
    main()
