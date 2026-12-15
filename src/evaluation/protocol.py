"""Evaluation protocol, fixed 2026-12-11 before any training (docs/run-log.md). Do not change after seeing results."""
OFFTRACK_CTE = 4.0          # |CTE| above this = off track (episode fails)
RECOVER_CTE = 0.5           # recovered when |CTE| below this ...
RECOVER_HOLD = 20           # ... for 20 consecutive steps (1 s)
RECOVER_MAX_STEPS = 200     # 10 s budget per recovery episode
LAP_NODES = 108             # completion distance = one lap
LAP_MAX_SEC = 40.0
THROTTLE = 0.2

OFFSETS = (0.0, 1.0, -1.0, 2.0, -2.0)
YAWS = (0.0, 15.0, -15.0)
DEV_NODES = (5, 72, 100, 14, 32, 42)
FINAL_NODES = (24, 90, 105, 62, 81, 48)
EXCLUDE_RADIUS = 3          # v0.2 recovery data must start > 3 nodes from any eval node


def start_id(node: int, lat: float, dyaw: float) -> str:
    return f"n{node:03d}_l{lat:+.0f}_y{dyaw:+.0f}"


def starts(split: str):
    nodes = {"dev": DEV_NODES, "final": FINAL_NODES}[split]
    return [(n, lat, y) for n in nodes for lat in OFFSETS for y in YAWS]
