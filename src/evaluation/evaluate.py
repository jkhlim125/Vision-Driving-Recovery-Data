"""Run the fixed protocol (protocol.py) for one policy on one split.

Usage (from repo root):
  .venv/bin/python -m src.evaluation.evaluate --policy pd --split dev --run pd_dev
  .venv/bin/python -m src.evaluation.evaluate --ckpt <path.pt> --split dev --run <name>

Writes
  results/<run>/episodes.jsonl   one line per episode (start_id, kind, success, ...) - judge.py friendly
  results/<run>/result.json      summary metrics + config
  ~/portfolio-data/vision-driving/runs/<run>/eval_<split>/traces.npz   per-step cte, yaw_err, steer, pos
  ~/portfolio-data/vision-driving/runs/<run>/eval_<split>/frames/<start_id>/*.jpg  showcase + first failures
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.envs.donkey import DonkeyClient
from src.envs.expert import PDExpert
from src.evaluation import protocol as P

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("~/portfolio-data/vision-driving").expanduser()
SHOWCASE = {P.start_id(n, lat, 0.0) for n in (14, 62) for lat in (2.0, -2.0)}  # sharp curves, both sides
MAX_FAIL_FRAMES = 10


class PDPolicy:
    name = "pd_expert"

    def __init__(self):
        self.pd = PDExpert()

    def reset(self):
        self.pd.reset()

    def __call__(self, obs):
        return self.pd.steer(obs.cte)


class CNNPolicy:
    def __init__(self, ckpt: str, device: str = "cpu"):
        import torch

        from src.data.preprocess import preprocess
        from src.models.pilotnet import PilotNet
        self.torch, self.pre = torch, preprocess
        self.model = PilotNet()
        state = torch.load(ckpt, map_location=device)
        self.model.load_state_dict(state["model"])
        self.model.eval()
        self.name = f"cnn:{ckpt}"
        self.infer_ms = []

    def reset(self):
        pass

    def __call__(self, obs):
        t = time.perf_counter()
        with self.torch.no_grad():
            x = self.torch.from_numpy(self.pre(obs.image))[None]
            s = float(self.model(x)[0])
        self.infer_ms.append((time.perf_counter() - t) * 1000)
        return s


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except subprocess.CalledProcessError:
        return "uncommitted"


def run_episode(env, policy, node, lat, dyaw, kind, keep_frames):
    obs = env.place(node, lat, dyaw)
    policy.reset()
    cte0 = obs.cte
    trace, frames = [], []
    hold, status, rec_step = 0, None, None
    travelled, last_prog = 0.0, obs.progress
    t0 = time.perf_counter()
    max_steps = P.RECOVER_MAX_STEPS if kind == "recovery" else int(P.LAP_MAX_SEC * 25)
    for s in range(max_steps):
        steer = policy(obs)
        if keep_frames:
            frames.append(obs.image)
        trace.append((obs.cte, obs.yaw_err, steer, obs.pos[0], obs.pos[1], obs.speed))
        obs, ok = env.step(steer, P.THROTTLE)
        if not ok:
            status = "no_telemetry"
            break
        dp = (obs.progress - last_prog) % env.total_nodes
        if dp < 5:
            travelled += dp
        elif dp > env.total_nodes - 5:   # small backwards motion
            travelled -= env.total_nodes - dp
        last_prog = obs.progress
        if abs(obs.cte) > P.OFFTRACK_CTE:
            status = "offtrack"
            break
        if kind == "recovery":
            hold = hold + 1 if abs(obs.cte) < P.RECOVER_CTE else 0
            if hold >= P.RECOVER_HOLD:
                status, rec_step = "recovered", s + 1 - P.RECOVER_HOLD
                break
        else:
            if travelled >= P.LAP_NODES:
                status = "completed"
                break
            if time.perf_counter() - t0 > P.LAP_MAX_SEC:
                status = "timeout"
                break
    status = status or "timeout"
    trace.append((obs.cte, obs.yaw_err, float("nan"), obs.pos[0], obs.pos[1], obs.speed))
    tr = np.array(trace, dtype=np.float32)
    steers = tr[:-1, 2]
    row = {"start_id": P.start_id(node, lat, dyaw), "kind": kind, "node": node, "lat": lat, "dyaw": dyaw,
           "success": status in ("recovered", "completed"), "status": status, "cte0": round(cte0, 3),
           "steps": len(trace) - 1, "sec": round(time.perf_counter() - t0, 2),
           "control_hz": round((len(trace) - 1) / max(time.perf_counter() - t0, 1e-6), 2),
           "recover_sec": None if rec_step is None else round(rec_step / 20, 2),
           "nodes_travelled": round(travelled, 1), "max_abs_cte": round(float(np.abs(tr[:, 0]).max()), 3),
           "steer_delta_mean": round(float(np.abs(np.diff(steers)).mean()), 4) if len(steers) > 1 else None,
           "hit": obs.hit}
    return row, tr, frames


def summarize(rows, policy):
    rec = [r for r in rows if r["kind"] == "recovery"]
    comp = [r for r in rows if r["kind"] == "completion"]
    by_cell = {}
    for lat in P.OFFSETS:
        for y in P.YAWS:
            rs = [r for r in rec if r["lat"] == lat and r["dyaw"] == y]
            by_cell[f"l{lat:+.0f}_y{y:+.0f}"] = round(float(np.mean([r["success"] for r in rs])), 3) if rs else None
    out = {
        "completion_rate": round(float(np.mean([r["success"] for r in comp])), 3) if comp else None,
        "completion_nodes_mean": round(float(np.mean([r["nodes_travelled"] for r in comp])), 1) if comp else None,
        "recovery_rate": round(float(np.mean([r["success"] for r in rec])), 3) if rec else None,
        "recovery_rate_by_cell": by_cell,
        "recovery_sec_mean_success": (round(float(np.mean([r["recover_sec"] for r in rec if r["success"]])), 2)
                                      if any(r["success"] for r in rec) else None),
        "nodes_before_fail_mean": (round(float(np.mean([r["nodes_travelled"] for r in rows if not r["success"]])), 1)
                                   if any(not r["success"] for r in rows) else None),
        "steer_delta_mean": round(float(np.nanmean([r["steer_delta_mean"] or np.nan for r in rows])), 4),
        "control_hz_mean": round(float(np.mean([r["control_hz"] for r in rows])), 2),
        "episodes": len(rows),
    }
    if hasattr(policy, "infer_ms") and policy.infer_ms:
        out["infer_ms_mean"] = round(float(np.mean(policy.infer_ms)), 2)
        out["infer_ms_p99"] = round(float(np.percentile(policy.infer_ms, 99)), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="cnn", choices=["cnn", "pd"])
    ap.add_argument("--ckpt")
    ap.add_argument("--split", required=True, choices=["dev", "final"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--limit-starts", type=int, default=0, help="debug: only first N recovery starts")
    args = ap.parse_args()

    res_dir = ROOT / "results" / args.run
    res_dir.mkdir(parents=True, exist_ok=True)
    big = DATA / "runs" / args.run / f"eval_{args.split}"
    (big / "frames").mkdir(parents=True, exist_ok=True)
    policy = PDPolicy() if args.policy == "pd" else CNNPolicy(args.ckpt)

    env = DonkeyClient()
    rows, traces = [], {}
    n_fail_saved = 0
    ep_path = res_dir / f"episodes_{args.split}.jsonl"
    try:
        with ep_path.open("w") as f:
            nodes = P.DEV_NODES if args.split == "dev" else P.FINAL_NODES
            plan = [(n, 0.0, 0.0, "completion") for n in nodes]
            rs = P.starts(args.split)
            plan += [(n, lat, y, "recovery") for n, lat, y in (rs[:args.limit_starts] if args.limit_starts else rs)]
            for i, (n, lat, y, kind) in enumerate(plan):
                sid = P.start_id(n, lat, y)
                row, tr, frames = run_episode(env, policy, n, lat, y, kind, keep_frames=True)
                rows.append(row)
                traces[f"{kind}_{sid}"] = tr
                f.write(json.dumps(row) + "\n")
                f.flush()
                save = kind == "completion" or sid in SHOWCASE or (not row["success"] and n_fail_saved < MAX_FAIL_FRAMES)
                if save:
                    if kind == "recovery" and not row["success"] and sid not in SHOWCASE:
                        n_fail_saved += 1
                    d = big / "frames" / f"{kind}_{sid}"
                    d.mkdir(parents=True, exist_ok=True)
                    for k, im in enumerate(frames):
                        Image.fromarray(im).save(d / f"{k:05d}.jpg", quality=90)
                print(f"[{i + 1}/{len(plan)}] {kind} {sid} {row['status']} {row['sec']}s", flush=True)
    finally:
        env.close()
    np.savez_compressed(big / "traces.npz", **traces)
    summary = summarize(rows, policy)
    result_path = res_dir / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    result.setdefault("run", args.run)
    result["policy"] = policy.name
    result["commit"] = git_commit()
    result[f"eval_{args.split}"] = summary
    result[f"eval_{args.split}_time"] = time.strftime("%Y-%m-%d %H:%M")
    result["protocol"] = {k: getattr(P, k) for k in ("OFFTRACK_CTE", "RECOVER_CTE", "RECOVER_HOLD",
                                                      "RECOVER_MAX_STEPS", "LAP_NODES", "LAP_MAX_SEC", "THROTTLE")}
    result_path.write_text(json.dumps(result, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
