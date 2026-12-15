"""v0.2 main evaluation part 2: outside the training range (docs/run-log.md 2026-12-13 pre-registration, predictions_p2.json).

Three parts, same 21 models (v0.2 x 20 + PD), blocks as in part 1 (one sim launch = one background, all models,
shuffled order):
  A  oor   : recovery from starts outside the recovery-start data range (lat 2.5/3/3.5 x +-, heading 0/+-20/+-30)
  B  dist  : disturbances while driving a lap - full-lock steering pulses (3 lengths) and a constant steering bias
             (3 sizes); the disturbance is added to the executed steering, never shown to the model
  C  track : part-1 start cells and a lap on tracks never used for training (place_lift 0.5, see donkey.py)

Commands (from repo root):
  calibrate-oor     PD on the 6 dev nodes x 30 cells; cells where PD fails anywhere are excluded -> manifests/p2_oor_cells.json
  calibrate-dist    PD on the 6 dev nodes for every pulse length / bias size; levels PD fails are excluded -> manifests/p2_dist.json
  gate-track ENV    PD on 6 nodes x 15 cells + 6 laps of that track; pass = all recovered and completed -> manifests/p2_track_<env>.json
  block             one evaluation block: --part A|B|C --block N [--env ENV] --model name=ckpt ...
Rows written to results/blocks/<tag>/block<NN>/episodes.jsonl. Kinds: oor (success = recovered), pulse_lap (one per
lap; plus one row per scheduled pulse with kind pulse), bias (success = lap completed), recovery / completion (part C).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np

from src.envs.donkey import DonkeyClient
from src.envs.expert import PDExpert
from src.evaluation import protocol as P
from src.evaluation.block_eval import PAIRS, parse_model
from src.evaluation.evaluate import CNNPolicy, PDPolicy, git_commit, run_episode

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("~/portfolio-data/vision-driving").expanduser()
MAN = Path(os.environ.get("P2_MANIFESTS", ROOT / "manifests"))   # smoke tests point this elsewhere

OOR_LATS = (2.5, -2.5, 3.0, -3.0, 3.5, -3.5)
OOR_YAWS = (0.0, 20.0, -20.0, 30.0, -30.0)
PULSE_SECS = (0.2, 0.3, 0.4)      # smoke 12-13: PD went off track at 0.5 and 0.75 s (the pulse alone, not recovery)
PULSE_AT = (60, 160, 260)          # steps into the lap (3 s, 8 s, 13 s); laps take ~340 steps
PULSE_WINDOW = 100                 # steps after a pulse ends to get back
PULSE_BACK_CTE, PULSE_BACK_HOLD = 1.0, 20
BIAS = (0.2, 0.35, 0.5)            # smoke 12-13: 0.3 was completed by PD and recovery-start alike (too easy)
TRACK_BLOCKS = 4
PLACE_LIFT = 0.5
MAX_NO_TELEMETRY = 3


def sid(node, lat, dyaw):
    return f"n{node:03d}_l{lat:+.1f}_y{dyaw:+.0f}"


# ---- disturbance lap ---------------------------------------------------------------------------
def run_disturbed_lap(env, policy, node, mode, level, side):
    """Lap from the centre of `node`. mode 'pulse': at PULSE_AT steps steer is forced to +-1 for `level` seconds,
    sides alternate starting with `side`. mode 'bias': executed steer = model steer + side * level all lap.
    Returns (row, trace, pulse_outcomes)."""
    obs = env.place(node, 0.0, 0.0)
    policy.reset()
    n_pulse = int(round(level * 20)) if mode == "pulse" else 0
    sched = {a: (side if i % 2 == 0 else -side) for i, a in enumerate(PULSE_AT)} if mode == "pulse" else {}
    pulses = []                          # dicts: start, side, end, back_step (None = not back)
    trace, travelled, last, status, t0 = [], 0.0, obs.progress, None, time.perf_counter()
    active_until, active_side = -1, 0
    hold = 0
    for s in range(int(P.LAP_MAX_SEC * 25)):
        m = policy(obs)
        if s in sched:
            active_until, active_side = s + n_pulse, sched[s]
            pulses.append({"start": s, "side": active_side, "end": s + n_pulse, "back_step": None})
            hold = 0
        if s < active_until:
            ex = float(active_side)
        else:
            ex = float(np.clip(m + (side * level if mode == "bias" else 0.0), -1, 1))
        trace.append((obs.cte, obs.yaw_err, m, ex, obs.pos[0], obs.pos[1], obs.speed))
        obs, ok = env.step(ex, P.THROTTLE)
        if not ok:
            status = "no_telemetry"
            break
        dp = (obs.progress - last) % env.total_nodes
        travelled += dp if dp < 5 else 0
        last = obs.progress
        if pulses and s + 1 >= pulses[-1]["end"] and pulses[-1]["back_step"] is None \
                and s + 1 < pulses[-1]["end"] + PULSE_WINDOW:
            hold = hold + 1 if abs(obs.cte) < PULSE_BACK_CTE else 0
            if hold >= PULSE_BACK_HOLD:
                pulses[-1]["back_step"] = s + 1 - PULSE_BACK_HOLD - pulses[-1]["end"]
        if abs(obs.cte) > P.OFFTRACK_CTE:
            status = "offtrack"
            break
        if travelled >= P.LAP_NODES:
            status = "completed"
            break
        if time.perf_counter() - t0 > P.LAP_MAX_SEC:
            status = "timeout"
            break
    status = status or "timeout"
    trace.append((obs.cte, obs.yaw_err, np.nan, np.nan, obs.pos[0], obs.pos[1], obs.speed))
    tr = np.array(trace, np.float32)
    # every scheduled pulse is an outcome: not reached (lap ended earlier by off-track) counts as a failure,
    # not reached because the lap was completed first is recorded as None and left out
    outcomes = []
    for i, a in enumerate(PULSE_AT if mode == "pulse" else ()):
        p = next((q for q in pulses if q["start"] == a), None)
        if p is None:
            outcomes.append(None if status == "completed" else False)
        else:
            outcomes.append(p["back_step"] is not None)
    row = {"kind": f"{mode}_lap" if mode == "pulse" else "bias", "node": node, "mode": mode, "level": level, "side": side,
           "status": status, "success": status == "completed", "steps": len(tr) - 1, "nodes_travelled": round(travelled, 1),
           "mean_abs_cte": round(float(np.nanmean(np.abs(tr[:, 0]))), 3), "max_abs_cte": round(float(np.abs(tr[:, 0]).max()), 3),
           "pulses": pulses, "pulse_outcomes": outcomes}
    return row, tr, outcomes


# ---- calibration with the PD expert ------------------------------------------------------------
def calibrate_oor():
    env = DonkeyClient()
    pol, res = PDPolicy(), {}
    try:
        for n in P.DEV_NODES:
            for lat in OOR_LATS:
                for y in OOR_YAWS:
                    row, _, _ = run_episode(env, pol, n, lat, y, "recovery", keep_frames=False)
                    res.setdefault(f"l{lat:+.1f}_y{y:+.0f}", []).append(row["status"])
    finally:
        env.close()
    keep = sorted(c for c, v in res.items() if all(s == "recovered" for s in v))
    out = {"rule": "keep a cell only if PD recovers from it at all 6 dev nodes", "cells": keep,
           "excluded": {c: v for c, v in res.items() if c not in keep}, "commit": git_commit(),
           "time": time.strftime("%Y-%m-%d %H:%M")}
    (MAN / "p2_oor_cells.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if len(keep) < len(res) / 2:
        raise SystemExit(5)


def calibrate_dist():
    env = DonkeyClient()
    pol, out = PDPolicy(), {"pulse": {}, "bias": {}}
    try:
        for n in P.DEV_NODES:
            for d in PULSE_SECS:
                row, _, oc = run_disturbed_lap(env, pol, n, "pulse", d, 1)
                out["pulse"].setdefault(str(d), []).append({"status": row["status"], "pulses": oc})
            for b in BIAS:
                for side in (1, -1):
                    row, _, _ = run_disturbed_lap(env, pol, n, "bias", b, side)
                    out["bias"].setdefault(str(b), []).append(row["status"])
    finally:
        env.close()
    ok_p = [d for d in PULSE_SECS if all(r["status"] == "completed" and all(o is not False for o in r["pulses"])
                                         for r in out["pulse"][str(d)])]
    ok_b = [b for b in BIAS if all(s == "completed" for s in out["bias"][str(b)])]
    res = {"rule": "keep a level only if PD completes every dev lap and gets back after every pulse",
           "pulse_secs": ok_p, "bias": ok_b, "raw": out, "commit": git_commit(), "time": time.strftime("%Y-%m-%d %H:%M")}
    (MAN / "p2_dist.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if not ok_p and not ok_b:
        raise SystemExit(5)


def track_nodes(total):
    return [int(round(i * total / 6)) % total for i in range(6)]


def gate_track(env_id):
    env = DonkeyClient(env_id=env_id, place_lift=PLACE_LIFT)
    pol, st = PDPolicy(), []
    try:
        nodes = track_nodes(env.total_nodes)
        for n in nodes:
            st += [run_episode(env, pol, n, lat, y, "recovery", keep_frames=False)[0]["status"]
                   for lat in P.OFFSETS for y in P.YAWS]
            st.append(run_episode(env, pol, n, 0.0, 0.0, "completion", keep_frames=False)[0]["status"])
        total = env.total_nodes
    finally:
        env.close()
    ok = all(s in ("recovered", "completed") for s in st)
    out = {"env": env_id, "nodes": nodes, "total_nodes": total, "pass": ok,
           "statuses": {s: st.count(s) for s in set(st)}, "time": time.strftime("%Y-%m-%d %H:%M")}
    (MAN / f"p2_track_{env_id}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    raise SystemExit(0 if ok else 6)


# ---- blocks ------------------------------------------------------------------------------------
def plan(part, models, block, env_nodes=None):
    eps = []
    if part == "A":
        # all 30 cells (decision 12-13 01:10, docs/run-docs/run-log.md): no PD pre-filter; judged on starts PD recovers in the same block
        cells = [f"l{lat:+.1f}_y{y:+.0f}" for lat in OOR_LATS for y in OOR_YAWS]
        pair = PAIRS["final"][block % 3]
        for name, *_ in models:
            for n in pair:
                for c in cells:
                    lat, y = float(c.split("_")[0][1:]), float(c.split("_")[1][1:])
                    eps.append((name, n, lat, y, "oor", None, None))
    elif part == "B":
        # all levels (12-14 10:50, same logic as part A): judged where PD succeeded in the same block
        lv = {"pulse_secs": list(PULSE_SECS), "bias": list(BIAS)}
        n_p, n_b = PAIRS["final"][block % 3]
        side = 1 if block % 2 == 0 else -1
        for name, *_ in models:
            eps += [(name, n_p, 0.0, 0.0, "pulse", d, side) for d in lv["pulse_secs"]]
            eps += [(name, n_b, 0.0, 0.0, "bias", b, side) for b in lv["bias"]]
    else:
        nodes = env_nodes
        pair = (nodes[block % 3], nodes[block % 3 + 3])
        for name, *_ in models:
            for n in pair:
                eps.append((name, n, 0.0, 0.0, "completion", None, None))
                eps += [(name, n, lat, y, "recovery", None, None) for lat in P.OFFSETS for y in P.YAWS]
    random.Random(7919 * block + {"A": 1, "B": 2, "C": 3}[part]).shuffle(eps)
    return eps


def ep_key(name, n, lat, y, kind, lv, side):
    return f"{name}|{kind}|{sid(n, lat, y)}|{lv}|{side}"


def block(args):
    models = [parse_model(m) for m in args.model]
    res = ROOT / "results" / "blocks" / args.tag / f"block{args.block:02d}"
    big = DATA / "runs" / "blocks" / args.tag / f"block{args.block:02d}"
    res.mkdir(parents=True, exist_ok=True)
    big.mkdir(parents=True, exist_ok=True)
    ep_path, meta_path = res / "episodes.jsonl", res / "block.json"
    done = set()
    if ep_path.exists():
        for line in ep_path.read_text().splitlines():
            r = json.loads(line)
            if "key" in r:
                done.add(r["key"])
    env_id = args.env or None
    lift = PLACE_LIFT if args.part == "C" else 0.0
    nodes = None
    if args.part == "C":
        nodes = json.loads((MAN / f"p2_track_{env_id}.json").read_text())["nodes"]
    eps = plan(args.part, models, args.block, nodes)
    todo = [e for e in eps if ep_key(*e) not in done]
    if args.limit:
        todo = todo[:args.limit]
    if not todo:
        print("block already complete")
        return
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {
        "tag": args.tag, "part": args.part, "block": args.block, "env": env_id or "donkey-generated-track-v0",
        "models": {n: {"group": g, "seed": s, "ckpt": p} for n, g, s, p in models}, "parts": []}
    policies = {n: PDPolicy() if p == "pd" else CNNPolicy(str(Path(p).expanduser())) for n, _g, _s, p in models}
    info = {n: (g, s) for n, g, s, _ in models}
    part = len(meta["parts"])
    env = DonkeyClient(env_id=env_id, place_lift=lift) if env_id else DonkeyClient()
    bg = env.bg_signature(save_png=str(big / f"bg_part{part}.png"), node=(nodes[0] if nodes else 62))
    meta["parts"].append({"part": part, "bg": bg, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": git_commit(),
                          "episodes_before": len(done)})
    meta_path.write_text(json.dumps(meta, indent=1))
    traces, no_tel, t0 = {}, 0, time.perf_counter()
    try:
        with ep_path.open("a") as f:
            for i, (name, n, lat, y, kind, lv, side) in enumerate(todo):
                g, s = info[name]
                base = {"model": name, "group": g, "seed": s, "block": args.block, "part": part, "tag": args.tag,
                        "env": meta["env"], "order": i, "start_id": sid(n, lat, y),
                        "key": ep_key(name, n, lat, y, kind, lv, side)}
                if kind in ("oor", "recovery", "completion"):
                    row, tr, _ = run_episode(env, policies[name], n, lat, y,
                                             "recovery" if kind == "oor" else kind, keep_frames=False)
                    row.update(base, kind=kind, start_id=sid(n, lat, y))
                    f.write(json.dumps(row) + "\n")
                else:
                    row, tr, oc = run_disturbed_lap(env, policies[name], n, kind, lv, side)
                    row.update(base)
                    f.write(json.dumps(row) + "\n")
                    for j, o in enumerate(oc):
                        if o is not None:
                            f.write(json.dumps({**base, "key": base["key"] + f"|p{j}", "kind": "pulse", "level": lv,
                                                "pulse_index": j, "success": bool(o), "status": "back" if o else "not_back"}) + "\n")
                f.flush()
                traces[base["key"]] = tr
                no_tel = no_tel + 1 if row["status"] == "no_telemetry" else 0
                if no_tel >= MAX_NO_TELEMETRY:
                    raise RuntimeError("simulator stopped sending telemetry")
                if (i + 1) % 50 == 0:
                    el = time.perf_counter() - t0
                    print(f"{i + 1}/{len(todo)} episodes, {el / 60:.1f} min, eta {el / (i + 1) * (len(todo) - i - 1) / 60:.1f} min", flush=True)
    finally:
        env.close()
        np.savez_compressed(big / f"traces_part{part}.npz", **{k.replace("|", "__"): v for k, v in traces.items()})
        meta["parts"][-1].update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "episodes": len(traces),
                                  "minutes": round((time.perf_counter() - t0) / 60, 1)})
        meta_path.write_text(json.dumps(meta, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate-oor", "calibrate-dist", "gate-track", "block"])
    ap.add_argument("env_pos", nargs="?")
    ap.add_argument("--part", choices=["A", "B", "C"])
    ap.add_argument("--tag")
    ap.add_argument("--block", type=int)
    ap.add_argument("--env")
    ap.add_argument("--model", action="append")
    ap.add_argument("--limit", type=int, default=0, help="smoke only: first N episodes")
    ap.add_argument("--nodes", default="", help="smoke only: calibrate on these dev nodes (comma list)")
    a = ap.parse_args()
    if a.nodes:
        P.DEV_NODES = tuple(int(x) for x in a.nodes.split(","))
    if a.cmd == "calibrate-oor":
        calibrate_oor()
    elif a.cmd == "calibrate-dist":
        calibrate_dist()
    elif a.cmd == "gate-track":
        gate_track(a.env_pos)
    else:
        block(a)


if __name__ == "__main__":
    main()
