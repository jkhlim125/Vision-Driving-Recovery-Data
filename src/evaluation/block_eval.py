"""Evaluate several models in one simulator launch (= one background) - an evaluation block.

Design (docs/run-log.md 2026-12-11 overhaul): one launch, every model, the same starts, episode order
shuffled. A block covers one node pair of the split: 15 recovery cells + 1 completion per node, per model.
Background difficulty is shared by all models in the block, so model comparisons are paired by block.

Usage (from repo root):
  .venv/bin/python -m src.evaluation.block_eval --tag pilot_dev --split dev --block 0 \
      --model v01mb_s0=~/portfolio-data/vision-driving/runs/v01mb_s0/best.pt --model pd=pd ...

Writes
  results/blocks/<tag>/block<NN>/episodes.jsonl   one line per episode (model, group, seed, block, start, ...)
  results/blocks/<tag>/block<NN>/block.json       background signature, node pair, models, order seed, timing
  ~/portfolio-data/vision-driving/runs/blocks/<tag>/block<NN>/{bg.png,traces.npz}
Re-running the same command resumes: episodes already in episodes.jsonl are skipped. A resumed block runs in a
new launch (new background), so it is recorded as a separate part and flagged in block.json.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np

from src.envs.donkey import DonkeyClient
from src.evaluation import protocol as P
from src.evaluation.evaluate import CNNPolicy, PDPolicy, git_commit, run_episode

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("~/portfolio-data/vision-driving").expanduser()
# Node pairs per block, cycled by block index (3 blocks cover the 6 nodes of a split once).
PAIRS = {"dev": [(5, 72), (100, 14), (32, 42)], "final": [(24, 90), (105, 62), (81, 48)]}
MAX_NO_TELEMETRY = 3


def parse_model(spec: str):
    name, _, path = spec.partition("=")
    m = re.match(r"^(.*)_s(\d+)$", name)
    group, seed = (m.group(1), int(m.group(2))) if m else (name, None)
    return name, group, seed, (path or name)


def plan_episodes(models, pair, order_seed):
    eps = []
    for name, *_ in models:
        for n in pair:
            eps.append((name, n, 0.0, 0.0, "completion"))
            eps += [(name, n, lat, y, "recovery") for lat in P.OFFSETS for y in P.YAWS]
    random.Random(order_seed).shuffle(eps)
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", required=True, choices=["dev", "final"])
    ap.add_argument("--block", type=int, required=True)
    ap.add_argument("--model", action="append", required=True, help="name=ckpt_path, or pd=pd")
    ap.add_argument("--limit", type=int, default=0, help="debug: run only the first N shuffled episodes")
    args = ap.parse_args()

    models = [parse_model(m) for m in args.model]
    pair = PAIRS[args.split][args.block % 3]
    order_seed = 1000 * args.block + 17
    res = ROOT / "results" / "blocks" / args.tag / f"block{args.block:02d}"
    big = DATA / "runs" / "blocks" / args.tag / f"block{args.block:02d}"
    res.mkdir(parents=True, exist_ok=True)
    big.mkdir(parents=True, exist_ok=True)
    ep_path, meta_path = res / "episodes.jsonl", res / "block.json"

    done = set()
    if ep_path.exists():
        for line in ep_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["model"], r["start_id"], r["kind"]))
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {
        "tag": args.tag, "split": args.split, "block": args.block, "pair": pair, "order_seed": order_seed,
        "models": {n: {"group": g, "seed": s, "ckpt": p} for n, g, s, p in models}, "parts": []}

    policies = {}
    for name, _g, _s, path in models:
        policies[name] = PDPolicy() if path == "pd" else CNNPolicy(str(Path(path).expanduser()))
    plan = plan_episodes(models, pair, order_seed)
    if args.limit:
        plan = plan[:args.limit]
    todo = [e for e in plan if (e[0], P.start_id(e[1], e[2], e[3]), e[4]) not in done]
    if not todo:
        print("block already complete")
        return

    part = len(meta["parts"])
    env = DonkeyClient()
    bg = env.bg_signature(save_png=str(big / f"bg_part{part}.png"))
    meta["parts"].append({"part": part, "bg": bg, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                          "commit": git_commit(), "episodes_before": len(done)})
    meta["resumed"] = part > 0
    meta_path.write_text(json.dumps(meta, indent=1))
    traces_path = big / f"traces_part{part}.npz"
    traces, no_tel, t0 = {}, 0, time.perf_counter()
    model_info = {n: (g, s) for n, g, s, _ in models}
    try:
        with ep_path.open("a") as f:
            for i, (name, n, lat, y, kind) in enumerate(todo):
                row, tr, _ = run_episode(env, policies[name], n, lat, y, kind, keep_frames=False)
                g, s = model_info[name]
                row.update({"model": name, "group": g, "seed": s, "block": args.block, "part": part,
                            "split": args.split, "tag": args.tag, "bg_bottom_rgb": bg["bottom_rgb"],
                            "order": i})
                f.write(json.dumps(row) + "\n")
                f.flush()
                traces[f"{name}|{kind}|{row['start_id']}"] = tr
                no_tel = no_tel + 1 if row["status"] == "no_telemetry" else 0
                if no_tel >= MAX_NO_TELEMETRY:
                    raise RuntimeError("simulator stopped sending telemetry")
                if (i + 1) % 25 == 0:
                    el = time.perf_counter() - t0
                    print(f"{i + 1}/{len(todo)} episodes, {el / 60:.1f} min, eta {el / (i + 1) * (len(todo) - i - 1) / 60:.1f} min",
                          flush=True)
    finally:
        env.close()
        np.savez_compressed(traces_path, **traces)
        meta["parts"][-1].update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                                  "episodes": len(traces), "minutes": round((time.perf_counter() - t0) / 60, 1),
                                  "infer_ms_mean": {n: round(float(np.mean(p.infer_ms)), 2)
                                                    for n, p in policies.items() if getattr(p, "infer_ms", None)}})
        meta_path.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
