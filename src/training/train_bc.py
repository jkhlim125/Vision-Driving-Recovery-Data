"""Behavioral cloning of the PD expert's steering with PilotNet.

Usage (from repo root):
  caffeinate -i .venv/bin/python -m src.training.train_bc --data v01_normal --run v01_s0 --seed 0 [--epochs 30]
  v0.2: --data v01mb_normal,v02_dart_s0  (base first; extra sets are train-only)

Split is by session (fixed, independent of the training seed): manifests/<data>.json sessions sorted,
last 3 = test, 3 before = val, rest = train. Preprocessed arrays cached in processed/<data>.npz.
Writes ~/portfolio-data/vision-driving/runs/<run>/best.pt and results/<run>/result.json (train section)
plus results/<run>/curve.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.preprocess import preprocess
from src.models.pilotnet import PilotNet

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("~/portfolio-data/vision-driving").expanduser()
N_VAL, N_TEST = 3, 3


def _cache(data: str):
    cache = DATA / "processed" / f"{data}.npz"
    man = json.loads((ROOT / "manifests" / f"{data}.json").read_text())
    sids = sorted(s["id"] for s in man["sessions"])
    if not cache.exists():
        xs, ys, ss = [], [], []
        for sid in sids:
            d = DATA / "raw" / data / sid
            with (d / "labels.csv").open() as f:
                for r in csv.DictReader(f):
                    xs.append(preprocess(np.asarray(Image.open(d / r["image"]).convert("RGB"))))
                    ys.append(float(r["steer"]))
                    ss.append(sid)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, x=np.stack(xs), y=np.array(ys, np.float32), s=np.array(ss))
    return sids, np.load(cache)


def load(data: str):
    """`data` = base[,extra,...]. Val/test sessions come from the base set only (so every v0.2 condition is
    validated on the same frames); every session of an extra set goes to train."""
    names = data.split(",")
    sids, z = _cache(names[0])
    split = {"train": sids[:-(N_VAL + N_TEST)], "val": sids[-(N_VAL + N_TEST):-N_TEST], "test": sids[-N_TEST:]}
    x, y, s = z["x"], z["y"], z["s"]
    out = {k: (x[np.isin(s, v)], y[np.isin(s, v)]) for k, v in split.items()}
    for extra in names[1:]:
        esids, ez = _cache(extra)
        out["train"] = (np.concatenate([out["train"][0], ez["x"]]), np.concatenate([out["train"][1], ez["y"]]))
        split["train"] = split["train"] + [f"{extra}/{e}" for e in esids]
    return out, split


def mae(model, x, y, device, bs=512):
    model.eval()
    errs = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            p = model(torch.from_numpy(x[i:i + bs]).to(device)).cpu().numpy()
            errs.append(np.abs(p - y[i:i + bs]))
    return float(np.concatenate(errs).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-train", type=int, default=0, help="debug: cap training frames")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    t_load = time.perf_counter()
    d, split = load(args.data)
    xtr, ytr = d["train"]
    if args.max_train:
        xtr, ytr = xtr[:args.max_train], ytr[:args.max_train]
    load_sec = time.perf_counter() - t_load

    model = PilotNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    run_dir = DATA / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    res_dir = ROOT / "results" / args.run
    res_dir.mkdir(parents=True, exist_ok=True)
    best, curve, t0 = float("inf"), [], time.perf_counter()
    rng = np.random.default_rng(args.seed)
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(len(xtr))
        tot = 0.0
        for i in range(0, len(perm), args.bs):
            idx = perm[i:i + args.bs]
            xb = torch.from_numpy(xtr[idx]).to(device)
            yb = torch.from_numpy(ytr[idx]).to(device)
            loss = torch.nn.functional.mse_loss(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        val = mae(model, *d["val"], device)
        curve.append({"epoch": ep + 1, "train_mse": tot / len(perm), "val_mae": val, "sec": time.perf_counter() - t0})
        if val < best:
            best = val
            torch.save({"model": model.state_dict(), "epoch": ep + 1, "val_mae": val}, run_dir / "best.pt")
        print(f"epoch {ep + 1} train_mse {tot / len(perm):.5f} val_mae {val:.4f} {time.perf_counter() - t0:.0f}s", flush=True)
    with (res_dir / "curve.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve[0]))
        w.writeheader()
        w.writerows(curve)

    state = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(state["model"])
    ytr_all = d["train"][1]
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                         stderr=subprocess.DEVNULL).decode().strip()
    except subprocess.CalledProcessError:
        commit = "uncommitted"
    train = {
        "data": args.data, "split": split, "seed": args.seed, "epochs": args.epochs, "bs": args.bs, "lr": args.lr,
        "device": device, "n_train": int(len(xtr)), "n_val": int(len(d["val"][1])), "n_test": int(len(d["test"][1])),
        "best_epoch": state["epoch"], "val_mae": round(state["val_mae"], 5),
        "test_mae": round(mae(model, *d["test"], device), 5),
        "test_mae_predict_zero": round(float(np.abs(d["test"][1]).mean()), 5),
        "test_mae_predict_train_mean": round(float(np.abs(d["test"][1] - ytr_all.mean()).mean()), 5),
        "train_steer_abs_lt_0.05": round(float((np.abs(ytr_all) < 0.05).mean()), 3),
        "train_steer_mean_std": [round(float(ytr_all.mean()), 4), round(float(ytr_all.std()), 4)],
        "train_sec": round(time.perf_counter() - t0, 1), "load_sec": round(load_sec, 1),
        "ckpt": str(run_dir / "best.pt"), "commit": commit, "time": time.strftime("%Y-%m-%d %H:%M"),
    }
    rp = res_dir / "result.json"
    result = json.loads(rp.read_text()) if rp.exists() else {"run": args.run}
    result["train"] = train
    rp.write_text(json.dumps(result, indent=1))
    print(json.dumps(train, indent=1))


if __name__ == "__main__":
    main()
