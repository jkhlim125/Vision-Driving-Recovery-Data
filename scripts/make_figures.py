"""Figures and videos for a set of runs (one condition, several seeds) on one eval split.

Usage (from repo root):
  .venv/bin/python -m scripts.make_figures --runs v01_s0,v01_s1,v01_s2 --split final --data v01_normal \
      --ref pd_ref --tag v01_final

Writes results/figures/<tag>_*.png (small, committed) and
~/portfolio-data/vision-driving/runs/<first run>/eval_<split>/videos/*.mp4 (+ one small gif into results/figures).
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from src.evaluation import protocol as P  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("~/portfolio-data/vision-driving").expanduser()
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titlecolor": INK, "figure.dpi": 150})


def episodes(run, split):
    return [json.loads(l) for l in (ROOT / "results" / run / f"episodes_{split}.jsonl").read_text().splitlines()]


def recovery_grid(runs, split, out, title):
    grid = np.zeros((len(P.YAWS), len(P.OFFSETS)))
    offs = sorted(P.OFFSETS)
    yaws = sorted(P.YAWS, reverse=True)
    n = np.zeros_like(grid)
    for run in runs:
        for r in episodes(run, split):
            if r["kind"] != "recovery":
                continue
            i, j = yaws.index(r["dyaw"]), offs.index(r["lat"])
            grid[i, j] += r["success"]
            n[i, j] += 1
    rate = grid / np.maximum(n, 1)
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    im = ax.imshow(rate, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(rate.shape[0]):
        for j in range(rate.shape[1]):
            ax.text(j, i, f"{rate[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if rate[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(offs)), [f"{o:+.0f}" for o in offs])
    ax.set_yticks(range(len(yaws)), [f"{y:+.0f}°" for y in yaws])
    ax.set_xlabel("start lateral offset (CTE units; lane edge ≈ ±2)")
    ax.set_ylabel("start heading error")
    ax.set_title(title, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).outline.set_visible(False)
    fig.text(0.01, 0.01, f"n = {int(n.sum())} episodes ({len(runs)} seeds × 6 nodes per cell)", color=INK2, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def train_states(data):
    man = json.loads((ROOT / "manifests" / f"{data}.json").read_text())
    sids = sorted(s["id"] for s in man["sessions"])[:-6]
    cte, yaw = [], []
    for sid in sids:
        with (DATA / "raw" / data / sid / "labels.csv").open() as f:
            for r in csv.DictReader(f):
                cte.append(float(r["cte"]))
                yaw.append(float(r["yaw_err"]))
    return np.array(cte), np.array(yaw)


def model_states(runs, split):
    cte, yaw = [], []
    for run in runs:
        z = np.load(DATA / "runs" / run / f"eval_{split}" / "traces.npz")
        for k in z.files:
            cte.append(z[k][:, 0])
            yaw.append(z[k][:, 1])
    return np.concatenate(cte), np.concatenate(yaw)


def visited_states(runs, split, data, out, title):
    tc, ty = train_states(data)
    mc, my = model_states(runs, split)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4))
    for ax, a, b, rng, lab in ((axes[0], tc, mc, (-4.5, 4.5), "CTE (lane edge ≈ ±2, off-track > 4)"),
                               (axes[1], ty, my, (-45, 45), "heading error (deg)")):
        bins = np.linspace(*rng, 46)
        ax.hist(np.clip(a, *rng), bins=bins, density=True, histtype="step", lw=2, color=BLUE)
        ax.hist(np.clip(b, *rng), bins=bins, density=True, histtype="step", lw=2, color=ORANGE)
        ax.set_yscale("log")
        ax.set_xlabel(lab)
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0].set_ylabel("density (log)")
    axes[0].plot([], [], color=BLUE, lw=2, label="training data (PD expert)")
    axes[0].plot([], [], color=ORANGE, lw=2, label="CNN closed-loop (eval)")
    fig.suptitle(title, x=0.01, y=0.98, ha="left", fontsize=10, color=INK)
    fig.legend(loc="upper left", bbox_to_anchor=(0.01, 0.91), frameon=False, fontsize=7, ncol=2)
    fig.text(0.01, 0.01, f"training frames {len(tc):,} · eval steps {len(mc):,}; values outside range piled at edges",
             color=INK2, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 0.84))
    fig.savefig(out)
    plt.close(fig)


def track_xy(run_any):
    raw = json.loads((ROOT / "logs" / "track_generated_track.json").read_text())
    return np.array([[float(m["pos_x"]), float(m["pos_z"])] for m in raw])


def trajectories(run, ref, split, sids, out, title):
    nodes = track_xy(run)
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    closed = np.vstack([nodes, nodes[:1]])
    ax.plot(closed[:, 0], closed[:, 1], color=GRID, lw=14, solid_capstyle="round", zorder=0)
    ax.plot(closed[:, 0], closed[:, 1], color="#bdbdbd", lw=0.8, ls="--", zorder=1)
    zr = np.load(DATA / "runs" / ref / f"eval_{split}" / "traces.npz") if ref else None
    zm = np.load(DATA / "runs" / run / f"eval_{split}" / "traces.npz")
    for k, sid in enumerate(sids):
        key = f"recovery_{sid}"
        if zr is not None and key in zr.files:
            ax.plot(zr[key][:, 3], zr[key][:, 4], color=BLUE, lw=2, label="PD expert" if k == 0 else None)
        m = zm[key]
        ax.plot(m[:, 3], m[:, 4], color=ORANGE, lw=2, label="CNN" if k == 0 else None)
        ax.plot(m[0, 3], m[0, 4], "o", ms=6, mfc="white", mec=INK, zorder=5)
        if abs(m[-1, 0]) > P.OFFTRACK_CTE:
            ax.plot(m[-1, 3], m[-1, 4], "x", ms=8, mew=2, color=INK, zorder=5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="center", frameon=False, fontsize=7)
    ax.set_title(title, loc="left")
    fig.text(0.01, 0.01, "○ start · × off-track (|CTE| > 4) · grey = track (width not to scale)", color=INK2, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def learning_curves(runs, out, title):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.3))
    for k, run in enumerate(runs):
        rows = list(csv.DictReader((ROOT / "results" / run / "curve.csv").open()))
        ep = [int(r["epoch"]) for r in rows]
        axes[0].plot(ep, [float(r["train_mse"]) for r in rows], color=BLUE, lw=1.5, alpha=1 - 0.25 * k)
        axes[1].plot(ep, [float(r["val_mae"]) for r in rows], color=BLUE, lw=1.5, alpha=1 - 0.25 * k)
    axes[0].set_title("train MSE", loc="left", fontsize=9)
    axes[1].set_title("validation MAE (steer)", loc="left", fontsize=9)
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.set_yscale("log")
        ax.grid(axis="y", color=GRID, lw=0.6)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK)
    fig.text(0.01, 0.01, f"{len(runs)} seeds (lighter = later seed)", color=INK2, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    fig.savefig(out)
    plt.close(fig)


def video(run, split, ep_dir_name, out_mp4, gif=None):
    d = DATA / "runs" / run / f"eval_{split}" / "frames" / ep_dir_name
    z = np.load(DATA / "runs" / run / f"eval_{split}" / "traces.npz")
    tr = z[ep_dir_name] if ep_dir_name in z.files else None
    frames = sorted(d.glob("*.jpg"))
    if not frames:
        return False
    tmp = out_mp4.parent / f"_{ep_dir_name}"
    tmp.mkdir(parents=True, exist_ok=True)
    for k, f in enumerate(frames):
        im = Image.open(f).convert("RGB").resize((320, 240), Image.NEAREST)
        canvas = Image.new("RGB", (320, 262), "black")
        canvas.paste(im, (0, 0))
        if tr is not None and k < len(tr):
            cte, yaw, steer = tr[k, 0], tr[k, 1], tr[k, 2]
            ImageDraw.Draw(canvas).text((4, 245), f"t={k / 20:4.1f}s  CTE={cte:+.2f}  heading={yaw:+.0f}°  steer={steer:+.2f}",
                                        fill="white")
        canvas.save(tmp / f"{k:05d}.png")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "20", "-i", str(tmp / "%05d.png"),
                    "-pix_fmt", "yuv420p", str(out_mp4)], check=True)
    if gif:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out_mp4), "-vf",
                        "fps=8,scale=200:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=48[p];[b][p]paletteuse",
                        str(gif)], check=True)
    for f in tmp.glob("*.png"):
        f.unlink()
    tmp.rmdir()
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ref", default="")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    runs = args.runs.split(",")
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    t = args.tag
    recovery_grid(runs, args.split, fig_dir / f"{t}_recovery_grid.png",
                  f"CNN recovery rate ({args.split} nodes)")
    if args.ref:
        recovery_grid([args.ref], args.split, fig_dir / f"{t}_recovery_grid_pd.png",
                      f"PD expert recovery rate ({args.split} nodes)")
    visited_states(runs, args.split, args.data, fig_dir / f"{t}_visited_states.png",
                   "Training-data states vs CNN driving states")
    eps0 = episodes(runs[0], args.split)
    two = [r for r in eps0 if r["kind"] == "recovery" and abs(r["lat"]) == 2]
    sids = [r["start_id"] for r in two if not r["success"]][:2] + [r["start_id"] for r in two if r["success"]][:2]
    trajectories(runs[0], args.ref, args.split, sids, fig_dir / f"{t}_trajectories.png",
                 f"Offset ±2 starts: CNN vs PD ({runs[0]})")
    if all((ROOT / "results" / r / "curve.csv").exists() for r in runs):
        learning_curves(runs, fig_dir / f"{t}_learning_curves.png", "PilotNet training (behavioral cloning)")
    made = []

    def has_frames(run, r):
        return (DATA / "runs" / run / f"eval_{args.split}" / "frames" / f"{r['kind']}_{r['start_id']}").exists()

    picks = {}
    for run in runs:
        for r in episodes(run, args.split):
            if not has_frames(run, r):
                continue
            if r["kind"] == "completion":
                picks.setdefault("lap_" + ("success" if r["success"] else "fail"), (run, r))
            elif abs(r["lat"]) == 2:
                picks.setdefault("recovery_" + ("success" if r["success"] else "fail"), (run, r))
    for name, (run, r) in sorted(picks.items()):
        vids = DATA / "runs" / run / f"eval_{args.split}" / "videos"
        out = vids / f"{name}_{r['start_id']}.mp4"
        gif = fig_dir / f"{t}_{name}.gif" if name in ("lap_fail", "recovery_fail", "recovery_success") else None
        if video(run, args.split, f"{r['kind']}_{r['start_id']}", out, gif):
            made.append(str(out))
    print(json.dumps({"figures": sorted(str(p) for p in fig_dir.glob(f"{t}_*")), "videos": made}, indent=1))


if __name__ == "__main__":
    main()
