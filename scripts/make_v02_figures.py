"""v0.2 summary figures from the final evaluation (results/blocks/final) and training results.

Usage: .venv/bin/python -m scripts.make_v02_figures [--out DIR]
1) v02_recovery_by_offset.png  recovery rate by start offset, heading 0 and 15 degrees, per condition
2) v02_openloop_vs_closedloop.png  test MAE (open-loop) vs final recovery rate (closed-loop), one dot per seed
Colours: the portfolio site palette (navy, brick, green) + grey baseline; every series is directly
labelled because brick and green are hard to tell apart with red-green colour blindness.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
GROUPS = [("v02normal", "+10k normal", "#8c8c8c"), ("v02recovery", "+10k recovery starts", "#2b519c"),
          ("v02dart", "+10k DART", "#a83825"), ("v02dagger", "+10k DAgger", "#007439")]
INK, INK2, GRID = "#0c0d12", "#666666", "#e6e8eb"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def by_offset(rows, out):
    cell = collections.defaultdict(list)
    for r in rows:
        if r["kind"] == "recovery":
            cell[(r["group"], abs(r["lat"]), abs(r["dyaw"]))].append(r["success"])
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
    for ax, yaw in zip(axes, (0, 15)):
        style(ax)
        for g, name, c in GROUPS:
            ys = [100 * sum(cell[(g, o, yaw)]) / len(cell[(g, o, yaw)]) for o in (0, 1, 2)]
            ax.plot([0, 1, 2], ys, color=c, lw=2, marker="o", ms=8, mec="white", mew=1.5)
            if yaw == 15:
                ax.text(2.08, ys[-1], name, color=INK, fontsize=9.5, va="center")
        ax.set_xticks([0, 1, 2])
        ax.set_xlim(-0.15, 2.15 if yaw == 0 else 3.1)
        ax.set_xlabel("start offset from centre (sim units)", color=INK2, fontsize=10)
        ax.set_title(f"heading error {yaw}°", color=INK, fontsize=11, loc="left")
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("recovery rate (%)", color=INK2, fontsize=10)
    fig.suptitle("Recovery rate by start offset, final evaluation", color=INK, fontsize=12, x=0.01, ha="left")
    fig.text(0.01, -0.02, "12 blocks x 5 seeds per condition; offsets +/- pooled. v0.1 (no extra data) "
             "overlaps +10k normal and is omitted.", color=INK2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "v02_recovery_by_offset.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def open_vs_closed(analysis, out):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    for g, name, c in GROUPS:
        mae = [json.load(open(f))["train"]["test_mae"] for f in sorted(glob.glob(str(ROOT / f"results/{g}_s*/result.json")))]
        rec = [100 * v for v in analysis["groups"][g]["recovery_by_seed"]]
        ax.scatter(mae, rec, s=60, color=c, edgecolor="white", lw=1.2, zorder=3)
        left = g == "v02dagger"
        ax.text(min(mae) - 0.0008 if left else max(mae) + 0.0008, sum(rec) / len(rec), name, color=INK,
                fontsize=9.5, va="center", ha="right" if left else "left")
    ax.set_xlim(0.017, 0.050)
    ax.set_ylim(40, 103)
    ax.set_xlabel("open-loop steering error on held-out frames (MAE, lower = better)", color=INK2, fontsize=10)
    ax.set_ylabel("closed-loop recovery rate (%)", color=INK2, fontsize=10)
    ax.set_title("Open-loop steering error vs closed-loop recovery, per seed", color=INK, fontsize=12, loc="left")
    fig.text(0.01, -0.03, "One dot per seed. MAE on the same 3 held-out normal-driving sessions; predicting 0 "
             "gives 0.30.", color=INK2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "v02_openloop_vs_closedloop.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "figures"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for f in glob.glob(str(ROOT / "results/blocks/final/block*/episodes.jsonl")) for l in open(f)]
    by_offset(rows, out)
    open_vs_closed(json.load(open(ROOT / "results/blocks/final/analysis.json")), out)


if __name__ == "__main__":
    main()
