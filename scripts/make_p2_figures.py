"""v0.2 part 2 figures (outside the training range), from results/blocks/p2a_oor30, p2b_dist6, p2c_*.

Usage: .venv/bin/python -m scripts.make_p2_figures [--out DIR]
1) p2_oor_by_distance.png     recovery by lateral start distance (all 30 cells, both sides and headings pooled)
2) p2_disturbance_by_level.png pulse get-back rate by pulse length, lap completion by steering bias
3) p2_unseen_tracks.png        recovery and lap completion on the two unseen tracks
All rates here are over every start / pulse / lap (PD included as the reference line), not the PD-filtered
primary metrics of the verdicts. Colours as make_v02_figures (dataviz light palette, direct labels).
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

from scripts.make_v02_figures import GRID, INK, INK2, style  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
GROUPS = [("v02normal", "+10k normal", "#8a8f98"), ("v02recovery", "+10k recovery starts", "#257de0"),
          ("v02dagger", "+10k DAgger", "#00b894"), ("v02dart", "+10k DART", "#f47230")]
PD = ("pd", "PD expert", INK)


def rows(pattern):
    out = []
    for f in sorted(glob.glob(str(ROOT / "results" / "blocks" / pattern / "block*" / "episodes.jsonl"))):
        out += [json.loads(line) for line in open(f)]
    return out


def rate(acc, k):
    s, n = acc[k]
    return 100 * s / n if n else float("nan")


def tally(rs, keyf):
    acc = collections.defaultdict(lambda: [0, 0])
    for r in rs:
        k = keyf(r)
        if k is not None:
            acc[k][0] += int(r["success"])
            acc[k][1] += 1
    return acc


def label_ends(ax, xs, series, x_text):
    """Direct labels at the right end, nudged apart so they do not overlap."""
    ys = sorted(((v[-1], name, c) for name, c, v in series), key=lambda t: t[0])
    placed = []
    for y, name, c in ys:
        y2 = max(y, placed[-1] + 6.5) if placed else y
        placed.append(y2)
        ax.text(x_text, y2, name, color=INK, fontsize=9.5, va="center")
        ax.plot([xs[-1] + 0.03, x_text - 0.02], [y, y2], color=c, lw=0.8)


def fig_oor(out):
    rs = [r for r in rows("p2a_oor30") if r["kind"] == "oor"]
    acc = tally(rs, lambda r: (r["group"], abs(r["lat"])))
    xs = [2.5, 3.0, 3.5]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    style(ax)
    series = []
    for g, name, c in GROUPS + [PD]:
        ys = [rate(acc, (g, x)) for x in xs]
        ax.plot(xs, ys, color=c, lw=2, marker="o", ms=8, mec="white", mew=1.5, ls="--" if g == "pd" else "-")
        series.append((name, c, ys))
    ax.axvline(2.5, color=INK2, lw=0.8, ls=":")
    ax.text(2.52, 4, "edge of the recovery-start\ndata range (2.5)", color=INK2, fontsize=8.5, va="bottom")
    label_ends(ax, xs, series, 3.62)
    ax.set_xticks(xs)
    ax.set_xlim(2.4, 4.25)
    ax.set_ylim(0, 105)
    ax.set_xlabel("start distance from centre (sim units, both sides)", color=INK2, fontsize=10)
    ax.set_ylabel("recovery rate (%)", color=INK2, fontsize=10)
    ax.set_title("Recovery from starts outside the training range", color=INK, fontsize=12, loc="left")
    fig.text(0.01, -0.03, "12 blocks x 2 nodes x 30 cells (heading 0, +-20, +-30 deg pooled); 5 seeds per method. "
             "All starts, PD included.", color=INK2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "p2_oor_by_distance.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_dist(out):
    rs = rows("p2b_dist6")
    pul = tally([r for r in rs if r["kind"] == "pulse"], lambda r: (r["group"], r["level"]))
    bia = tally([r for r in rs if r["kind"] == "bias"], lambda r: (r["group"], r["level"]))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    for ax, acc, xs, title, xl in ((axes[0], pul, [0.2, 0.3, 0.4], "Steering pulse: back to the lane",
                                    "pulse length, full lock (s)"),
                                   (axes[1], bia, [0.2, 0.35, 0.5], "Constant steering bias: lap completed",
                                    "bias added to steering")):
        style(ax)
        series = []
        for g, name, c in GROUPS + [PD]:
            ys = [rate(acc, (g, x)) for x in xs]
            ax.plot(xs, ys, color=c, lw=2, marker="o", ms=8, mec="white", mew=1.5, ls="--" if g == "pd" else "-")
            series.append((name, c, ys))
        pad = (xs[-1] - xs[0]) * 0.08
        ax.set_xlim(xs[0] - pad, xs[-1] + pad)
        ax.set_xticks(xs)
        ax.set_xlabel(xl, color=INK2, fontsize=10)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    axes[0].set_ylim(-2, 105)
    axes[0].set_ylabel("success (%)", color=INK2, fontsize=10)
    handles = [plt.Line2D([], [], color=c, lw=2, marker="o", ms=7, ls="--" if g == "pd" else "-")
               for g, _, c in GROUPS + [PD]]
    fig.legend(handles, [n for _, n, _ in GROUPS + [PD]], loc="upper center", ncol=5, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 1.07))
    fig.text(0.01, -0.03, "12 blocks; per block and model: 3 pulse laps (3 pulses each) and 3 bias laps. "
             "All levels, PD included.", color=INK2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "p2_disturbance_by_level.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_tracks(out):
    tracks = [("p2c_minimonaco-track", "minimonaco"), ("p2c_warren-track", "warren")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    w = 0.16
    for ax, (tag, tname) in zip(axes, tracks):
        style(ax)
        acc = tally(rows(tag), lambda r: (r["group"], r["kind"]))
        for i, (g, name, c) in enumerate(GROUPS + [PD]):
            for j, kind in enumerate(("recovery", "completion")):
                v = rate(acc, (g, kind))
                x = j + (i - 2) * w
                ax.bar(x, v, width=w - 0.02, color=c if g != "pd" else "white", edgecolor=c, lw=1.2 if g == "pd" else 0)
                if v < 1:
                    ax.text(x, 1.5, "0", color=INK, fontsize=9, ha="center", va="bottom")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["recovery from\npart-1 starts", "lap\ncompletion"], color=INK2, fontsize=10)
        ax.set_title(f"Unseen track: {tname}", color=INK, fontsize=11, loc="left")
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("rate (%)", color=INK2, fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in GROUPS] + \
              [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK)]
    fig.legend(handles, [n for _, n, _ in GROUPS] + [PD[1]], loc="upper center", ncol=5, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 1.06))
    fig.text(0.01, -0.05, "4 blocks per track, 2 nodes x (15 starts + 1 lap) per model; 5 seeds per method.\n"
             "On minimonaco most failed recoveries are timeouts, not off-track: the models settle ~1.9 from the "
             "track's reference line.", color=INK2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "p2_unseen_tracks.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "figures"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_oor(out)
    fig_dist(out)
    fig_tracks(out)
    print("written to", out)


if __name__ == "__main__":
    main()
