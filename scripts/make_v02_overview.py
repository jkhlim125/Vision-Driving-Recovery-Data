"""v0.2 overview figures across part 1 and part 2.

Usage: .venv/bin/python -m scripts.make_v02_overview [--out DIR]
1) (superseded by scripts/make_v02_dist.py, which writes v02_overview.png; overview() kept for reference, not run)
2) p2_oor_grid.png        out-of-range recovery per start cell (offset x heading), per method and PD
3) v02_visited_cte.png    how far from the centre line each added dataset went (share of frames beyond |CTE|)
4) p2_oor_paths.png       top-down paths from one out-of-range start (node 81, offset +3, heading +20), all seeds/blocks
Rates are over all episodes, not the PD-filtered primary metrics of the part-2 verdicts.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.make_v02_figures import INK, INK2, style

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("~/portfolio-data/vision-driving").expanduser()
GROUPS = [("v02normal", "+10k normal", "#8c8c8c"), ("v02recovery", "+10k recovery starts", "#2b519c"),
          ("v02dagger", "+10k DAgger", "#007439"), ("v02dart", "+10k DART", "#a83825")]
PD = ("pd", "PD expert", INK)


def rows(pattern):
    out = []
    for f in sorted(glob.glob(str(ROOT / "results" / "blocks" / pattern / "block*" / "episodes.jsonl"))):
        out += [json.loads(line) for line in open(f)]
    return out


def rates(rs, kinds):
    acc = collections.defaultdict(lambda: [0, 0])
    for r in rs:
        if r["kind"] in kinds and r.get("status") != "no_telemetry":
            acc[r["group"]][0] += int(r["success"])
            acc[r["group"]][1] += 1
    return {g: 100 * s / n for g, (s, n) in acc.items() if n}


def overview(out):
    tracks = rows("p2c_*")
    tests = [("In training range\n(part 1, recovery)", rates(rows("final"), {"recovery"})),
             ("Out-of-range starts\n(recovery)", rates(rows("p2a_oor30"), {"oor"})),
             ("Steering pulse\n(back to lane)", rates(rows("p2b_dist6"), {"pulse"})),
             ("Steering bias\n(lap completed)", rates(rows("p2b_dist6"), {"bias"})),
             ("Unseen tracks\n(lap completed)", rates(tracks, {"completion"})),
             ("Unseen tracks\n(recovery)", rates(tracks, {"recovery"}))]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e6e8eb", lw=0.8)
    ys = np.arange(len(tests))[::-1]
    for y, (_, r) in zip(ys, tests):
        vals = [r.get(g) for g, _, _ in GROUPS]
        ax.plot([min(vals), max(vals)], [y, y], color="#d5d8dc", lw=6, solid_capstyle="round", zorder=1)
    for g, name, c in GROUPS + [PD]:
        xs = [r.get(g, np.nan) for _, r in tests]
        if g == "pd":
            ax.scatter(xs, ys, s=90, facecolor="white", edgecolor=c, lw=1.8, zorder=3, label=name, marker="D")
        else:
            ax.scatter(xs, ys, s=80, color=c, edgecolor="white", lw=1.2, zorder=4, label=name)
    ax.set_yticks(ys)
    ax.set_yticklabels([t for t, _ in tests], color=INK, fontsize=9.5)
    ax.set_xlim(-3, 103)
    ax.set_xlabel("success rate (%)", color=INK2, fontsize=10)
    ax.axhline(ys[0] - 0.5, color=INK2, lw=0.6, ls=":")
    ax.axhline(ys[3] - 0.5, color=INK2, lw=0.6, ls=":")
    ax.text(102, ys[0] - 0.42, "training track", color=INK2, fontsize=8.5, ha="right", va="bottom")
    ax.text(102, ys[3] - 0.42, "unseen tracks", color=INK2, fontsize=8.5, ha="right", va="bottom")
    ax.set_title("v0.2: success of each data-collection method in every test", color=INK, fontsize=12, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.13), ncol=5, frameon=False, fontsize=8.8,
              handletextpad=0.3, columnspacing=1.0)
    fig.text(0.01, -0.02, "All episodes of each test, 5 seeds per method; part 1: 12 blocks, part 2: 12 blocks per "
             "test (unseen tracks: 2 tracks x 4 blocks). Verdicts use the pre-registered metrics (docs/run-log.md).",
             color=INK2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "v02_overview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def oor_grid(out):
    acc = collections.defaultdict(lambda: [0, 0])
    for r in rows("p2a_oor30"):
        if r["kind"] == "oor":
            k = (r["group"], r["lat"], r["dyaw"])
            acc[k][0] += int(r["success"])
            acc[k][1] += 1
    lats = [-3.5, -3.0, -2.5, 2.5, 3.0, 3.5]
    yaws = [-30.0, -20.0, 0.0, 20.0, 30.0]
    fig, axes = plt.subplots(1, 5, figsize=(12.4, 3.4), sharey=True)
    cmap = plt.get_cmap("Blues")
    for ax, (g, name, _) in zip(axes, GROUPS + [PD]):
        M = np.array([[100 * acc[(g, la, y)][0] / max(1, acc[(g, la, y)][1]) for la in lats] for y in yaws])
        ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto", origin="lower")
        for i in range(len(yaws)):
            for j in range(len(lats)):
                v = M[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8.5, color="white" if v > 60 else INK)
        ax.set_xticks(range(len(lats)))
        ax.set_xticklabels([f"{la:+g}" for la in lats], fontsize=8.5, color=INK2)
        ax.set_yticks(range(len(yaws)))
        ax.set_yticklabels([f"{y:+.0f}°" for y in yaws], fontsize=8.5, color=INK2)
        ax.set_title(name, color=INK, fontsize=10, loc="left")
        ax.axvline(2.5, color="white", lw=2)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("start heading", color=INK2, fontsize=10)
    fig.supxlabel("start offset from centre (sim units)", color=INK2, fontsize=10, y=0.02)
    fig.suptitle("Out-of-range starts: recovery rate (%) per start cell", color=INK, fontsize=12, x=0.01, ha="left")
    fig.text(0.01, -0.08, "Offset and heading with the same sign face away from the centre. 12 blocks; each cell "
             "pools 2 of the 6 final nodes per block (models: 5 seeds).", color=INK2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "p2_oor_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def visited(out):
    sets = [("v01mb_normal", "base data (all methods)", "#c9ccd1"), ("v02_normal_s*", "+10k normal", "#8c8c8c"),
            ("v02_recovery_s*", "+10k recovery starts", "#2b519c"), ("v02_dagger_r*", "+10k DAgger", "#007439"),
            ("v02_dart_s*", "+10k DART", "#a83825")]
    xs = np.linspace(0, 4, 161)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    style(ax)
    for pat, name, c in sets:
        cte = []
        for f in glob.glob(str(DATA / "raw" / pat / "*" / "labels.csv")):
            with open(f) as fh:
                cte += [abs(float(r["cte"])) for r in csv.DictReader(fh)]
        cte = np.array(cte)
        share = [100 * (cte > x).mean() for x in xs]
        ax.plot(xs, share, color=c, lw=2.2 if "base" not in name else 2, ls="--" if "base" in name else "-",
                label=name)
    ax.set_yscale("log")
    ax.set_ylim(0.01, 100)
    ax.set_yticks([0.01, 0.1, 1, 10, 100])
    ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.axvspan(0, 2, color="#2b519c", alpha=0.05)
    ax.axvspan(2.5, 3.5, color="#a83825", alpha=0.06)
    ax.text(1.0, 0.013, "part-1 starts", color=INK2, fontsize=8.5, ha="center")
    ax.text(3.0, 0.013, "part-2 starts", color=INK2, fontsize=8.5, ha="center")
    ax.set_xlabel("distance from centre line |CTE| (sim units)", color=INK2, fontsize=10)
    ax.set_ylabel("frames farther than this (%)", color=INK2, fontsize=10)
    ax.set_title("How far from the centre each dataset went", color=INK, fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.text(0.01, -0.04, "Every collected frame: base 20k; each added dataset 10k per seed x 5 seeds. "
             "Off-track limit is 4.",
             color=INK2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "v02_visited_cte.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def paths(out, start="n081_l+3.0_y+20"):
    nodes = np.load(DATA / "runs" / "showcase" / "v02" / "track.npz")["nodes"]
    tr = collections.defaultdict(list)
    for f in glob.glob(str(DATA / "runs" / "blocks" / "p2a_oor30" / "block*" / "traces_part*.npz")):
        z = np.load(f)
        for k in z.files:
            if f"__oor__{start}__" in k:
                tr[k.split("__")[0].rsplit("_s", 1)[0]].append(z[k])
    res = collections.defaultdict(list)
    for r in rows("p2a_oor30"):
        if r["start_id"] == start:
            res[r["group"]].append(r["success"])
    node = int(start[1:4])
    c0 = nodes[node]
    d = nodes[(node + 1) % len(nodes)] - nodes[node]
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]])

    def local(xy):
        rel = xy - c0
        return np.stack([rel @ d, rel @ n], 1)

    tang = np.roll(nodes, -1, 0) - np.roll(nodes, 1, 0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)
    idx = [(node + i) % len(nodes) for i in range(-3, 14)]
    fig, axes = plt.subplots(1, 5, figsize=(12.4, 3.4), sharey=True)
    for ax, (g, name, c) in zip(axes, GROUPS + [PD]):
        for side in (-4, 4):
            e = local(nodes[idx] + side * nrm[idx])
            ax.plot(e[:, 0], e[:, 1], color=INK2, lw=0.9)
        cl = local(nodes[idx])
        ax.plot(cl[:, 0], cl[:, 1], color=INK2, lw=0.6, ls="--")
        for t in tr[g]:
            p = local(t[:, 3:5].astype(float))
            ax.plot(p[:, 0], p[:, 1], color=c, lw=1, alpha=0.55)
        k = res[g]
        ax.set_title(f"{name}\nrecovered {sum(k)}/{len(k)}", color=INK, fontsize=9.5, loc="left")
        e = np.vstack([local(nodes[idx] + sd * nrm[idx]) for sd in (-4, 4)])
        ax.set_xlim(e[:, 0].min() - 1, e[:, 0].max() + 4)
        ax.set_ylim(e[:, 1].min() - 4, e[:, 1].max() + 1)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle("Same out-of-range start (offset 3, facing 20° away), every seed and block", color=INK,
                 fontsize=12, x=0.01, ha="left", y=1.02)
    fig.text(0.01, -0.06, "Top-down view around the start, car starts at the left end of the paths. Solid lines: off-track "
             "limit (|CTE| = 4); dashed: centre line. 20 episodes per method (5 seeds x 4 blocks); PD is deterministic.", color=INK2, fontsize=8)
    fig.savefig(out / "p2_oor_paths.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "figures"))
    a = ap.parse_args()
    out = Path(a.out)
    oor_grid(out)
    visited(out)
    paths(out)
    print("written to", out)


if __name__ == "__main__":
    main()
