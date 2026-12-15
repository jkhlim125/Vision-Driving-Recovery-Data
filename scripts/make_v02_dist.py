"""v0.2 distribution figures: how much results vary across seeds and backgrounds, and why the verdicts came out.

Usage: .venv/bin/python -m scripts.make_v02_dist [--out DIR]
1) v02_overview.png        one panel per test, same y axis and colours. Each dot = one (seed, block) cell
                           (all episodes of that cell); bar = mean, whisker = 95% two-stage bootstrap interval.
                           Part 1 includes v0.1 (evaluated in part 1 only). Replaces the earlier mean-only overview.
2) v02_verdicts.png        estimation plot of every pre-registered comparison (part 1: 3, part 2: 9 + 3): dots =
                           per-block difference (method minus +10k normal, seed-averaged), bar = verdict difference
                           and interval from the judgement files; lines at 0 and +-15 %p (delta).
3) v02_recovery_time.png   share of episodes recovered within t seconds (failures never recover), part 1 and
                           out-of-range starts.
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
import numpy as np

from src.evaluation.analyze_blocks import boot_means
from scripts.make_v02_figures import INK, INK2, style

ROOT = Path(__file__).resolve().parents[1]
GROUPS = [("v02normal", "+10k normal", "#8a8f98"), ("v02recovery", "+10k recovery starts", "#257de0"),
          ("v02dagger", "+10k DAgger", "#00b894"), ("v02dart", "+10k DART", "#f47230")]
V01 = ("v01mb", "v0.1 (no extra data)", "#4a4f57")
PD = ("pd", "PD expert", INK)
SHORT = {"v01mb": "v0.1", "v02normal": "norm.", "v02recovery": "rec.", "v02dagger": "DAgg.",
         "v02dart": "DART", "pd": "PD"}


def rows(pattern, tag_prefix=False):
    out = []
    for f in sorted(glob.glob(str(ROOT / "results" / "blocks" / pattern / "block*" / "episodes.jsonl"))):
        tag = Path(f).parents[1].name
        for line in open(f):
            r = json.loads(line)
            r["_u"] = f"{tag}:{r['block']:02d}"     # resumed parts merge into their block, tracks kept apart
            out.append(r)
    return out


def cells(rs, kinds):
    """{group: {seed: {unit: rate}}}"""
    acc = collections.defaultdict(lambda: [0, 0])
    for r in rs:
        if r["kind"] in kinds and r.get("status") != "no_telemetry":
            k = (r["group"], r["seed"], r["_u"])
            acc[k][0] += int(r["success"])
            acc[k][1] += 1
    out = collections.defaultdict(lambda: collections.defaultdict(dict))
    for (g, s, u), (k, n) in acc.items():
        out[g][s][u] = 100 * k / n
    return out


def matrix(c, g, units):
    seeds = sorted(c[g], key=lambda s: -1 if s is None else s)
    return np.array([[c[g][s].get(u, np.nan) for u in units] for s in seeds])


TESTS = [("Part 1: in training range", "final", {"recovery"}, True),
         ("Out-of-range starts", "p2a_oor30", {"oor"}, False),
         ("Steering pulse\n(back to lane)", "p2b_dist6", {"pulse"}, False),
         ("Steering bias\n(lap completed)", "p2b_dist6", {"bias"}, False),
         ("Unseen tracks\n(recovery)", "p2c_*", {"recovery"}, False),
         ("Unseen tracks\n(lap completed)", "p2c_*", {"completion"}, False)]


def overview(out):
    widths = [6 if v01 else 5 for *_, v01 in TESTS]
    fig, axes = plt.subplots(1, len(TESTS), figsize=(15, 4.6), sharey=True, gridspec_kw={"width_ratios": widths})
    rng = np.random.default_rng(0)
    for ax, (title, pat, kinds, v01) in zip(axes, TESTS):
        style(ax)
        c = cells(rows(pat), kinds)
        groups = ([V01] if v01 else []) + GROUPS + [PD]
        units = sorted({u for g in c for s in c[g] for u in c[g][s]})
        for i, (g, name, col) in enumerate(groups):
            if g not in c:
                continue
            M = matrix(c, g, units)
            v = M[~np.isnan(M)]
            jit = rng.uniform(-0.28, 0.28, len(v)) + rng.normal(0, 0.02, len(v))
            yj = np.clip(v + rng.uniform(-1.2, 1.2, len(v)), -1, 101)
            if g == "pd":
                ax.scatter(i + jit, yj, s=11, facecolor="white", edgecolor=col, lw=0.8, zorder=2)
            else:
                ax.scatter(i + jit, yj, s=11, color=col, alpha=0.45, lw=0, zorder=2)
            bm = boot_means([np.nan_to_num(M, nan=np.nanmean(M))], np.random.default_rng(1), 4000)[:, 0]
            lo, hi = np.quantile(bm, [0.025, 0.975])
            mean = np.nanmean(M)
            ax.plot([i - 0.36, i + 0.36], [mean, mean], color=INK, lw=2.2, zorder=4)
            ax.plot([i, i], [lo, hi], color=INK, lw=1.4, zorder=4)
            ax.text(i, 104, f"{mean:.0f}", ha="center", fontsize=8.5, color=INK)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([SHORT[g] for g, _, _ in groups], fontsize=8, color=INK2, rotation=0)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_title(title, color=INK, fontsize=10, loc="left", pad=16)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(-3, 108)
    axes[0].set_ylabel("success rate per seed x block (%)", color=INK2, fontsize=10)
    handles = [plt.Line2D([], [], ls="", marker="o", ms=6, color=col) for _, _, col in [V01] + GROUPS] + \
              [plt.Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=INK)]
    fig.legend(handles, [n for _, n, _ in [V01] + GROUPS + [PD]], loc="upper center", ncol=6, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 1.06))
    fig.text(0.01, -0.06, "Labels: norm. = +10k normal, rec. = +10k recovery starts, DAgg. = +10k DAgger. "
             "Dots: one seed in one block (all episodes; PD has one 'seed'). Bar: mean; whisker: 95% "
             "interval, blocks and seeds resampled. Number above: mean. Part 1 and the four part-2 tests on the training "
             "track: 12 blocks each; unseen tracks: 2 tracks x 4 blocks. v0.1 was evaluated in part 1 only.",
             color=INK2, fontsize=8.3, wrap=True)
    fig.tight_layout()
    fig.savefig(out / "v02_overview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def pd_filter(rs, metric):
    """Primary metrics of part 2 A/B: keep only starts / pulses / laps that PD got in the same block."""
    if metric == "oor":
        ok = {(r["_u"], r["start_id"]) for r in rs if r["group"] == "pd" and r["kind"] == "oor" and r["success"]}
        return [r for r in rs if r["kind"] == "oor" and (r["_u"], r["start_id"]) in ok]
    if metric == "pulse":
        ok = {(r["_u"], r["level"], r["pulse_index"]) for r in rs if r["group"] == "pd" and r["kind"] == "pulse" and r["success"]}
        return [r for r in rs if r["kind"] == "pulse" and (r["_u"], r["level"], r["pulse_index"]) in ok]
    ok = {(r["_u"], r["level"]) for r in rs if r["group"] == "pd" and r["kind"] == "bias" and r["success"]}
    return [r for r in rs if r["kind"] == "bias" and (r["_u"], r["level"]) in ok]


def verdicts(out):
    jb = ROOT / "results" / "blocks"
    j1 = json.loads((jb / "final" / "judgement.json").read_text())["verdicts"]
    jA = json.loads((jb / "p2_judgement_A.json").read_text())["verdicts"]
    jB = json.loads((jb / "p2_judgement_B.json").read_text())["verdicts"]
    jC = json.loads((jb / "p2_judgement_C.json").read_text())["verdicts"]
    fam = [("Part 1: in training range", rows("final"), {"recovery"}, None,
            {g: j1[k] for k, g in (("P1", "v02recovery"), ("P2", "v02dart"), ("P3", "v02dagger"))}, "98.3%"),
           ("Out-of-range starts", rows("p2a_oor30"), {"oor"}, "oor",
            {v["condition"]: v for v in jA.values()}, "98.3%"),
           ("Steering pulse", rows("p2b_dist6"), {"pulse"}, "pulse",
            {v["condition"]: v for v in jB.values() if v["metric"] == "pulse_pd_ok"}, "99.2%"),
           ("Steering bias", rows("p2b_dist6"), {"bias"}, "bias",
            {v["condition"]: v for v in jB.values() if v["metric"] == "bias_pd_ok"}, "99.2%"),
           ("Unseen tracks", rows("p2c_*"), {"recovery"}, None,
            {v["condition"]: v for v in jC.values()}, "98.3%")]
    order = ["v02recovery", "v02dagger", "v02dart"]
    col = {g: c for g, _, c in GROUPS}
    nm = {g: n for g, n, _ in GROUPS}
    fig, ax = plt.subplots(figsize=(8.4, 7.4))
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e6e8eb", lw=0.8)
    y = 0
    ticks, labels = [], []
    rng = np.random.default_rng(3)
    vlab = {"맞음": "correct", "틀림": "wrong", "판정 없음": "no verdict"}
    for title, rs, kinds, filt, jv, conf in fam:
        if filt:
            rs = pd_filter(rs, filt)
        c = cells(rs, kinds)
        units = sorted({u for g in c for s in c[g] for u in c[g][s]})
        base = np.nanmean(matrix(c, "v02normal", units), 0)
        ax.text(-58, y + 0.15, f"{title}  ({conf} interval)", color=INK, fontsize=9.5, fontweight="bold", va="bottom")
        y -= 0.9
        for g in order:
            d = np.nanmean(matrix(c, g, units), 0) - base
            ax.scatter(d + rng.normal(0, 0.4, len(d)), y + rng.uniform(-0.18, 0.18, len(d)), s=12, color=col[g],
                       alpha=0.5, lw=0, zorder=2)
            v = jv[g]
            lo, hi = (100 * x for x in v["ci"])
            ax.plot([lo, hi], [y, y], color=INK, lw=1.6, zorder=3)
            ax.plot([100 * v["diff"]] * 2, [y - 0.25, y + 0.25], color=INK, lw=2.4, zorder=4)
            ax.text(103, y, f"{100 * v['diff']:+.0f}  {vlab[v['verdict']]}", va="center", fontsize=9, color=INK)
            ticks.append(y)
            labels.append(nm[g].replace("+10k ", ""))
            y -= 0.8
        y -= 0.5
    for x, ls in ((0, "-"), (15, "--"), (-15, "--")):
        ax.axvline(x, color=INK2, lw=0.9 if x == 0 else 0.8, ls=ls, zorder=1)
    ax.text(15.5, y + 0.45, "+15 %p", color=INK2, fontsize=8.5)
    ax.text(-14.5, y + 0.45, "-15 %p", color=INK2, fontsize=8.5)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=9, color=INK2)
    ax.set_xlim(-60, 101)
    ax.set_ylim(y + 0.3, 1.2)
    ax.set_xlabel("difference from +10k normal (%p)", color=INK2, fontsize=10)
    ax.set_title("Every pre-registered comparison: per-block differences and verdicts", color=INK, fontsize=12,
                 loc="left")
    fig.text(0.01, -0.03, "Dots: per-block difference (seed-averaged). Black: verdict mean difference and interval "
             "(Bonferroni within each part). Correct = mean >= 15 and interval above 0; wrong = interval below 0 or "
             "inside +-15. Out-of-range and disturbance tests count only starts / pulses / laps PD got in the same "
             "block.", color=INK2, fontsize=8, wrap=True)
    fig.tight_layout()
    fig.savefig(out / "v02_verdicts.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def recovery_time(out):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), sharey=True)
    ts = np.linspace(0, 10, 201)
    for ax, (title, pat, kind, v01) in zip(axes, (("Part 1: in training range", "final", "recovery", True),
                                                 ("Out-of-range starts", "p2a_oor30", "oor", False))):
        style(ax)
        rs = [r for r in rows(pat) if r["kind"] == kind and r.get("status") != "no_telemetry"]
        for g, name, c in ([V01] if v01 else []) + GROUPS + [PD]:
            sec = np.array([r["recover_sec"] if r["success"] and r.get("recover_sec") is not None else np.inf
                            for r in rs if r["group"] == g])
            ax.plot(ts, [100 * (sec <= t).mean() for t in ts], color=c, lw=2, ls="--" if g == "pd" else "-",
                    label=name)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("seconds after the start", color=INK2, fontsize=10)
        ax.set_xlim(0, 10)
    axes[0].set_ylim(0, 102)
    axes[0].set_ylabel("recovered by then (%)", color=INK2, fontsize=10)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.text(0.01, -0.03, "Recovery = within 0.5 of the centre line, held 1 s; time is when the hold started. "
             "Episodes that never recovered keep each curve below 100%.\n"
             "Part 1 includes starts at offset 0 (3 of 15 cells), which count as recovered at 0 s.",
             color=INK2, fontsize=8.3)
    fig.tight_layout()
    fig.savefig(out / "v02_recovery_time.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "figures"))
    a = ap.parse_args()
    out = Path(a.out)
    overview(out)
    verdicts(out)
    recovery_time(out)
    print("written to", out)


if __name__ == "__main__":
    main()
