"""Analyse block evaluations: recovery rate per model group with block/seed-aware intervals, variance components,
and the number of blocks k needed for v0.2 (rule fixed in docs/run-log.md, 2026-12-11 overhaul step 2).

Usage (from repo root):
  .venv/bin/python -m src.evaluation.analyze_blocks --tag pilot_dev
  .venv/bin/python -m src.evaluation.analyze_blocks --tag pilot_dev --power v01mb --vs v01
Writes results/blocks/<tag>/analysis.json and prints a short report.

Unit of analysis: a cell = (group, seed, block) recovery rate over its 30 recovery episodes (2 nodes x 15 starts).
Episodes inside a cell share background and model, so they are not independent; no episode-level binomial CIs.
Intervals: two-stage bootstrap (blocks resampled jointly for all groups = paired by background; seeds resampled
within each group). Cross-check: linear mixed model on cell rates (group fixed, block and seed random).
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
N_BOOT = 5000
K_CANDIDATES = (3, 6, 9, 12)


def load(tag):
    rows = []
    for f in sorted((ROOT / "results" / "blocks" / tag).glob("block*/episodes.jsonl")):
        rows += [json.loads(line) for line in f.read_text().splitlines()]
    return rows


def block_key(r):
    """A resumed block ran in a new launch (new background), so each part is its own blocking unit."""
    return f"{r['block']:02d}" if not r.get("part") else f"{r['block']:02d}.{r['part']}"


def cells(rows, kind="recovery", key=None):
    """{group: {seed: {block: (successes, n)}}}"""
    key = key or block_key
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0])))
    for r in rows:
        if r["kind"] != kind or r["status"] == "no_telemetry":
            continue
        c = acc[r["group"]][r["seed"]][key(r)]
        c[0] += int(r["success"])
        c[1] += 1
    return acc


def matrix(acc, group, blocks):
    seeds = sorted(acc[group], key=lambda s: -1 if s is None else s)
    R = np.full((len(seeds), len(blocks)), np.nan)
    N = np.zeros_like(R)
    for i, s in enumerate(seeds):
        for j, b in enumerate(blocks):
            k, n = acc[group][s].get(b, (0, 0))
            if n:
                R[i, j], N[i, j] = k / n, n
    return seeds, R, N


def boot_means(Rs, rng, n_boot=N_BOOT):
    """Rs: list of (S_g x B) rate matrices sharing the block axis. Returns (n_boot x len(Rs)) bootstrap means."""
    B = Rs[0].shape[1]
    bidx = rng.integers(0, B, size=(n_boot, B))
    wb = np.stack([np.bincount(r, minlength=B) for r in bidx]).astype(float)        # n_boot x B
    out = []
    for R in Rs:
        S = R.shape[0]
        sidx = rng.integers(0, S, size=(n_boot, S))
        ws = np.stack([np.bincount(r, minlength=S) for r in sidx]).astype(float)    # n_boot x S
        out.append(((ws @ np.nan_to_num(R)) * wb).sum(1) / (S * B))
    return np.stack(out, 1)


def var_components(R, N):
    """Two-way ANOVA without replication on an S x B rate matrix (method of moments, clipped at 0)."""
    S, B = R.shape
    g = R.mean()
    rm, cm = R.mean(1), R.mean(0)
    ms_s = B * rm.var(ddof=1) if S > 1 else np.nan
    ms_b = S * cm.var(ddof=1) if B > 1 else np.nan
    ms_e = ((R - rm[:, None] - cm[None, :] + g) ** 2).sum() / max((S - 1) * (B - 1), 1)
    binom = float(np.mean(R * (1 - R) / np.maximum(N, 1)))
    return {"mean": float(g), "sd_seed": float(np.sqrt(max((ms_s - ms_e) / B, 0))) if S > 1 else None,
            "sd_block": float(np.sqrt(max((ms_b - ms_e) / S, 0))) if B > 1 else None,
            "sd_seed_x_block": float(np.sqrt(max(ms_e - binom, 0))), "sd_binomial": float(np.sqrt(binom)),
            "ms_e": float(ms_e), "S": S, "B": B}


def sd_group_x_block(Ra, Rb, ms_a, ms_b):
    d = np.nanmean(Ra, 0) - np.nanmean(Rb, 0)
    v = d.var(ddof=1) - ms_a / Ra.shape[0] - ms_b / Rb.shape[0]
    return float(np.sqrt(max(v / 2, 0))), d.tolist()


def conservative_components(Ra, Na, Rb, Nb, q=0.8, n_boot=500, rng=None):
    """Variance components are poorly estimated from ~6 blocks and 5 seeds, and a low estimate would pick too
    few blocks. Resample blocks (jointly) and seeds (per group) and take the q-quantile of each SD
    (rule refined before the pilot ran, docs/run-log.md 2026-12-11 overhaul step 3)."""
    rng = rng or np.random.default_rng(7)
    S, B = Ra.shape
    draws = defaultdict(list)
    for _ in range(n_boot):
        bi = rng.integers(0, B, B)
        si = rng.integers(0, S, S)
        vc = var_components(Ra[si][:, bi], Na[si][:, bi])
        for k in ("sd_seed", "sd_block", "sd_seed_x_block"):
            draws[k].append(vc[k])
        if Rb is not None:
            sj = rng.integers(0, Rb.shape[0], Rb.shape[0])
            vb = var_components(Rb[sj][:, bi], Nb[sj][:, bi])
            draws["sd_gxb"].append(sd_group_x_block(Ra[si][:, bi], Rb[sj][:, bi], vc["ms_e"], vb["ms_e"])[0])
    return {k: float(np.quantile(v, q)) for k, v in draws.items()}


def power(p0, comps, k, delta=0.10, seeds=5, n_ep=30, n_sim=400, n_boot=400, rng=None, alpha=0.05):
    """Share of simulated v0.2-style comparisons (2 conditions x `seeds` seeds x k blocks) whose two-stage bootstrap
    (1 - alpha) interval for the difference excludes 0 on the correct side."""
    rng = rng or np.random.default_rng(0)
    hit = 0
    for _ in range(n_sim):
        v = rng.normal(0, comps["sd_block"], k)
        Rs = []
        for c in (0, 1):
            u = rng.normal(0, comps["sd_seed"], seeds)[:, None]
            w = rng.normal(0, comps["sd_gxb"], k)[None, :]
            e = rng.normal(0, comps["sd_seed_x_block"], (seeds, k))
            p = np.clip(p0 + delta * c + u + v[None, :] + w + e, 0.005, 0.995)
            Rs.append(rng.binomial(n_ep, p) / n_ep)
        bm = boot_means(Rs, rng, n_boot)
        diff = bm[:, 1] - bm[:, 0]
        hit += np.quantile(diff, alpha / 2) > 0
    return hit / n_sim


def mixed_model(acc, groups, blocks):
    try:
        import pandas as pd
        import statsmodels.formula.api as smf
    except ImportError:
        return {"error": "statsmodels not installed"}
    recs = []
    for g in groups:
        for s in acc[g]:
            for b in blocks:
                k, n = acc[g][s].get(b, (0, 0))
                if n:
                    recs.append({"rate": k / n, "group": g, "block": str(b), "seedkey": f"{g}_{s}"})
    df = pd.DataFrame(recs)
    try:
        m = smf.mixedlm("rate ~ C(group, Treatment(reference=%r))" % groups[0], df, groups=df["block"],
                        vc_formula={"seed": "0 + C(seedkey)"}).fit(reml=True)
        ci = m.conf_int()
        return {"reference": groups[0],
                "effects": {k: {"coef": round(float(m.params[k]), 4), "ci95": [round(float(ci.loc[k, 0]), 4),
                                                                               round(float(ci.loc[k, 1]), 4)]}
                            for k in m.params.index if k.startswith("C(group")},
                "converged": bool(m.converged)}
    except Exception as ex:   # small pilots can fail to fit; the bootstrap is the primary interval
        return {"error": repr(ex)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--power", help="group whose variance components set k (e.g. v01mb)")
    ap.add_argument("--vs", help="second group in the same blocks, for the group x block term (e.g. v01)")
    ap.add_argument("--delta", type=float, default=0.10)
    a = ap.parse_args()
    rows = load(a.tag)
    if not rows:
        raise SystemExit("no episodes")
    rng = np.random.default_rng(12345)
    acc = cells(rows)
    blocks = sorted({block_key(r) for r in rows})
    groups = sorted(acc)
    out = {"tag": a.tag, "blocks": blocks, "episodes": len(rows), "groups": {}}

    mats = {g: matrix(acc, g, blocks) for g in groups}
    bm = boot_means([mats[g][1] for g in groups], rng)
    for i, g in enumerate(groups):
        seeds, R, N = mats[g]
        comp = [r for r in rows if r["group"] == g and r["kind"] == "completion"]
        out["groups"][g] = {
            "seeds": seeds, "recovery_mean": round(float(np.nanmean(R)), 4),
            "recovery_ci95": [round(float(q), 4) for q in np.quantile(bm[:, i], [0.025, 0.975])],
            "recovery_by_block": [round(float(x), 3) for x in np.nanmean(R, 0)],
            "recovery_by_seed": [round(float(x), 3) for x in np.nanmean(R, 1)],
            "completion": f"{sum(r['success'] for r in comp)}/{len(comp)}",
            "nodes_travelled_completion_mean": round(float(np.mean([r["nodes_travelled"] for r in comp])), 1) if comp else None,
            "var_components": var_components(R, N) if R.shape[0] > 1 and R.shape[1] > 1 else None}
    out["pairs"] = {}
    for (i, g1), (j, g2) in itertools.combinations(enumerate(groups), 2):
        d = bm[:, j] - bm[:, i]
        out["pairs"][f"{g2} - {g1}"] = {"diff": round(float(np.nanmean(mats[g2][1]) - np.nanmean(mats[g1][1])), 4),
                                        "ci95": [round(float(q), 4) for q in np.quantile(d, [0.025, 0.975])]}
    out["mixed_model"] = mixed_model(acc, groups, blocks) if len(groups) > 1 else None
    out["background"] = {}
    for r in rows:
        out["background"].setdefault(block_key(r), r.get("bg_bottom_rgb"))

    if a.power:
        vc = out["groups"][a.power]["var_components"]
        point = {"sd_seed": vc["sd_seed"], "sd_block": vc["sd_block"], "sd_seed_x_block": vc["sd_seed_x_block"],
                 "sd_gxb": 0.0}
        Rb = Nb = None
        if a.vs:
            va = out["groups"][a.vs]["var_components"]
            _, Rb, Nb = mats[a.vs]
            point["sd_gxb"], dpb = sd_group_x_block(mats[a.power][1], Rb, vc["ms_e"], va["ms_e"])
            point["diff_by_block_power_minus_vs"] = [round(x, 3) for x in dpb]
        comps = conservative_components(mats[a.power][1], mats[a.power][2], Rb, Nb)
        comps.setdefault("sd_gxb", 0.0)
        res = {}
        chosen = None
        for k in K_CANDIDATES:
            res[k] = round(power(vc["mean"], comps, k, a.delta, rng=np.random.default_rng(k)), 3)
            if chosen is None and res[k] >= 0.8:
                chosen = k
        out["power"] = {"base_group": a.power, "vs": a.vs, "p0": round(vc["mean"], 4), "delta": a.delta,
                        "components_point": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in point.items()},
                        "components_used_q80": {k: round(v, 4) for k, v in comps.items()},
                        "power_by_k": res, "chosen_k": chosen,
                        "rule": "smallest k in {3,6,9,12} with power >= 0.8; none -> stop and re-plan (docs/run-log.md)"}

    path = ROOT / "results" / "blocks" / a.tag / "analysis.json"
    path.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("groups", "pairs")}, indent=1, default=str)[:4000])
    if "power" in out:
        print("power:", json.dumps(out["power"], default=str))
    print("wrote", path)


if __name__ == "__main__":
    main()
