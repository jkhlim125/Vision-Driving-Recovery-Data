"""Judge v0.2 part 2 with the part-1 rule (predictions_p2.json, docs/run-log.md 2026-12-13 pre-registration).

One family per call: the listed metrics (episode kinds) x the three methods vs v02normal, Bonferroni over the family.
Cell = (group, seed, block); blocks of several tags (part C tracks) are pooled, a block = tag + block number.

  .venv/bin/python -m src.evaluation.p2_rules --family A --tags p2a_oor
  .venv/bin/python -m src.evaluation.p2_rules --family B --tags p2b_dist
  .venv/bin/python -m src.evaluation.p2_rules --family C --tags p2c_<env>,p2c_<env2>
Writes results/blocks/p2_judgement_<family>.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.evaluation.analyze_blocks import boot_means, cells, load, matrix

ROOT = Path(__file__).resolve().parents[2]
RULES = json.loads((ROOT / "predictions_p2.json").read_text())


def judge(family, tags, n_boot=20000):
    fam = RULES["families"][family]
    ctrl, conds, delta = RULES["control"], RULES["conditions"], RULES["delta"]
    alpha = RULES["alpha_familywise"] / (len(fam["metrics"]) * len(conds))
    rows = []
    for t in tags:
        rows += [{**r, "_u": f"{t}:{r['block']:02d}"} for r in load(t)]
    key = lambda r: r["_u"]  # noqa: E731  resumed parts merge into their block (as in part 1)
    out = {"family": family, "tags": tags, "delta": delta, "alpha_per_comparison": alpha, "verdicts": {}, "rates": {}, "pd": {}}
    for metric in fam["metrics"]:
        rs = rows
        if metric == "oor_pd_ok":   # oor starts that PD recovered from in the same block (same node, same cell)
            ok = {(key(r), r["start_id"]) for r in rows if r["group"] == "pd" and r["kind"] == "oor" and r["success"]}
            rs = [{**r, "kind": "oor_pd_ok"} for r in rows if r["kind"] == "oor" and (key(r), r["start_id"]) in ok]
            out["pd_ok_starts"] = len(ok)
        elif metric == "pulse_pd_ok":   # pulses (block, level, pulse index) that PD got back from in the same block
            ok = {(key(r), r["level"], r["pulse_index"]) for r in rows if r["group"] == "pd" and r["kind"] == "pulse" and r["success"]}
            rs = [{**r, "kind": metric} for r in rows if r["kind"] == "pulse" and (key(r), r["level"], r["pulse_index"]) in ok]
            out["pd_ok_pulses"] = len(ok)
        elif metric == "bias_pd_ok":    # bias laps (block, level) that PD completed in the same block
            ok = {(key(r), r["level"]) for r in rows if r["group"] == "pd" and r["kind"] == "bias" and r["success"]}
            rs = [{**r, "kind": metric} for r in rows if r["kind"] == "bias" and (key(r), r["level"]) in ok]
            out["pd_ok_bias"] = len(ok)
        acc = cells(rs, kind=metric, key=key)
        blocks = sorted({key(r) for r in rs if r["kind"] == metric})
        groups = [ctrl] + conds
        bad = sorted({b for g in groups for s in acc[g] for b in blocks if acc[g][s].get(b, (0, 0))[1] == 0})
        blocks = [b for b in blocks if b not in bad]
        mats = {g: matrix(acc, g, blocks)[1] for g in groups}
        bm = boot_means([mats[g] for g in groups], np.random.default_rng(2026), n_boot)
        out["rates"][metric] = {g: round(float(np.nanmean(mats[g])), 4) for g in groups}
        pdm = matrix(acc, "pd", blocks)[1] if "pd" in acc else None
        out["pd"][metric] = None if pdm is None else {b: round(float(v), 3) for b, v in zip(blocks, pdm[0])}
        out.setdefault("dropped_blocks", {})[metric] = bad
        for i, g in enumerate(conds, start=1):
            d = bm[:, i] - bm[:, 0]
            lo, hi = (float(q) for q in np.quantile(d, [alpha / 2, 1 - alpha / 2]))
            mean = float(np.nanmean(mats[g]) - np.nanmean(mats[ctrl]))
            if mean >= delta and lo > 0:
                v = "맞음"
            elif hi < 0 or (lo > -delta and hi < delta):
                v = "틀림"
            else:
                v = "판정 없음"
            out["verdicts"][f"{family}-{metric}-{g}"] = {"metric": metric, "condition": g, "vs": ctrl, "diff": round(mean, 4),
                                                      "ci": [round(lo, 4), round(hi, 4)], "verdict": v, "blocks": len(blocks)}
    for metric in fam.get("report_only", []):   # reported, outside the Bonferroni family
        acc = cells(rows, kind=metric, key=key)
        blocks = sorted({key(r) for r in rows if r["kind"] == metric})
        out.setdefault("report_only", {})[metric] = {g: round(float(np.nanmean(matrix(acc, g, blocks)[1])), 4) for g in [ctrl] + conds + ["pd"] if g in acc}
    p = ROOT / "results" / "blocks" / f"p2_judgement_{family}.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["A", "B", "C"])
    ap.add_argument("--tags", required=True)
    a = ap.parse_args()
    judge(a.family, [t for t in a.tags.split(",") if t])


if __name__ == "__main__":
    main()
