"""v0.2 rules fixed before collection (docs/run-docs/run-log.md 2026-12-11 17:30 pre-registration, predictions.json).

  choose-k : from the second dev pilot (v0.2 models), pick (delta, k) for the final evaluation.
  judge    : apply the three-way rule to the final blocks.

Usage (from repo root):
  .venv/bin/python -m src.evaluation.v02_rules choose-k --tag pilot2_dev     -> results/blocks/pilot2_dev/choose_k.json
  .venv/bin/python -m src.evaluation.v02_rules judge --tag final            -> results/blocks/final/judgement.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.evaluation.analyze_blocks import boot_means, cells, conservative_components, load, matrix, power, var_components

ROOT = Path(__file__).resolve().parents[2]
RULES = json.loads((ROOT / "predictions.json").read_text())
N_SIM, N_BOOT_POWER = 1000, 2000   # alpha/2 = 0.0083 needs enough bootstrap draws in the tail (review 12-11 17:38)


def unit(r):
    """Blocking unit for v0.2 = block number. A resumed block (new launch, new background) is merged into its block
    rather than split into parts: split parts leave models with no episodes (NaN cells) and break the variance
    components (review 12-11 17:38). Merging keeps every model in every block; parts are listed in block.json."""
    return f"{r['block']:02d}"


def prepare(tag, groups):
    """Rows, cells and blocks; drops (and reports) any block where a compared group has an empty cell."""
    rows = load(tag)
    acc = cells(rows, key=unit)
    blocks = sorted({unit(r) for r in rows})
    bad = sorted({b for g in groups for s in acc[g] for b in blocks if acc[g][s].get(b, (0, 0))[1] == 0})
    if bad:
        print("dropping blocks with empty cells:", bad)
    return rows, acc, [b for b in blocks if b not in bad], bad


def pd_by_block(rows):
    pd = {}
    for r in rows:
        if r["group"] == "pd" and r["kind"] == "recovery" and r["status"] != "no_telemetry":
            k = pd.setdefault(unit(r), [0, 0])
            k[0] += int(r["success"])
            k[1] += 1
    return {b: round(k[0] / k[1], 3) for b, k in sorted(pd.items())}


def choose_k(tag):
    ctrl = RULES["control"]
    rows, acc, blocks, dropped = prepare(tag, [ctrl] + [p["condition"] for p in RULES["primary"]])
    pdb = pd_by_block(rows)
    if any(v < 1.0 for v in pdb.values()):   # pre-registered gate: PD must recover 100% in every pilot block
        print("PD gate failed:", pdb)
        raise SystemExit(4)
    _, Rc, Nc = matrix(acc, ctrl, blocks)
    vc = var_components(Rc, Nc)
    alpha = RULES["alpha_familywise"] / len(RULES["primary"])
    pairs = {}
    for p in RULES["primary"]:
        _, Rg, Ng = matrix(acc, p["condition"], blocks)
        pairs[p["condition"]] = conservative_components(Rc, Nc, Rg, Ng)
    table, chosen = {}, None
    for delta in RULES["k_rule"]["deltas"]:
        table[delta] = {}
        for k in RULES["k_rule"]["k_candidates"]:
            pw = {g: round(float(power(vc["mean"], c, k, delta, n_sim=N_SIM, n_boot=N_BOOT_POWER, alpha=alpha, rng=np.random.default_rng(k))), 3)
                  for g, c in pairs.items()}
            table[delta][k] = pw
            if chosen is None and min(pw.values()) >= RULES["k_rule"]["power"]:
                chosen = {"delta": delta, "k": k}
        if chosen:
            break
    out = {"tag": tag, "blocks": blocks, "dropped_blocks": dropped, "pd_by_block": pdb, "control": ctrl, "p0": round(vc["mean"], 4), "alpha_per_comparison": alpha,
           "components_q80": {g: {k: round(v, 4) for k, v in c.items()} for g, c in pairs.items()},
           "power": {str(d): {str(k): v for k, v in t.items()} for d, t in table.items()}, "chosen": chosen,
           "rule": RULES["k_rule"]["text"]}
    (ROOT / "results" / "blocks" / tag / "choose_k.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return chosen


def judge(tag, delta, n_boot=20000):
    ctrl = RULES["control"]
    alpha = RULES["alpha_familywise"] / len(RULES["primary"])
    groups = [ctrl] + [p["condition"] for p in RULES["primary"]]
    rows, acc, blocks, dropped = prepare(tag, groups)
    mats = {g: matrix(acc, g, blocks)[1] for g in groups}
    bm = boot_means([mats[g] for g in groups], np.random.default_rng(2026), n_boot)
    # PD below 100% in a final block is reported, not used to stop: the gate was pre-registered for the pilot only
    out = {"tag": tag, "blocks": blocks, "dropped_blocks": dropped, "pd_by_block": pd_by_block(rows), "delta": delta, "alpha_per_comparison": alpha, "verdicts": {}}
    for i, p in enumerate(RULES["primary"], start=1):
        g = p["condition"]
        d = bm[:, i] - bm[:, 0]
        lo, hi = (float(q) for q in np.quantile(d, [alpha / 2, 1 - alpha / 2]))
        mean = float(np.nanmean(mats[g]) - np.nanmean(mats[ctrl]))
        if mean >= delta and lo > 0:
            v = "맞음"
        elif hi < 0 or (lo > -delta and hi < delta):
            v = "틀림"
        else:
            v = "판정 없음"
        out["verdicts"][p["id"]] = {"condition": g, "vs": ctrl, "diff": round(mean, 4),
                                    "ci": [round(lo, 4), round(hi, 4)], "verdict": v}
    (ROOT / "results" / "blocks" / tag / "judgement.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["choose-k", "judge"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--delta", type=float, help="judge: delta chosen by choose-k")
    a = ap.parse_args()
    if a.cmd == "choose-k":
        c = choose_k(a.tag)
        if c is None:
            raise SystemExit(3)   # queue stops; re-plan with the user (exit 4 = PD gate failed, queue also stops)
    else:
        judge(a.tag, a.delta)


if __name__ == "__main__":
    main()
