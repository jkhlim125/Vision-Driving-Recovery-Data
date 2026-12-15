"""Exploratory: steering error against the expert on off-centre frames, by distance from the centre line.

Frames: every frame of the recovery-start data of seed 4 (v02_recovery_s4), recorded with the fixed client and labelled
with the clean PD steering. No model below was trained on it, except v02recovery_s4, which is left out.
Error = |model steering - PD steering| (PD label is clipped to [-1, 1] like the training labels). Not pre-registered.

Usage (repo root): .venv/bin/python -m scripts.offcentre_error   -> results/saliency/offcentre_error.json
"""
import csv, json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from src.data.preprocess import preprocess
from src.models.pilotnet import PilotNet

RAW = Path.home() / "portfolio-data/vision-driving/raw/v02_recovery_s4"
RUNS = Path.home() / "portfolio-data/vision-driving/runs"
BINS = [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

xs, ys, ctes = [], [], []
for s in sorted(p for p in RAW.iterdir() if p.is_dir()):
    for r in csv.DictReader(open(s / "labels.csv")):
        xs.append(preprocess(np.array(Image.open(s / r["image"]).convert("RGB"))))
        ys.append(float(r["steer"])); ctes.append(abs(float(r["cte"])))
x = torch.from_numpy(np.stack(xs)); y = np.array(ys); c = np.array(ctes)
out = {"n_frames": int(len(y)), "bins": BINS, "n_per_bin": [int(((c >= a) & (c < b)).sum()) for a, b in zip(BINS, BINS[1:])], "models": {}}
for cond in ["normal", "recovery", "dagger", "dart"]:
    for sd in range(5):
        run = f"v02{cond}_s{sd}"
        if run == "v02recovery_s4":
            continue
        m = PilotNet(); m.load_state_dict(torch.load(RUNS / run / "best.pt", map_location="cpu")["model"]); m.eval()
        with torch.no_grad():
            pred = torch.cat([m(x[i:i + 512]) for i in range(0, len(x), 512)]).numpy()
        e = np.abs(pred - y)
        out["models"][run] = [round(float(e[(c >= a) & (c < b)].mean()), 4) for a, b in zip(BINS, BINS[1:])]
        print(run, out["models"][run], flush=True)
Path("results/saliency").mkdir(parents=True, exist_ok=True)
json.dump(out, open("results/saliency/offcentre_error.json", "w"), indent=1)
print(out["n_frames"], out["n_per_bin"])
