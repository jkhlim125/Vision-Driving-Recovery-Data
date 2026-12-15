"""Exploratory: where each model's CNN responds, by VisualBackProp (Bojarski et al. 2017, arXiv:1611.05418).

Per conv layer: mean over channels of the post-ELU maps with negatives set to 0, scaled to [0, 1]. From the deepest layer, upsample (bilinear here,
the paper uses a fixed deconvolution) to the previous layer's size and multiply point-wise; repeat to input size.
Not part of any pre-registered prediction.

Frames: centre driving from the base set's test sessions (seen by no model in training), and off-centre frames
from the recovery-start data of seed 4, which none of the seed-0 models compared here was trained on.

Usage (repo root): .venv/bin/python -m scripts.saliency_vbp
Writes results/saliency/frames.json and figures/v02_saliency.png
"""
import csv, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from src.data.preprocess import preprocess, CROP_TOP
from src.models.pilotnet import PilotNet

RAW = Path.home() / "portfolio-data/vision-driving/raw"
RUNS = Path.home() / "portfolio-data/vision-driving/runs"
MODELS = [("normal", "v02normal_s0"), ("recovery", "v02recovery_s0"), ("dagger", "v02dagger_s0"), ("dart", "v02dart_s0")]


def rows(d):
    with open(d / "labels.csv") as f:
        return list(csv.DictReader(f))


def pick():
    """Centre frame from base test session s18; two off-centre frames (|CTE| about 2, car still at rest) from recovery s4."""
    out = []
    d = RAW / "v01mb_normal/s18"; r = rows(d)
    i = min(range(200, len(r)), key=lambda k: abs(float(r[k]["cte"])))
    out.append(("centre", d / r[i]["image"], r[i]))
    for want in (2.0, -2.0):
        best = None
        for s in sorted((RAW / "v02_recovery_s4").iterdir()):
            if not s.is_dir():
                continue
            for x in rows(s):
                if x["placement"] == "1" and abs(float(x["cte"]) - want) < 0.15 and abs(float(x["yaw_err"])) > 8:
                    best = (s / x["image"], x); break
            if best: break
        out.append((f"off {want:+.0f}", *best))
    return out


def vbp(model, x):
    maps, h = [], x.permute(0, 3, 1, 2).float() / 127.5 - 1.0
    for layer in model.features:
        h = layer(h)
        if isinstance(layer, torch.nn.ELU):
            m = h.clamp(min=0).mean(1, keepdim=True)
            maps.append((m - m.min()) / (m.max() - m.min() + 1e-8))
    v = maps[-1]
    for m in reversed(maps[:-1]):
        v = F.interpolate(v, size=m.shape[-2:], mode="bilinear", align_corners=False) * m
    v = F.interpolate(v, size=(66, 200), mode="bilinear", align_corners=False)[0, 0]
    v = v - v.min()
    return (v / (v.max() + 1e-8)).numpy(), float(model.head(h).item())


def main():
    frames = pick()
    models = {}
    for k, run in MODELS:
        m = PilotNet(); m.load_state_dict(torch.load(RUNS / run / "best.pt", map_location="cpu")["model"]); m.eval()
        models[k] = m
    res = []
    with torch.no_grad():
        for name, path, lab in frames:
            rgb = np.array(Image.open(path).convert("RGB"))
            x = torch.from_numpy(preprocess(rgb))[None]
            row = {"frame": name, "image": str(path.relative_to(RAW)), "cte": float(lab["cte"]), "yaw_err": float(lab["yaw_err"]),
                   "expert_steer": float(lab["steer"]), "models": {}}
            for k, m in models.items():
                sal, steer = vbp(m, x)
                row["models"][k] = {"steer": round(steer, 3)}
                row.setdefault("_sal", {})[k] = sal
            row["_rgb"] = rgb
            res.append(row)
    return res


if __name__ == "__main__":
    Path("results/saliency").mkdir(parents=True, exist_ok=True)
    res = main()
    json.dump([{k: v for k, v in r.items() if not k.startswith("_")} for r in res], open("results/saliency/frames.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    names = {"normal": "+10k normal", "recovery": "+10k recovery starts", "dagger": "+10k DAgger", "dart": "+10k DART"}
    fig, ax = plt.subplots(len(res), 5, figsize=(15, 1.85 * len(res)))
    for i, r in enumerate(res):
        crop = np.array(Image.fromarray(r["_rgb"][CROP_TOP:]).resize((200, 66), Image.BILINEAR))
        ax[i, 0].imshow(crop); ax[i, 0].set_title(f"CTE {r['cte']:+.2f}: expert steers {r['expert_steer']:+.2f}", fontsize=12.5, color="#1f2329")
        for j, k in enumerate(names):
            ax[i, j + 1].imshow(crop); ax[i, j + 1].imshow(r["_sal"][k], cmap="magma", alpha=0.6)
            ax[i, j + 1].set_title(f"{names[k]}: {r['models'][k]['steer']:+.2f}", fontsize=12.5, color="#1f2329")
    for a in ax.flat: a.axis("off")
    plt.tight_layout(pad=0.4, h_pad=0.8); Path("figures").mkdir(exist_ok=True); plt.savefig("figures/v02_saliency.png", dpi=110)
    print(json.dumps([{k: v for k, v in r.items() if not k.startswith("_")} for r in res], indent=1))
