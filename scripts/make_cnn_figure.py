"""Draws figures/cnn.png: one camera frame passing through PilotNet, with the real activations of one model.

Model: v02dart_s0. Frame: v02_recovery_s4/s05/00019.jpg (2.1 left of centre, not in this model's training data).
Each conv panel shows three of its channels (largest variance), stacked.
"""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data.preprocess import preprocess, CROP_TOP
from src.models.pilotnet import PilotNet

INK, INK2 = "#1f2329", "#5b616b"
FRAME = Path.home() / "portfolio-data/vision-driving/raw/v02_recovery_s4/s05/00019.jpg"
RUN = Path.home() / "portfolio-data/vision-driving/runs/v02dart_s0/best.pt"
EXPERT = -1.0

rgb = np.array(Image.open(FRAME).convert("RGB"))
x = torch.from_numpy(preprocess(rgb))[None]
m = PilotNet(); m.load_state_dict(torch.load(RUN, map_location="cpu")["model"]); m.eval()
acts, h = [], x.permute(0, 3, 1, 2).float() / 127.5 - 1.0
with torch.no_grad():
    for layer in m.features:
        h = layer(h)
        if isinstance(layer, torch.nn.ELU):
            acts.append(h[0].numpy())
    steer = float(m.head(h).item())

fig = plt.figure(figsize=(13, 2.5)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1625); ax.set_ylim(62, 322); ax.axis("off")
def img(a, x0, y0, w, h, **kw):
    ax.imshow(a, extent=(x0, x0 + w, y0, y0 + h), aspect="auto", interpolation="nearest", **kw)
    ax.add_patch(plt.Rectangle((x0, y0), w, h, fill=False, ec=INK2, lw=0.6))
def label(xc, t1, t2):
    ax.text(xc, 145, t1, ha="center", va="top", fontsize=11.5, color=INK, weight="bold")
    ax.text(xc, 122, t2, ha="center", va="top", fontsize=10, color=INK2, linespacing=1.35)
def arrow(x0, x1, y=250):
    ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.3))
def stack(a, x0, w, h, n=3, d=14):
    idx = np.argsort(a.reshape(a.shape[0], -1).var(1))[::-1][:n]
    for i, c in enumerate(reversed(idx)):
        k = n - 1 - i
        img(a[c], x0 + k * d, 250 - h / 2 + k * d - d, w, h, cmap="gray")

# 1 camera, top rows dimmed
cam = rgb.astype(float); cam[:CROP_TOP] *= 0.35
img(cam.astype(np.uint8), 20, 160, 200, 150); ax.plot([20, 220], [160 + 150 * (1 - CROP_TOP / 120)] * 2, color="#ffffff", lw=1.2, ls=(0, (4, 3))); label(120, "Camera", "160 × 120\ntop 40 rows cut")
arrow(228, 262)
# 2 model input
crop = np.array(Image.fromarray(rgb[CROP_TOP:]).resize((200, 66), Image.BILINEAR))
img(crop, 270, 216, 206, 68); label(373, "Model input", "66 × 200, YUV\n(shown in RGB)")
arrow(484, 518)
stack(acts[0], 526, 170, 54); label(625, "Conv 1", "24 maps\n31 × 98")
arrow(738, 772)
stack(acts[1], 780, 120, 36); label(855, "Conv 2", "36 maps\n14 × 47")
arrow(944, 978)
stack(acts[2], 986, 90, 22); label(1045, "Conv 3", "48 maps\n5 × 22")
arrow(1110, 1144)
f = acts[4][:, 0, :]  # 64 x 18
img(f, 1152, 186, 90, 128, cmap="gray"); label(1197, "Conv 4–5", "64 × 1 × 18\n= 1,152 numbers")
arrow(1250, 1284)
ax.text(1340, 250, "100\n↓\n50\n↓\n10\n↓\n1", ha="center", va="center", fontsize=11, color=INK, linespacing=1.15)
label(1340, "Dense", "4 fully connected\nlayers")
arrow(1396, 1430)
# steering gauge
gx0, gx1, gy = 1440, 1580, 250
ax.plot([gx0, gx1], [gy, gy], color="#d5d8dc", lw=8, solid_capstyle="butt")
mid = (gx0 + gx1) / 2; sx = lambda v: mid + v * (gx1 - gx0) / 2
ax.plot([mid, sx(steer)], [gy, gy], color="#f47230", lw=8, solid_capstyle="butt")
ax.plot([sx(EXPERT)] * 2, [gy - 12, gy + 12], color=INK, lw=2)
ax.text(gx0, gy + 22, "−1", ha="center", fontsize=9.5, color=INK2); ax.text(gx1, gy + 22, "+1", ha="center", fontsize=9.5, color=INK2)
ax.text(mid, gy + 40, f"{steer:+.2f}".replace("-", "−"), ha="center", fontsize=15, color=INK, weight="bold")
label(1510, "Steering", "bar = model\ntick = expert (−1.00)")
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/cnn.png", dpi=140, facecolor="white")
print("steer", steer)
