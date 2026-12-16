"""Render the v0.2 part-2 videos from scripts/record_p2_showcase.py clips (panels and map from render_showcase).

Each clip is one run on a fresh background; the caption quotes the evaluation rate of the same case so a single
run is not read as the result.

Usage: .venv/bin/python -m scripts.render_p2_showcase [--src v02_p2]
Writes <src>/video/*.mp4 (+ .gif and a still .png in results/figures/showcase_<src>/).
"""
from __future__ import annotations

import argparse
import json
import shutil

import numpy as np
from PIL import Image, ImageDraw

from scripts.render_showcase import (BG, DATA, F_B, F_L, F_S, F_T, FPS, INK, INK2, RED, ROOT, font, load, minimap,
                                     panel, write_video)

F_O = font(30, True)
AMBER = (183, 121, 31)   # muted ochre for disturbance banners
TITLE = {"normal": "+10k normal", "recovery": "+10k recovery starts", "dagger": "+10k DAgger",
         "dart": "+10k DART", "pd": "PD expert (sees true offset)"}


def overlay(im, clip, t, x0, y0, text_fn):
    """Banner across the camera while a disturbance is on (text_fn(clip, i) -> str or None)."""
    i = min(t, len(clip["frames"]) - 1)
    txt = text_fn(clip, i)
    if not txt:
        return
    d = ImageDraw.Draw(im)
    tw = d.textlength(txt, font=F_O)
    d.rectangle([x0 + 240 - tw / 2 - 12, y0 + 70, x0 + 240 + tw / 2 + 12, y0 + 112], fill=AMBER)
    d.text((x0 + 240 - tw / 2, y0 + 74), txt, font=F_O, fill=(255, 255, 255))


def cut(status, n):
    """Drop an event that happens after the video stops."""
    return status if "@" in status and int(status.split("@")[1]) < n else "none"


def video(src, name, clips, track, head, sub, vid, fig, cols, n_steps=None, text_fn=None, still_at=None):
    nodes = np.load(src / f"track_{track}.npz")["nodes"]
    if n_steps is not None:
        clips = [{**c, "frames": c["frames"][:n_steps], "trace": c["trace"][:n_steps], "pd": c["pd"][:n_steps],
                  "meta": {**c["meta"], "status": cut(c["meta"]["status"], n_steps)}} | ({"pulse_on": c["pulse_on"][:n_steps]} if "pulse_on" in c else {})
                 for c in clips]
    T = max(len(c["frames"]) for c in clips) + FPS * 2
    pw, ph = panel(clips[0], 0).size
    rows = 1 if len(clips) <= cols else -(-(len(clips) + 1) // cols)
    mw = pw if rows > 1 else 620
    W, H = pw * cols + (0 if rows > 1 else mw), 104 + ph * rows
    tmp = vid / f"_{name}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for t in range(T):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.text((20, 14), head, font=F_T, fill=INK)
        d.text((20, 64), sub, font=F_S, fill=INK2)
        for k, c in enumerate(clips):
            x, y = (k % cols) * pw, 104 + (k // cols) * ph
            g = c["meta"]["group"]
            im.paste(panel(c, t, title=" " if g == "pd" else TITLE[g]), (x, y))
            if g == "pd":                  # light header: dark title text
                d.text((x + 14, y + 10), TITLE[g], font=F_L, fill=BG)
            if text_fn:
                overlay(im, c, t, x, y + 52, text_fn)
        mp = minimap(clips, nodes, t, mw, ph if rows > 1 else ph, clips[0]["trace"][0, 3:5])
        k = len(clips)
        im.paste(mp, ((k % cols) * pw, 104 + (k // cols) * ph) if rows > 1 else (pw * cols, 104))
        im.save(tmp / f"{t:05d}.png")
        if t == (still_at if still_at is not None else T - 1):
            im.save(fig / f"{name}.png")
    write_video(tmp, vid / f"{name}.mp4", fig / f"{name}.gif", gif_w=900)
    shutil.rmtree(tmp)
    print(name, flush=True)


def load2(src, clip):
    c = load(src, clip)
    z = np.load(src / f"{clip}.npz", allow_pickle=False)
    if "pulse_on" in z.files:
        c["pulse_on"] = z["pulse_on"]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="v02_p2")
    a = ap.parse_args()
    src = DATA / "runs" / "showcase" / a.src
    vid, fig = src / "video", ROOT / "results" / "figures" / f"showcase_{a.src}"
    vid.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)

    g5 = ("normal", "recovery", "dagger", "dart", "pd")
    video(src, "p2_oor_compare", [load2(src, f"oor_n081_l+3.0_y+20_{g}") for g in g5], "train",
          "Outside the training range: 3 units right of centre, heading 20° further right",
          "Training starts went up to 2 units and 15°. One run each, new background. Evaluation rate for this start: "
          "normal 0/20, recovery 9/20, DAgger 17/20, DART 20/20, PD 4/4.", vid, fig, cols=3)

    def pulse_txt(c, i):
        on = c.get("pulse_on")
        return "PULSE: steering forced full lock" if on is not None and i < len(on) and on[i] else None

    video(src, "p2_pulse", [load2(src, f"pulse0.4_n081_{g}") for g in ("normal", "dart", "pd")], "train",
          "Disturbance while driving: steering forced to full lock for 0.4 s",
          "First pulse of the lap (the video stops before the second). Evaluation rate for getting back after this "
          "pulse: normal 1/20, DART 20/20, PD 4/4.", vid, fig, cols=3, n_steps=158, text_fn=pulse_txt, still_at=64)

    video(src, "p2_bias", [load2(src, f"bias0.35_n090_{g}") for g in ("normal", "dart", "pd")], "train",
          "Disturbance while driving: +0.35 added to every steering command for a whole lap",
          "The steering bar shows the command after the bias. Evaluation rate for finishing this lap: normal 0/20, "
          "DART 14/20, PD 4/4.", vid, fig, cols=3, text_fn=lambda c, i: "BIAS +0.35 ON")

    video(src, "p2_warren", [load2(src, f"lap_warren_n000_{g}") for g in ("normal", "dart", "pd")], "warren",
          "Unseen track (warren): a 108-node drive from the start line",
          "108 nodes = one training-track lap, about 36% of this track. Evaluation completion: normal 27/40, DART 0/40, "
          "PD 8/8.", vid, fig, cols=3)

    video(src, "p2_minimonaco", [load2(src, f"lap_minimonaco_n000_{g}") for g in ("normal", "dart", "pd")],
          "minimonaco", "Unseen track (minimonaco): a 108-node drive from the start line",
          "108 nodes = about 36% of this track. Evaluation completion: normal 9/40, DART 40/40, PD 8/8. Models settle "
          "~1.9 off the reference line, so recovery (within 0.5) rarely counts.", vid, fig, cols=3)


if __name__ == "__main__":
    main()
