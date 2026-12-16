"""Render showcase videos and stills from record_showcase.py output (no simulator needed).

Usage: .venv/bin/python -m scripts.render_showcase [--src v02]
Reads  ~/portfolio-data/vision-driving/runs/showcase/<src>/*.npz
Writes ~/portfolio-data/vision-driving/runs/showcase/<src>/video/*.mp4 (full quality)
       results/figures/showcase_v02/*.png + small *.gif (committed)

Overlay per panel: method label, camera image (what the CNN sees, network input region boxed),
steering bar (model command vs privileged PD expert at the same state), lateral offset bar with the
off-track limit, outcome caption. The top-down inset draws every panel's path from the same start.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.data.preprocess import CROP_TOP
from src.evaluation import protocol as P

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("~/portfolio-data/vision-driving").expanduser()
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"
FPS = 20
SC = 3                                   # camera 160x120 -> 480x360
BG, INK, INK2, GRID = (18, 20, 24), (235, 237, 240), (150, 156, 166), (60, 64, 72)
RED, GREEN, EXPERT = (168, 56, 37), (0, 116, 57), (255, 255, 255)   # site brick and green
# method colours: the site palette (grey baseline, navy, brick, green), same as the skill map and figures
# (CVD dE >= 11, normal-vision dE >= 16.6 incl. the grey baseline); grey = the baseline condition
COL = {"normal": (140, 140, 140), "recovery": (43, 81, 156), "dart": (168, 56, 37), "dagger": (0, 116, 57),
       "pd": (235, 237, 240)}
SHORT = {"normal": "normal", "recovery": "recovery starts", "dart": "DART", "dagger": "DAgger", "pd": "PD expert"}
NAME = {"normal": "+10k normal driving", "recovery": "+10k recovery starts", "dart": "+10k DART (noisy expert)",
        "dagger": "+10k DAgger", "pd": "PD expert (sees true offset)"}


def font(sz, bold=False):
    return ImageFont.truetype(FONT, sz, index=1 if bold else 0)


F_T, F_L, F_S, F_B, F_M = font(36, True), font(27, True), font(20), font(44, True), font(22, True)


def load(src, clip):
    z = np.load(src / f"{clip}.npz", allow_pickle=False)
    return {"frames": z["frames"], "trace": z["trace"], "pd": z["pd_steer"], "meta": json.loads(str(z["meta"]))}


def event(meta):
    s = meta["status"]
    if "@" not in s:
        return s, None
    k, n = s.split("@")
    return k, int(n)


def bar(d, x, y, w, label, vals, lim, marks=()):
    """Horizontal bar centred at 0 spanning [-lim, lim]; vals = [(value, colour, height)]."""
    d.text((x, y - 2), label, font=F_S, fill=INK)
    y0 = y + 26
    d.rectangle([x, y0, x + w, y0 + 14], fill=(40, 43, 50))
    cx = x + w / 2
    d.line([cx, y0 - 3, cx, y0 + 17], fill=GRID, width=2)
    for m, c in marks:
        px = cx + m / lim * w / 2
        d.line([px, y0 - 3, px, y0 + 17], fill=c, width=2)
    for v, c, h in vals:
        if v is None or not np.isfinite(v):
            continue
        px = cx + np.clip(v / lim, -1, 1) * w / 2
        d.rectangle([min(cx, px), y0 + (14 - h) / 2, max(cx, px), y0 + (14 + h) / 2], fill=c)
        d.rectangle([px - 3, y0 - 4, px + 3, y0 + 18], fill=c)


def panel(clip, t, show_expert=True, title=None, steer_label=None):
    """One method panel at step t (clamped to the clip end, so finished clips freeze)."""
    W, H = 160 * SC, 120 * SC
    head, foot = 52, 132
    im = Image.new("RGB", (W, head + H + foot), BG)
    d = ImageDraw.Draw(im)
    g = clip["meta"]["group"]
    n = len(clip["frames"])
    i = min(t, n - 1)
    d.rectangle([0, 0, W - 1, head - 1], fill=COL[g])
    d.text((14, 10), title or NAME[g], font=F_L, fill=(255, 255, 255))
    cam = np.asarray(Image.fromarray(clip["frames"][i]).resize((W, H), Image.BILINEAR)).astype(np.float32)
    cam[: CROP_TOP * SC] *= 0.35          # top rows are cropped before the CNN: dim what the model never sees
    im.paste(Image.fromarray(cam.astype(np.uint8)), (0, head))
    d.rectangle([0, head, W - 1, head + H + foot - 1], outline=COL[g], width=5)
    kind, at = event(clip["meta"])
    cte, steer = clip["trace"][i, 0], clip["trace"][i, 2]
    if at is not None and i >= at:
        if kind == "offtrack":
            txt, c = "OFF TRACK", RED
        elif kind == "recovered":
            txt, c = f"RECOVERED  {at / FPS:.1f} s", GREEN
        else:
            txt, c = "LAP DONE", GREEN
        tw = d.textlength(txt, font=F_B)
        box = [W / 2 - tw / 2 - 16, head + H / 2 - 34, W / 2 + tw / 2 + 16, head + H / 2 + 32]
        # outcome banners are neutral so they never repeat a method colour: solid light = recovered, outline = off track
        if c is RED:
            d.rectangle(box, fill=BG, outline=(255, 255, 255), width=4)
            d.text((W / 2 - tw / 2, head + H / 2 - 27), txt, font=F_B, fill=(255, 255, 255))
        else:
            d.rectangle(box, fill=INK)
            d.text((W / 2 - tw / 2, head + H / 2 - 27), txt, font=F_B, fill=BG)
    d.text((W - 80, head + 8), f"{i / FPS:4.1f} s", font=F_M, fill=(255, 255, 255), stroke_width=2,
           stroke_fill=(0, 0, 0))
    y = head + H + 10
    vals = [(steer, COL[g], 12)]
    if show_expert and g != "pd":
        vals.append((clip["pd"][i], EXPERT, 3))
    bar(d, 16, y, W - 32, steer_label or ("steering  (white tick = expert)" if show_expert and g != "pd"
        else "steering"), vals, 1.0)
    bar(d, 16, y + 62, W - 32, f"offset from centre  {cte:+.1f}",
        [(cte, COL[g], 14)], 5.0, marks=[(-P.OFFTRACK_CTE, RED), (P.OFFTRACK_CTE, RED)])
    return im


def edges(nodes, off):
    a = np.asarray(nodes, float)
    t = np.roll(a, -1, 0) - np.roll(a, 1, 0)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1) / np.linalg.norm(t, axis=1, keepdims=True)
    return a + nrm * off, a - nrm * off


def minimap(clips, nodes, t, W, H, start_xy, title="Top-down paths"):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    pts = np.concatenate([c["trace"][:, 3:5] for c in clips])
    lo, hi = pts.min(0) - 6, pts.max(0) + 6
    top = 60 + 40 * len(clips) + 20
    s = min((W - 40) / (hi - lo)[0], (H - top - 20) / (hi - lo)[1])
    mid = (lo + hi) / 2

    def tf(p):
        p = np.atleast_2d(p)
        return [(W / 2 + (q[0] - mid[0]) * s, (top + H) / 2 - (q[1] - mid[1]) * s) for q in p]

    e1, e2 = edges(nodes, P.OFFTRACK_CTE)
    for e in (e1, e2):
        d.line(tf(np.vstack([e, e[:1]])), fill=(150, 70, 70), width=3)
    c = np.vstack([nodes, nodes[:1]])
    for k in range(0, len(c) - 1, 2):
        d.line(tf(c[k:k + 2]), fill=(95, 100, 110), width=2)
    for cl in clips:
        g = cl["meta"]["group"]
        tr = cl["trace"][: min(t, len(cl["trace"]) - 1) + 1, 3:5]
        if len(tr) > 1:
            d.line(tf(tr), fill=BG, width=11)
            d.line(tf(tr), fill=COL[g], width=7)
        x, y = tf(tr[-1])[0]
        d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=COL[g], outline=BG, width=2)
    sx, sy = tf(start_xy)[0]
    d.ellipse([sx - 11, sy - 11, sx + 11, sy + 11], outline=(255, 255, 255), width=3)
    d.rectangle([0, 0, W, 56 + 40 * len(clips)], fill=BG)
    d.rectangle([0, H - 44, W, H], fill=BG)
    d.text((16, 10), title, font=F_L, fill=INK)
    for k, cl in enumerate(clips):
        g = cl["meta"]["group"]
        kind, at = event(cl["meta"])
        out = ""
        if at is not None and t >= at:
            out = {"offtrack": "  off track", "recovered": f"  recovered {at / FPS:.1f} s", "completed": "  lap done"}[kind]
        yy = 56 + 40 * k
        d.rectangle([16, yy + 8, 52, yy + 20], fill=COL[g])
        d.text((64, yy), SHORT[g] + out, font=F_M, fill=INK)
    d.text((16, H - 34), "ring = start   red = off-track limit   dashed = centre", font=F_S, fill=INK2)
    return im


def write_video(frames_dir, mp4, gif=None, gif_w=720):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(frames_dir / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(mp4)], check=True)
    if gif:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                        f"fps=8,scale={gif_w}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse",
                        str(gif)], check=True)


def compare(src, start, vid, fig, groups=("normal", "recovery", "dart", "dagger")):
    clips = [load(src, f"cmp_{start}_{g}") for g in groups]
    nodes = np.load(src / "track.npz")["nodes"]
    m = clips[0]["meta"]
    lat, dy = m["lat"], m["dyaw"]
    T = max(len(c["frames"]) for c in clips) + FPS * 2
    pw, ph = panel(clips[0], 0).size
    W, H = pw * 2 + 700, ph * 2 + 120
    tmp = vid / f"_{start}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    side = "right" if lat > 0 else ("left" if lat < 0 else "centre")
    head = "Same start for all four models" + (f": {abs(lat):.0f} units {side} of centre" if lat else ": on centre") + \
        (f", heading {abs(dy):.0f}° {'right' if dy > 0 else 'left'}"
         + (" (toward centre)" if lat * dy < 0 else " (away from centre)" if lat * dy > 0 else "") if dy else "")
    for t in range(T):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.text((20, 16), head, font=F_T, fill=INK)
        d.text((20, 66), "Same 14k base frames + 10k extra frames per model; only how the extra frames were "
               "collected differs. Models see only the 160x120 camera; the dimmed top is cropped out.", font=F_S, fill=INK2)
        for k, c in enumerate(clips):
            im.paste(panel(c, t), ((k % 2) * pw, 100 + (k // 2) * ph))
        im.paste(minimap(clips, nodes, t, 700, ph * 2, clips[0]["trace"][0, 3:5]), (pw * 2, 100))
        im.save(tmp / f"{t:05d}.png")
        if t == T - 1:
            im.save(fig / f"compare_{start}.png")
    write_video(tmp, vid / f"compare_{start}.mp4", fig / f"compare_{start}.gif", gif_w=800)
    shutil.rmtree(tmp)


def single(src, clip_name, title, sub, vid, fig, max_steps=None):
    c = load(src, clip_name)
    nodes = np.load(src / "track.npz")["nodes"]
    n = len(c["frames"]) if max_steps is None else min(max_steps, len(c["frames"]))
    pw, ph = panel(c, 0).size
    W, H = pw + 560, ph + 100
    tmp = vid / f"_{clip_name}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for t in range(n + FPS):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.text((20, 16), title, font=F_T, fill=INK)
        d.text((20, 66), sub, font=F_S, fill=INK2)
        im.paste(panel(c, min(t, n - 1)), (0, 100))
        im.paste(minimap([{**c, "trace": c["trace"][:n]}], nodes, t, 560, ph, c["trace"][0, 3:5]), (pw, 100))
        im.save(tmp / f"{t:05d}.png")
    im.save(fig / f"{clip_name}.png")
    write_video(tmp, vid / f"{clip_name}.mp4", fig / f"{clip_name}.gif", gif_w=520)
    shutil.rmtree(tmp)


def collection(vid, fig, base=DATA / "raw"):
    """How each method collects its extra frames: what the car executed vs the label saved for training."""
    import csv
    spec = [("recovery", "v02_recovery_s0/s00", 0, "Recovery start: expert returns",
             "steering executed = label (expert)"),
            ("dart", "v02_dart_s0/s00", 200, "DART: noisy expert drives",
             "steering executed (noisy)  white = label"),
            ("dagger", "v02_dagger_r2_s0/s00", 200, "DAgger: the model drives",
             "steering executed (model)  white = label")]
    clips = []
    for g, d, a, title, lab in spec:
        rows = list(csv.DictReader(open(base / d / "labels.csv")))[a:a + 200]
        fr = np.stack([np.asarray(Image.open(base / d / r["image"]).convert("RGB")) for r in rows])
        tr = np.zeros((len(rows), 6), np.float32)
        tr[:, 0] = [float(r["cte"]) for r in rows]
        tr[:, 2] = [float(r["executed"]) for r in rows]
        lab_s = np.array([float(r["steer"]) for r in rows], np.float32)
        clips.append(({"frames": fr, "trace": tr, "pd": lab_s, "meta": {"group": g, "status": "none"}}, title, lab))
    pw, ph = panel(clips[0][0], 0).size
    W, H = pw * 3, ph + 100
    tmp = vid / "_collection"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for t in range(200):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.text((20, 16), "How the extra 10k frames were collected (training data)", font=F_T, fill=INK)
        d.text((20, 66), "Label = clean expert steering for the pictured state. Dimmed top = not used by the model. "
               "Normal driving = expert alone on the centre line (not shown).", font=F_S, fill=INK2)
        for k, (c, title, lab) in enumerate(clips):
            im.paste(panel(c, t, show_expert=c["meta"]["group"] != "recovery", title=title, steer_label=lab),
                     (k * pw, 100))
        im.save(tmp / f"{t:05d}.png")
        if t == 60:
            im.save(fig / "collection.png")
    write_video(tmp, vid / "collection.mp4", fig / "collection.gif", gif_w=720)
    shutil.rmtree(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="v02")
    args = ap.parse_args()
    src = DATA / "runs" / "showcase" / args.src
    vid = src / "video"
    fig = ROOT / "results" / "figures" / f"showcase_{args.src}"
    vid.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    clips = json.loads((src / "clips.json").read_text())
    # n048_l+0_y+15 is recorded but not rendered: at offset 0 the protocol counts "recovered" at step 0,
    # so it does not show a recovery.
    for st in ["n024_l+2_y-15"]:
        compare(src, st, vid, fig)
        print("compare", st, flush=True)
    single(src, "lap_dart_n024", "Normal driving: DART-data model, one lap from the centre",
           "Camera-only CNN (dimmed top is cropped out); the white tick shows what the expert would steer at the same moment.",
           vid, fig, max_steps=300)
    fails = [c for c in clips if c["clip"].startswith("lap_normal") and c["status"].startswith("offtrack")]
    if fails:
        c = fails[0]
        single(src, c["clip"], "Failure: normal-data model drifts off during a lap",
               "Same model family that fails the off-centre starts; in the final evaluation it left the track in "
               "20 of 120 laps.", vid, fig)
    collection(vid, fig)
    print("done", flush=True)


if __name__ == "__main__":
    main()
