"""Stage-1 check for the evaluation overhaul (2026-12-11): does the generated_track background change per
sim launch, per reset, and can `set_random_seed` pin it?  One sim launch per invocation.

  python scripts/probe_background.py --tag launch1            # sim default
  python scripts/probe_background.py --tag seed42a --seed 42  # seed hook

Saves node-62 / node-14 standstill frames and stats to ~/portfolio-data/vision-driving/smoke/background/<tag>/.
"""
import argparse, hashlib, json, os, sys, threading, time
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.envs.donkey import DonkeyClient

OUT = os.path.expanduser("~/portfolio-data/vision-driving/smoke/background")


def watchdog(sec):
    def kill():
        time.sleep(sec); os.system("pkill -f 'donkey_sim.app/Contents/MacOS/donkey_sim'"); os._exit(3)
    threading.Thread(target=kill, daemon=True).start()


def stats(img):
    return {"bottom_rgb": [round(float(v), 1) for v in img[-60:].reshape(-1, 3).mean(0)],
            "top_rgb": [round(float(v), 1) for v in img[:40].reshape(-1, 3).mean(0)],
            "md5": hashlib.md5(img.tobytes()).hexdigest()[:10]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=None); a = ap.parse_args()
    watchdog(120)
    d = os.path.join(OUT, a.tag); os.makedirs(d, exist_ok=True)
    c = DonkeyClient(bg_seed=a.seed)
    rec = {"tag": a.tag, "seed": a.seed, "other_msgs": [], "shots": []}
    try:
        for k, node in enumerate([62, 14, 62, 62]):          # 62 thrice (reset effect), 14 once
            o = c.place(node)
            time.sleep(0.3); o = c.obs()
            Image.fromarray(o.image).save(os.path.join(d, f"{k}_n{node:03d}.png"))
            rec["shots"].append({"k": k, "node": node, "cte": round(o.cte, 3), **stats(o.image)})
        rec["other_msgs"] = sorted({m.get("msg_type", "?") for m in c._other})
    finally:
        c.close()
    imgs = [np.asarray(Image.open(os.path.join(d, f"{s['k']}_n{s['node']:03d}.png")), dtype=np.int16)
            for s in rec["shots"]]
    rec["within_run_n62_mad"] = [round(float(np.abs(imgs[0] - imgs[i]).mean()), 2) for i in (2, 3)]
    json.dump(rec, open(os.path.join(d, "stats.json"), "w"), indent=1)
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
