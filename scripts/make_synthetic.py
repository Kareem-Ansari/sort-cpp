"""Make small synthetic sequences in MOTChallenge layout, for tests and CI.

Boxes move in straight lines with a little jitter. Detections are the true
boxes with noise, some of them dropped, plus a few false ones. Fixed seed, so
the output is the same every time.

    python scripts/make_synthetic.py            # writes data/SYN/train/SYN-01 and SYN-02
"""
import argparse
import random
from pathlib import Path

W, H = 1920, 1080


def make_sequence(out, name, frames, objects, miss, false_per_frame, seed):
    rng = random.Random(seed)
    tracks = []
    for i in range(objects):
        h = rng.uniform(120, 260)
        tracks.append({
            "id": i + 1, "w": h * 0.4, "h": h,
            "x": rng.uniform(100, W - 200), "y": rng.uniform(100, H - 350),
            "vx": rng.uniform(-6, 6), "vy": rng.uniform(-2, 2),
            "start": rng.randint(1, frames // 3), "end": rng.randint(2 * frames // 3, frames),
        })
    gt, det = [], []
    for f in range(1, frames + 1):
        for t in tracks:
            if not t["start"] <= f <= t["end"]:
                continue
            t["x"] += t["vx"] + rng.gauss(0, 0.3)
            t["y"] += t["vy"] + rng.gauss(0, 0.3)
            if not (0 <= t["x"] <= W - t["w"] and 0 <= t["y"] <= H - t["h"]):
                continue  # walked out of the picture
            gt.append(f"{f},{t['id']},{t['x']:.2f},{t['y']:.2f},{t['w']:.2f},{t['h']:.2f},1,1,1.0")
            if rng.random() >= miss:
                n = lambda s: rng.gauss(0, s)  # noqa: E731
                det.append(f"{f},-1,{t['x'] + n(2):.2f},{t['y'] + n(2):.2f},"
                           f"{t['w'] + n(2):.2f},{t['h'] + n(4):.2f},{rng.uniform(0.6, 1.0):.2f},-1,-1,-1")
        for _ in range(false_per_frame):
            if rng.random() < 0.5:
                det.append(f"{f},-1,{rng.uniform(0, W - 100):.2f},{rng.uniform(0, H - 250):.2f},"
                           f"{rng.uniform(40, 100):.2f},{rng.uniform(100, 250):.2f},{rng.uniform(0.1, 0.5):.2f},-1,-1,-1")
    seq = Path(out) / name
    (seq / "det").mkdir(parents=True, exist_ok=True)
    (seq / "gt").mkdir(parents=True, exist_ok=True)
    (seq / "det" / "det.txt").write_text("\n".join(det) + "\n")
    (seq / "gt" / "gt.txt").write_text("\n".join(gt) + "\n")
    (seq / "seqinfo.ini").write_text(
        f"[Sequence]\nname={name}\nimDir=img1\nframeRate=30\nseqLength={frames}\n"
        f"imWidth={W}\nimHeight={H}\nimExt=.jpg\n")
    print(f"{name}: {frames} frames, {len(gt)} true boxes, {len(det)} detections")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/SYN/train")
    args = ap.parse_args()
    make_sequence(args.out, "SYN-01", frames=300, objects=12, miss=0.05, false_per_frame=1, seed=1)
    make_sequence(args.out, "SYN-02", frames=200, objects=25, miss=0.15, false_per_frame=2, seed=2)
