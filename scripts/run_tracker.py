"""Run the C++ tracker on every sequence under a folder and time it.

    python scripts/run_tracker.py data/MOT17/train --name sort_cpp
    python scripts/run_tracker.py data/MOT17/train --name sort_cpp_tuned --config configs/tuned.json

Writes results/tracks/<name>/<sequence>.txt (MOT format) and
results/<name>_speed.csv. Only uses the Python standard library.
"""
import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path


def detector_of(seq):
    """MOT17 names end in the detector that made the boxes, for example MOT17-02-DPM."""
    last = seq.split("-")[-1]
    return last if last in ("DPM", "FRCNN", "SDP") else "ALL"


def load_config(path):
    """A JSON file such as configs/tuned.json: max_age, min_hits, iou, and min_conf per detector."""
    return json.loads(Path(path).read_text()) if path else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="folder searched for */det/det.txt")
    ap.add_argument("--name", default="sort_cpp", help="label for this run")
    ap.add_argument("--binary", default="cpp/build/sort_track")
    ap.add_argument("--max-age", type=int, default=1)
    ap.add_argument("--min-hits", type=int, default=3)
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--min-conf", type=float, default=None, help="one confidence threshold for all sequences")
    ap.add_argument("--config", default=None, help="JSON settings file, for example configs/tuned.json; overrides the options above")
    ap.add_argument("--repeat", type=int, default=5, help="timing repeats; the fastest is kept")
    ap.add_argument("--device", default="unknown", help="machine name for the speed file")
    args = ap.parse_args()

    if not Path(args.binary).exists():
        sys.exit(f"{args.binary} not found. Build the C++ tracker first.")
    det_files = sorted(Path(args.root).rglob("det/det.txt"))
    if not det_files:
        sys.exit(f"No det/det.txt files under {args.root}")
    cfg = load_config(args.config)
    max_age, min_hits, iou = cfg.get("max_age", args.max_age), cfg.get("min_hits", args.min_hits), cfg.get("iou", args.iou)
    out_dir = Path("results/tracks") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, total_frames, total_ms = [], 0, 0.0
    for det in det_files:
        seq = det.parent.parent.name
        cmd = [args.binary, "--det", str(det), "--out", str(out_dir / f"{seq}.txt"),
               "--max-age", str(max_age), "--min-hits", str(min_hits), "--iou", str(iou),
               "--repeat", str(args.repeat)]
        min_conf = cfg.get("min_conf", {}).get(detector_of(seq), args.min_conf)
        if min_conf is not None:
            cmd += ["--min-conf", str(min_conf)]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            sys.exit(f"{seq}: {done.stderr.strip()}")
        stats = dict(re.findall(r"(\w+)=([\d.]+)", done.stdout))
        frames, ms = int(stats["frames"]), float(stats["time_ms"])
        total_frames += frames
        total_ms += ms
        rows.append({"device": args.device, "sequence": seq, "frames": frames, "detections": int(stats["detections"]),
                     "tracked_boxes": int(stats["tracked_boxes"]), "time_ms": round(ms, 3),
                     "fps": round(1000 * frames / ms) if ms > 0 else 0})
        print(f"{seq:18s} {frames:5d} frames  {int(stats['detections']):7d} detections  {ms:8.2f} ms  {rows[-1]['fps']:7d} fps")

    fps = round(1000 * total_frames / total_ms) if total_ms > 0 else 0
    rows.append({"device": args.device, "sequence": "ALL", "frames": total_frames,
                 "detections": sum(r["detections"] for r in rows), "tracked_boxes": sum(r["tracked_boxes"] for r in rows),
                 "time_ms": round(total_ms, 3), "fps": fps})
    speed_file = Path("results") / f"{args.name}_speed_{re.sub(r'[^A-Za-z0-9]+', '_', args.device)}.csv"
    with open(speed_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{len(det_files)} sequences, {total_frames} frames in {total_ms:.1f} ms = {fps} frames per second (tracking only)")
    print(f"Tracks in {out_dir}/, speed in {speed_file}")


if __name__ == "__main__":
    main()
