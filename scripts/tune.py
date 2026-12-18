"""Tune the tracker's settings once, on part of the data, and test on the rest.

    python scripts/tune.py data/MOT17/train --tune 02,05,09,10 --benchmark MOT17

MOT17 only has ground truth for its training videos, so those are all there is
to both tune and report on. To keep the report honest, the videos are split:
settings are chosen on the --tune videos only, and the other videos are held
out and scored once at the end.

Stage 1: for each detector, choose the confidence threshold below which
         detections are ignored. Candidates are percentiles of that detector's
         confidences, so nothing about their scale is assumed.
Stage 2: with those thresholds fixed, choose max_age, min_hits and the IoU
         threshold from a small grid.
Both stages pick the setting with the highest HOTA.

Writes configs/tuned.json, results/tuning_log.csv (every setting tried) and
results/tuning_summary.csv (before and after, on each split).
"""
import argparse
import csv
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tracker import detector_of  # noqa: E402
from run_trackeval import score  # noqa: E402

DEFAULT = {"max_age": 1, "min_hits": 3, "iou": 0.3, "min_conf": {}}
PERCENTILES = [10, 20, 30, 40, 50, 60, 70]
GRID = {"max_age": [1, 2, 3, 5, 8], "min_hits": [1, 3], "iou": [0.2, 0.3]}


def video_of(seq_name):
    """'MOT17-02-DPM' -> '02'."""
    parts = seq_name.split("-")
    return parts[1] if len(parts) > 1 else seq_name


def run(binary, seqs, cfg, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for seq in seqs:
        cmd = [binary, "--det", str(seq / "det" / "det.txt"), "--out", str(out_dir / f"{seq.name}.txt"),
               "--max-age", str(cfg["max_age"]), "--min-hits", str(cfg["min_hits"]), "--iou", str(cfg["iou"])]
        min_conf = cfg["min_conf"].get(detector_of(seq.name))
        if min_conf is not None:
            cmd += ["--min-conf", str(min_conf)]
        subprocess.run(cmd, check=True, capture_output=True)


def evaluate(binary, seqs, cfg, benchmark, out_dir=Path("eval/tune_tracks")):
    run(binary, seqs, cfg, out_dir)
    return score(seqs, out_dir, "tune", benchmark)[-1]  # the COMBINED row


def confidences(seqs):
    values = []
    for seq in seqs:
        for line in (seq / "det" / "det.txt").read_text().splitlines():
            parts = line.split(",")
            if len(parts) >= 7:
                values.append(float(parts[6]))
    return sorted(values)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--tune", required=True, help="comma-separated video numbers to tune on, for example 02,05,09,10")
    ap.add_argument("--benchmark", default="MOT17")
    ap.add_argument("--binary", default="cpp/build/sort_track")
    args = ap.parse_args()

    seqs = [g.parent.parent for g in sorted(Path(args.root).rglob("gt/gt.txt"))]
    tune_videos = set(args.tune.split(","))
    tune = [s for s in seqs if video_of(s.name) in tune_videos]
    held = [s for s in seqs if video_of(s.name) not in tune_videos]
    if not tune or not held:
        sys.exit("Both the tune split and the held-out split need at least one sequence.")
    print(f"Tune on {len(tune)} sequences, hold out {len(held)}.")

    start, log = time.time(), []

    def record(stage, cfg, row, note=""):
        log.append({"stage": stage, "note": note, "max_age": cfg["max_age"], "min_hits": cfg["min_hits"],
                    "iou": cfg["iou"], "min_conf": json.dumps(cfg["min_conf"]), "HOTA": row["HOTA"],
                    "MOTA": row["MOTA"], "IDF1": row["IDF1"], "IDSW": row["IDSW"]})

    # Stage 1: confidence threshold per detector.
    best = json.loads(json.dumps(DEFAULT))
    for det in sorted({detector_of(s.name) for s in tune}):
        det_seqs = [s for s in tune if detector_of(s.name) == det]
        conf = confidences(det_seqs)
        candidates = [None] + sorted({round(conf[int(len(conf) * p / 100)], 3) for p in PERCENTILES})
        results = []
        for c in candidates:
            cfg = json.loads(json.dumps(DEFAULT))
            if c is not None:
                cfg["min_conf"][det] = c
            row = evaluate(args.binary, det_seqs, cfg, args.benchmark)
            record("1 confidence", cfg, row, det)
            results.append((row["HOTA"], c))
            print(f"  {det:6s} min_conf {str(c):>7s}  HOTA {row['HOTA']:6.2f}  MOTA {row['MOTA']:6.2f}  IDF1 {row['IDF1']:6.2f}")
        top_hota, top_c = max(results, key=lambda r: r[0])
        if top_c is not None:
            best["min_conf"][det] = top_c
        print(f"  -> {det}: keep detections with confidence >= {top_c} (HOTA {top_hota})\n")

    # Stage 2: track lifetime settings, with the thresholds fixed.
    results = []
    for max_age, min_hits, iou in itertools.product(GRID["max_age"], GRID["min_hits"], GRID["iou"]):
        cfg = dict(best, max_age=max_age, min_hits=min_hits, iou=iou)
        row = evaluate(args.binary, tune, cfg, args.benchmark)
        record("2 lifetime", cfg, row)
        results.append((row["HOTA"], max_age, min_hits, iou))
        print(f"  max_age {max_age}  min_hits {min_hits}  iou {iou}  HOTA {row['HOTA']:6.2f}  MOTA {row['MOTA']:6.2f}  IDF1 {row['IDF1']:6.2f}")
    _, best["max_age"], best["min_hits"], best["iou"] = max(results, key=lambda r: r[0])

    Path("configs").mkdir(exist_ok=True)
    Path("configs/tuned.json").write_text(json.dumps(best, indent=2) + "\n")
    with open("results/tuning_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log[0].keys())
        writer.writeheader()
        writer.writerows(log)

    # Before and after, on each split. The held-out rows are the honest ones.
    summary = []
    print(f"\n{'split':22s} {'settings':9s} {'HOTA':>6s} {'MOTA':>6s} {'IDF1':>6s} {'IDSW':>6s} {'FP':>7s} {'FN':>7s}")
    for split_name, split in (("tune", tune), ("held-out", held), ("all", seqs)):
        for label, cfg in (("default", DEFAULT), ("tuned", best)):
            row = evaluate(args.binary, split, cfg, args.benchmark)
            summary.append({"split": split_name, "sequences": len(split), "settings": label,
                            **{k: row[k] for k in ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "CLR_FP", "CLR_FN")}})
            print(f"{split_name + ' (' + str(len(split)) + ' seq)':22s} {label:9s} {row['HOTA']:6.2f} {row['MOTA']:6.2f} "
                  f"{row['IDF1']:6.2f} {row['IDSW']:6d} {row['CLR_FP']:7d} {row['CLR_FN']:7d}")
    with open("results/tuning_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    print(f"\nChosen settings: {json.dumps(best)}")
    print(f"{len(log)} settings tried in {time.time() - start:.0f} s.")
    print("Wrote configs/tuned.json, results/tuning_log.csv and results/tuning_summary.csv")


if __name__ == "__main__":
    main()
