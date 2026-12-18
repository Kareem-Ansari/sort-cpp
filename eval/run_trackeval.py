"""Score tracker output with TrackEval, the standard MOTChallenge scoring tool.

    python eval/run_trackeval.py data/MOT17/train --name sort_cpp --benchmark MOT17

TrackEval wants a strict folder layout, so this script builds that layout in
eval/work/ (not committed) from the ground truth under the data folder and the
tracks in results/tracks/<name>/, runs the HOTA, CLEAR (MOTA) and Identity
(IDF1) metrics, and writes results/<name>_scores.csv.

Needs: pip install numpy scipy "git+https://github.com/JonathonLuiten/TrackEval"
"""
import argparse
import contextlib
import csv
import io
import shutil
import sys
from pathlib import Path

import numpy as np

# TrackEval still uses names that NumPy removed in version 1.24.
for _name, _type in (("float", float), ("int", int), ("bool", bool)):
    if not hasattr(np, _name):
        setattr(np, _name, _type)

import trackeval  # noqa: E402

KEEP = ["HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "CLR_FP", "CLR_FN", "Frag", "MT", "ML", "Dets", "GT_Dets", "IDs", "GT_IDs"]


def score(seqs, tracks_dir, name, benchmark, work=Path("eval/work"), quiet=True):
    """Scores the tracks for the given sequence folders. Returns one dict per
    sequence plus a COMBINED one (last), with HOTA, MOTA and IDF1 as percentages."""
    tracks_dir = Path(tracks_dir)
    split = f"{benchmark}-train"
    shutil.rmtree(work, ignore_errors=True)
    gt_root = work / "gt" / "mot_challenge"
    trk_data = work / "trackers" / "mot_challenge" / split / name / "data"
    (gt_root / "seqmaps").mkdir(parents=True)
    trk_data.mkdir(parents=True)
    for seq in seqs:
        dest = gt_root / split / seq.name
        (dest / "gt").mkdir(parents=True)
        shutil.copy(seq / "gt" / "gt.txt", dest / "gt" / "gt.txt")
        shutil.copy(seq / "seqinfo.ini", dest / "seqinfo.ini")
        shutil.copy(tracks_dir / f"{seq.name}.txt", trk_data / f"{seq.name}.txt")
    (gt_root / "seqmaps" / f"{split}.txt").write_text("name\n" + "\n".join(s.name for s in seqs) + "\n")

    eval_cfg = trackeval.Evaluator.get_default_eval_config()
    eval_cfg.update({"USE_PARALLEL": False, "PRINT_CONFIG": False, "PRINT_RESULTS": False, "PLOT_CURVES": False,
                     "OUTPUT_DETAILED": True, "OUTPUT_SUMMARY": True, "PRINT_ONLY_COMBINED": True,
                     "TIME_PROGRESS": False, "DISPLAY_LESS_PROGRESS": True})
    data_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    data_cfg.update({"GT_FOLDER": str(gt_root), "TRACKERS_FOLDER": str(work / "trackers" / "mot_challenge"),
                     "BENCHMARK": benchmark, "SPLIT_TO_EVAL": "train", "TRACKERS_TO_EVAL": [name],
                     "PRINT_CONFIG": False})
    with contextlib.redirect_stdout(io.StringIO() if quiet else sys.stdout):
        evaluator = trackeval.Evaluator(eval_cfg)
        dataset = trackeval.datasets.MotChallenge2DBox(data_cfg)
        metrics = [trackeval.metrics.HOTA({"PRINT_CONFIG": False}), trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
                   trackeval.metrics.Identity({"PRINT_CONFIG": False})]
        _, messages = evaluator.evaluate([dataset], metrics)
    status = messages["MotChallenge2DBox"][name]
    if status != "Success":
        raise RuntimeError(f"TrackEval failed: {status}")

    # TrackEval writes one row per sequence plus a COMBINED row. Columns such as
    # HOTA___AUC and MOTA are fractions; they are returned here as percentages.
    detailed = work / "trackers" / "mot_challenge" / split / name / "pedestrian_detailed.csv"
    rename = {"HOTA___AUC": "HOTA", "DetA___AUC": "DetA", "AssA___AUC": "AssA"}
    rows = []
    with open(detailed, newline="") as f:
        for raw in csv.DictReader(f):
            row = {rename.get(k, k): v for k, v in raw.items()}
            out = {"sequence": row["seq"]}
            for k in KEEP:
                v = float(row[k])
                out[k] = round(100 * v, 2) if k in ("HOTA", "DetA", "AssA", "MOTA", "IDF1") else int(v)
            rows.append(out)
    rows.sort(key=lambda r: (r["sequence"] == "COMBINED", r["sequence"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="folder searched for */gt/gt.txt")
    ap.add_argument("--name", default="sort_cpp")
    ap.add_argument("--benchmark", default="MOT17")
    ap.add_argument("--min-mota", type=float, default=None, help="exit with an error if combined MOTA is below this (used by CI)")
    args = ap.parse_args()

    tracks_dir = Path("results/tracks") / args.name
    gt_files = sorted(Path(args.root).rglob("gt/gt.txt"))
    seqs = [g.parent.parent for g in gt_files if (tracks_dir / f"{g.parent.parent.name}.txt").exists()]
    if not seqs:
        sys.exit(f"No sequences with both ground truth under {args.root} and tracks in {tracks_dir}")

    rows = score(seqs, tracks_dir, args.name, args.benchmark)
    scores = Path("results") / f"{args.name}_scores.csv"
    with open(scores, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'sequence':18s} {'HOTA':>6s} {'MOTA':>6s} {'IDF1':>6s} {'IDSW':>6s} {'FP':>7s} {'FN':>7s}")
    for r in rows:
        print(f"{r['sequence']:18s} {r['HOTA']:6.2f} {r['MOTA']:6.2f} {r['IDF1']:6.2f} {r['IDSW']:6d} {r['CLR_FP']:7d} {r['CLR_FN']:7d}")
    print(f"\nWrote {scores}")
    if args.min_mota is not None and rows[-1]["MOTA"] < args.min_mota:
        sys.exit(f"Combined MOTA {rows[-1]['MOTA']} is below the required {args.min_mota}")


if __name__ == "__main__":
    main()
