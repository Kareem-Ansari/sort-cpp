"""Check the C++ tracker against the original SORT implementation (abewley/sort).

Run from the repo root after building:
    python scripts/compare_with_reference.py                    # the 11 sequences shipped with the reference
    python scripts/compare_with_reference.py data/MOT17/train   # any folder that contains */det/det.txt

The reference code is cloned into third_party/ (not committed; it is GPL-3.0)
and run on the same detection files. Both outputs are then compared line by
line: same frames, same track ids, and boxes equal to the two decimals written.
Needs: pip install numpy scipy filterpy
"""
import argparse
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

REF_DIR = Path("third_party/sort_reference")


def load_reference():
    if not (REF_DIR / "sort.py").exists():
        REF_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/abewley/sort", str(REF_DIR)], check=True)
    # sort.py imports plotting libraries for its optional display mode. They
    # are not needed for tracking, so empty placeholders are registered for them.
    for name in ("matplotlib", "matplotlib.pyplot", "matplotlib.patches", "skimage", "skimage.io"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["matplotlib"].use = lambda *a, **k: None
    sys.modules["skimage"].io = sys.modules["skimage.io"]
    sys.path.insert(0, str(REF_DIR))
    import sort  # noqa: E402
    return sort


def reference_rows(sort, det_file, max_age, min_hits, iou):
    sort.KalmanBoxTracker.count = 0  # start ids at 1 for every sequence, as the C++ tracker does
    tracker = sort.Sort(max_age=max_age, min_hits=min_hits, iou_threshold=iou)
    dets_all = np.loadtxt(det_file, delimiter=",")
    rows = {}
    for frame in range(1, int(dets_all[:, 0].max()) + 1):
        dets = dets_all[dets_all[:, 0] == frame, 2:7].copy()
        dets[:, 2:4] += dets[:, 0:2]  # left, top, width, height -> two corners
        for d in tracker.update(dets):
            rows[(frame, int(d[4]))] = (d[0], d[1], d[2] - d[0], d[3] - d[1])
    return rows


def cpp_rows(binary, det_file, out_file, max_age, min_hits, iou):
    subprocess.run([binary, "--det", str(det_file), "--out", str(out_file), "--max-age", str(max_age),
                    "--min-hits", str(min_hits), "--iou", str(iou)], check=True, capture_output=True)
    rows = {}
    for line in Path(out_file).read_text().splitlines():
        p = line.split(",")
        rows[(int(p[0]), int(p[1]))] = tuple(float(v) for v in p[2:6])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=None, help="folder searched for */det/det.txt")
    ap.add_argument("--binary", default="cpp/build/sort_track")
    ap.add_argument("--max-age", type=int, default=1)
    ap.add_argument("--min-hits", type=int, default=3)
    ap.add_argument("--iou", type=float, default=0.3)
    args = ap.parse_args()

    if not Path(args.binary).exists():
        sys.exit(f"{args.binary} not found. Build the C++ tracker first.")
    sort = load_reference()
    root = Path(args.root) if args.root else REF_DIR / "data" / "train"
    det_files = sorted(root.rglob("det/det.txt"))
    if not det_files:
        sys.exit(f"No det/det.txt files under {root}")

    all_ok, total_rows = True, 0
    with tempfile.TemporaryDirectory() as tmp:
        for det_file in det_files:
            name = det_file.parent.parent.name
            ref = reference_rows(sort, det_file, args.max_age, args.min_hits, args.iou)
            cpp = cpp_rows(args.binary, det_file, Path(tmp) / f"{name}.txt", args.max_age, args.min_hits, args.iou)
            only_ref, only_cpp = len(ref.keys() - cpp.keys()), len(cpp.keys() - ref.keys())
            # The C++ file holds two decimals, so allow half a hundredth plus float noise.
            worst = max((abs(a - b) for k in ref.keys() & cpp.keys() for a, b in zip(ref[k], cpp[k])), default=0.0)
            ok = only_ref == 0 and only_cpp == 0 and worst <= 0.0051
            all_ok &= ok
            total_rows += len(ref)
            print(f"{name:20s} reference rows {len(ref):6d}  C++ rows {len(cpp):6d}  "
                  f"missing {only_ref}  extra {only_cpp}  largest box difference {worst:.4f} px  "
                  f"{'MATCH' if ok else 'MISMATCH'}")
    print(f"\n{len(det_files)} sequences, {total_rows} tracked boxes: {'ALL MATCH' if all_ok else 'MISMATCH'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
