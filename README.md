# SORT multi-object tracker in C++17

The SORT tracking algorithm (Bewley et al., 2016) written from scratch in C++17: a Kalman filter with Eigen, the Hungarian algorithm for matching, and the track birth and death rules. It reads detections as text files, so it needs no images, no model and no GPU.

## What it does

A detector finds boxes in each video frame but does not know which box is which person from one frame to the next. A tracker adds that: it gives every object an id that stays the same over time.

Each frame, SORT does five things:

1. **Predict.** A Kalman filter per track predicts where its box will be now, assuming constant speed (`cpp/src/kalman.cpp`).
2. **Match.** Predictions are paired with the new detections so the total overlap (IoU) is as large as possible. That is an assignment problem, solved with the Hungarian algorithm (`cpp/src/hungarian.cpp`). Pairs that overlap less than 0.3 are rejected.
3. **Update.** Each matched track corrects its state with its detection.
4. **Birth.** Each unmatched detection starts a new track. A track is only reported after 3 matches in a row, which filters out most false detections.
5. **Death.** A track that goes unmatched for more than `max_age` frames is deleted.

Steps 2, 4 and 5 are in `cpp/src/tracker.cpp`.

## Layout

| Path | What it holds |
|---|---|
| `cpp/src/kalman.cpp` | Kalman filter: 7-number state (centre, area, aspect ratio, three speeds) |
| `cpp/src/hungarian.cpp` | Hungarian algorithm, O(n^3), any rectangular cost matrix |
| `cpp/src/tracker.cpp` | Matching, and track birth and death |
| `cpp/src/mot_io.cpp` | Reads and writes the MOTChallenge text format |
| `cpp/src/main.cpp` | `sort_track`: runs one sequence and times it |
| `cpp/tests/test_sort.cpp` | Unit tests, including the Hungarian algorithm checked against exhaustive search on 300 random matrices |
| `scripts/run_tracker.py` | Runs every sequence under a folder and records speed |
| `eval/run_trackeval.py` | Scores the output with TrackEval (HOTA, MOTA, IDF1) |
| `scripts/make_synthetic.py` | Small made-up sequences used by CI |

## Build

Needs CMake, a C++17 compiler and Eigen.

- macOS: `brew install cmake eigen`
- Raspberry Pi OS or Ubuntu: `sudo apt install -y cmake g++ libeigen3-dev`

```bash
bash scripts/build.sh
```

## Run on MOT17

```bash
bash scripts/get_mot17.sh                                   # text files only, about 10 MB
python scripts/run_tracker.py data/MOT17/train --name sort_cpp
pip install -r requirements-eval.txt
python eval/run_trackeval.py data/MOT17/train --name sort_cpp --benchmark MOT17
```

## Data and credits

- SORT: A. Bewley, Z. Ge, L. Ott, F. Ramos, B. Upcroft, "Simple Online and Realtime Tracking", ICIP 2016. The filter's noise settings follow the authors' implementation (github.com/abewley/sort).
- MOT17: A. Milan, L. Leal-Taixé, I. Reid, S. Roth, K. Schindler, "MOT16: A Benchmark for Multi-Object Tracking", arXiv:1603.00831. The data is for non-commercial research use and is not included in this repo.
- Scoring: TrackEval (github.com/JonathonLuiten/TrackEval).
