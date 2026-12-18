# SORT multi-object tracker in C++17

The SORT tracking algorithm (Bewley et al., 2016) written from scratch in C++17: a Kalman filter with Eigen, the Hungarian algorithm for matching, and the track birth and death rules. It reads detections as text files, so it needs no images, no model and no GPU.

## Results

Scored on the 21 MOT17 training sequences (7 videos, each with detections from 3 detectors: DPM, Faster R-CNN and SDP), using the detections that ship with the benchmark and TrackEval.

**Accuracy with the standard SORT settings** (`max_age` 1, `min_hits` 3, IoU 0.3):

| Sequences | HOTA | MOTA | IDF1 | ID switches |
|---|---|---|---|---|
| All 21 | 41.1 | 44.8 | 45.8 | 2,702 |

A tracker can only be as good as its detections, and the three detectors differ a lot. Mean over each detector's 7 sequences:

| Detector | HOTA | MOTA | IDF1 |
|---|---|---|---|
| DPM | 26.0 | 26.5 | 31.1 |
| Faster R-CNN | 42.8 | 47.9 | 49.2 |
| SDP | 46.1 | 57.2 | 53.6 |

**Speed, tracking only** (file reading and writing excluded; fastest of 5 runs per sequence):

| Device | All 15,948 frames | Frames per second | Slowest sequence |
|---|---|---|---|
| MacBook M4 | 135 ms | 118,000 | 34,900 fps |
| Raspberry Pi 5 | 379 ms | 42,000 | 11,200 fps |

The slowest sequence on both is MOT17-04-DPM, the most crowded one, with about 38 detections per frame. Tracking is a tiny cost next to detection: on the Pi, even that sequence takes under 0.1 ms per frame.

**Same output on both machines.** The 21 output files are byte-identical on the Mac (AppleClang 21, Eigen 5.0) and the Pi (GCC 14.2, Eigen 3.4): the checksum of all of them together is the same.

**Same output as the authors' implementation.** `scripts/compare_with_reference.py` runs this tracker and the original Python SORT (github.com/abewley/sort) on the same detection files and compares every line. On the 11 sequences that ship with the reference, all 28,203 tracked boxes agree: same frames, same track ids, and boxes equal to the two decimals written.

Numbers are in `results/`: `sort_cpp_scores.csv` (per sequence) and `sort_cpp_speed_*.csv`.

## Tuning: a trade-off, not a free win

MOT17 has ground truth only for its training videos, so they are all there is to both tune and report on. To keep that honest, `scripts/tune.py` chose settings on four videos (02, 05, 09, 10) and scored the other three (04, 11, 13) once at the end. It tried 40 settings and picked the best HOTA: `max_age` 8, `min_hits` 1, IoU 0.2, and dropping Faster R-CNN detections below 0.736 confidence (`configs/tuned.json`).

| Split | Settings | HOTA | MOTA | IDF1 | ID switches | False positives |
|---|---|---|---|---|---|---|
| Tuning videos (12 seq.) | default | 33.8 | 38.6 | 39.5 | 1,400 | 4,873 |
| Tuning videos (12 seq.) | tuned | 35.3 | 39.0 | 41.3 | 1,916 | 8,999 |
| Held-out videos (9 seq.) | default | 45.1 | 48.7 | 49.6 | 1,302 | 10,604 |
| Held-out videos (9 seq.) | tuned | 46.6 | 47.2 | 52.1 | 1,513 | 18,906 |

On the held-out videos, HOTA rose 1.5 points and IDF1 2.5, but MOTA fell 1.5 and false positives nearly doubled. Keeping a track alive through 8 missed frames lets identities survive short gaps, which is what HOTA and IDF1 reward. Reporting a track from its first match lets more false detections through, which is what MOTA punishes.

The cost falls almost entirely on the noisiest detector. With the tuned settings, DPM's mean MOTA drops from 26.5 to 21.2, while Faster R-CNN (47.9 to 48.9) and SDP (57.2 to 60.5) improve on every measure. So the right settings depend on the detector, and on whether a false track or a broken identity costs more in the application. The gain on the held-out videos is the same size as on the tuning videos, so it is not an artefact of fitting the tuning set.

Every setting tried is in `results/tuning_log.csv`.

## Limits

- **Motion only.** SORT matches on box overlap and uses no appearance. When people cross or are hidden for more than a few frames, identities can swap. That is SORT's known weakness, and it shows in the 2,702 ID switches.
- **Training sequences, public detections.** The MOT17 test set's ground truth is not public, so these are not leaderboard numbers and should not be compared with published test-set results.
- **Speed is for the tracker alone**, measured on recorded detections. A real pipeline's frame rate is set by the detector.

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
| `scripts/compare_with_reference.py` | Compares the output line by line with the original Python SORT |
| `scripts/tune.py` | Chooses settings on some videos and tests on held-out ones |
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
python scripts/tune.py data/MOT17/train --tune 02,05,09,10  # about a minute
```

Every push builds the tracker, runs the unit tests, and tracks and scores two synthetic sequences (`.github/workflows/ci.yml`).

## Data and credits

- SORT: A. Bewley, Z. Ge, L. Ott, F. Ramos, B. Upcroft, "Simple Online and Realtime Tracking", ICIP 2016. The filter's noise settings follow the authors' implementation (github.com/abewley/sort).
- MOT17: A. Milan, L. Leal-Taixé, I. Reid, S. Roth, K. Schindler, "MOT16: A Benchmark for Multi-Object Tracking", arXiv:1603.00831. The data is for non-commercial research use and is not included in this repo.
- Scoring: TrackEval (github.com/JonathonLuiten/TrackEval).
