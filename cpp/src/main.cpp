// Runs SORT over one sequence's detections and writes the tracks in MOT format.
//
// Usage: sort_track --det det.txt --out tracks.txt
//                   [--max-age 1] [--min-hits 3] [--iou 0.3] [--min-conf X] [--repeat 1]
//
// Prints one summary line: frames, detections, tracker time and frames per second.
// The time covers the tracking only, not reading or writing files. With
// --repeat N the tracking runs N times and the fastest run is reported, which
// steadies the timing on short sequences.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "mot_io.hpp"
#include "tracker.hpp"

int main(int argc, char** argv) {
    try {
        std::map<std::string, std::string> opt;
        for (int i = 1; i + 1 < argc; i += 2) opt[argv[i]] = argv[i + 1];
        if (argc % 2 == 0 || !opt.count("--det") || !opt.count("--out")) {
            std::fprintf(stderr, "Usage: sort_track --det det.txt --out tracks.txt [--max-age 1] "
                                 "[--min-hits 3] [--iou 0.3] [--min-conf X] [--repeat 1]\n");
            return 2;
        }
        SortParams params;
        if (opt.count("--max-age")) params.max_age = std::stoi(opt["--max-age"]);
        if (opt.count("--min-hits")) params.min_hits = std::stoi(opt["--min-hits"]);
        if (opt.count("--iou")) params.iou_threshold = std::stod(opt["--iou"]);
        const double min_conf =
            opt.count("--min-conf") ? std::stod(opt["--min-conf"]) : -std::numeric_limits<double>::infinity();
        const int repeat = opt.count("--repeat") ? std::max(1, std::stoi(opt["--repeat"])) : 1;

        const auto frames = read_detections(opt["--det"], min_conf);

        // Strip the confidences once, so the timed loop holds only tracking.
        std::vector<std::vector<Box>> boxes(frames.size());
        size_t n_detections = 0;
        for (size_t f = 0; f < frames.size(); ++f) {
            for (const Detection& d : frames[f]) boxes[f].push_back(d.box);
            n_detections += frames[f].size();
        }

        std::vector<std::vector<TrackedBox>> results;
        double best_ms = std::numeric_limits<double>::infinity();
        for (int r = 0; r < repeat; ++r) {
            SortTracker tracker(params);
            std::vector<std::vector<TrackedBox>> run(boxes.size());
            const auto start = std::chrono::steady_clock::now();
            for (size_t f = 0; f < boxes.size(); ++f) run[f] = tracker.update(boxes[f]);
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            best_ms = std::min(best_ms, ms);
            results = std::move(run);
        }

        std::ofstream out(opt["--out"]);
        if (!out) {
            std::fprintf(stderr, "Could not write %s\n", opt["--out"].c_str());
            return 1;
        }
        size_t n_tracked = 0;
        for (size_t f = 0; f < results.size(); ++f) {
            write_tracks(out, static_cast<int>(f) + 1, results[f]);
            n_tracked += results[f].size();
        }

        const double fps = best_ms > 0 ? 1000.0 * static_cast<double>(frames.size()) / best_ms : 0.0;
        std::printf("frames=%zu detections=%zu tracked_boxes=%zu time_ms=%.3f fps=%.0f\n", frames.size(),
                    n_detections, n_tracked, best_ms, fps);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
