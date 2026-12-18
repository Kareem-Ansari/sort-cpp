// Unit tests. No framework: each CHECK prints a line on failure and the
// program returns 1 if any failed, which is all CTest needs.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <sstream>
#include <vector>

#include "box.hpp"
#include "hungarian.hpp"
#include "kalman.hpp"
#include "mot_io.hpp"
#include "tracker.hpp"

static int failures = 0;
#define CHECK(cond)                                               \
    do {                                                          \
        if (!(cond)) {                                            \
            std::printf("FAILED line %d: %s\n", __LINE__, #cond); \
            ++failures;                                           \
        }                                                         \
    } while (0)

static bool close_to(double a, double b, double tol = 1e-9) { return std::fabs(a - b) <= tol; }

// A box from its top-left corner and size.
static Box at(double x, double y, double w = 40, double h = 100) { return Box{x, y, x + w, y + h}; }

static void test_iou() {
    CHECK(close_to(iou({0, 0, 10, 10}, {0, 0, 10, 10}), 1.0));
    CHECK(close_to(iou({0, 0, 10, 10}, {20, 20, 30, 30}), 0.0));
    CHECK(close_to(iou({0, 0, 10, 10}, {10, 0, 20, 10}), 0.0));          // only touching
    CHECK(close_to(iou({0, 0, 10, 10}, {5, 0, 15, 10}), 50.0 / 150.0));  // half overlap
    CHECK(close_to(iou({0, 0, 10, 10}, {0, 0, 5, 5}), 0.25));            // one inside the other
    CHECK(close_to(iou({3, 3, 3, 3}, {3, 3, 3, 3}), 0.0));               // no area: no divide by zero
}

static void test_box_conversion() {
    const Box b{100, 200, 140, 300};  // 40 wide, 100 tall
    const auto z = KalmanBoxFilter::to_measurement(b);
    CHECK(close_to(z(0), 120) && close_to(z(1), 250));  // centre
    CHECK(close_to(z(2), 4000));                        // area
    CHECK(close_to(z(3), 0.4));                         // width / height
    KalmanBoxFilter::State x = KalmanBoxFilter::State::Zero();
    x.head<4>() = z;
    const Box back = KalmanBoxFilter::to_box(x);
    CHECK(close_to(back.x1, b.x1) && close_to(back.y1, b.y1) && close_to(back.x2, b.x2) && close_to(back.y2, b.y2));
}

static void test_kalman_straight_line() {
    // A box moving 5 px right and 2 px up per frame, measured exactly.
    KalmanBoxFilter kf(at(100, 300));
    for (int f = 1; f <= 30; ++f) {
        kf.predict();
        kf.update(at(100 + 5.0 * f, 300 - 2.0 * f));
    }
    // It should have learned the speed...
    CHECK(close_to(kf.state()(4), 5.0, 0.05));
    CHECK(close_to(kf.state()(5), -2.0, 0.05));
    CHECK(close_to(kf.state()(6), 0.0, 0.5));  // the size is not changing
    // ...so the next prediction lands on the true next box.
    const Box p = kf.predict();
    const Box truth = at(100 + 5.0 * 31, 300 - 2.0 * 31);
    CHECK(close_to(p.x1, truth.x1, 0.5) && close_to(p.y1, truth.y1, 0.5));
    CHECK(close_to(p.x2, truth.x2, 0.5) && close_to(p.y2, truth.y2, 0.5));
    // The uncertainty matrix must stay symmetric.
    CHECK((kf.covariance() - kf.covariance().transpose()).cwiseAbs().maxCoeff() < 1e-6);
}

static void test_kalman_uncertainty() {
    KalmanBoxFilter kf(at(0, 0));
    const double start = kf.covariance()(0, 0);
    kf.predict();
    const double after_predict = kf.covariance()(0, 0);
    kf.update(at(0, 0));
    const double after_update = kf.covariance()(0, 0);
    CHECK(after_predict > start);          // predicting without a measurement adds doubt
    CHECK(after_update < after_predict);   // a measurement removes some
}

static void test_kalman_area_guard() {
    // A box shrinking fast. Predicting without updates must never give a negative area.
    KalmanBoxFilter kf(at(0, 0, 40, 100));
    for (int f = 1; f <= 5; ++f) {
        kf.predict();
        const double s = 1.0 - 0.15 * f;
        kf.update(at(0, 0, 40 * s, 100 * s));
    }
    for (int f = 0; f < 50; ++f) {
        const Box p = kf.predict();
        CHECK(kf.state()(2) > 0);
        CHECK(!std::isnan(p.x1) && !std::isnan(p.x2));
    }
}

static double total_cost(const std::vector<std::vector<double>>& cost, const std::vector<int>& col_of_row) {
    double sum = 0;
    for (size_t r = 0; r < col_of_row.size(); ++r)
        if (col_of_row[r] >= 0) sum += cost[r][col_of_row[r]];
    return sum;
}

// Tries every possible pairing. Only usable for tiny matrices.
static double brute_force(const std::vector<std::vector<double>>& cost) {
    const int rows = static_cast<int>(cost.size()), cols = static_cast<int>(cost[0].size());
    const bool flip = rows > cols;
    const int small = std::min(rows, cols), large = std::max(rows, cols);
    std::vector<int> perm(large);
    std::iota(perm.begin(), perm.end(), 0);
    double best = 1e300;
    do {
        double sum = 0;
        for (int i = 0; i < small; ++i) sum += flip ? cost[perm[i]][i] : cost[i][perm[i]];
        best = std::min(best, sum);
    } while (std::next_permutation(perm.begin(), perm.end()));
    return best;
}

static void test_hungarian() {
    CHECK(hungarian({}).empty());

    // A classic 3 x 3 example. Cheapest pairing: row 0 - col 1, row 1 - col 0, row 2 - col 2 = 5.
    const std::vector<std::vector<double>> c = {{4, 1, 3}, {2, 0, 5}, {3, 2, 2}};
    const auto a = hungarian(c);
    CHECK(a.size() == 3 && a[0] == 1 && a[1] == 0 && a[2] == 2);
    CHECK(close_to(total_cost(c, a), 5));

    // More rows than columns: one row stays unpaired.
    const auto tall = hungarian({{1.0}, {0.5}, {2.0}});
    CHECK(tall[0] == -1 && tall[1] == 0 && tall[2] == -1);

    // More columns than rows.
    const auto wide = hungarian({{3, 1, 2}});
    CHECK(wide.size() == 1 && wide[0] == 1);

    // 300 random matrices, every shape up to 6 x 6, checked against trying all pairings.
    std::mt19937 rng(0);
    std::uniform_real_distribution<double> value(-1.0, 1.0);
    std::uniform_int_distribution<int> size(1, 6);
    for (int trial = 0; trial < 300; ++trial) {
        const int rows = size(rng), cols = size(rng);
        std::vector<std::vector<double>> m(rows, std::vector<double>(cols));
        for (auto& row : m)
            for (double& x : row) x = value(rng);
        const auto res = hungarian(m);
        // Valid: right number of pairs, and no column used twice.
        std::vector<int> used;
        for (int col : res)
            if (col >= 0) used.push_back(col);
        std::sort(used.begin(), used.end());
        CHECK(static_cast<int>(used.size()) == std::min(rows, cols));
        CHECK(std::adjacent_find(used.begin(), used.end()) == used.end());
        // Optimal: same total as the exhaustive search.
        CHECK(close_to(total_cost(m, res), brute_force(m), 1e-9));
    }
}

static void test_associate() {
    // Two detections listed in the opposite order to the two tracks.
    auto a = associate({at(500, 0), at(0, 0)}, {at(2, 0), at(503, 0)}, 0.3);
    CHECK(a.matches.size() == 2 && a.unmatched_detections.empty() && a.unmatched_tracks.empty());
    for (const Match& m : a.matches) CHECK(m.track == 1 - m.detection);

    // A detection far from every track starts unmatched; a track with no detection too.
    a = associate({at(0, 0), at(900, 900)}, {at(1, 0), at(400, 400)}, 0.3);
    CHECK(a.matches.size() == 1 && a.matches[0].detection == 0 && a.matches[0].track == 0);
    CHECK(a.unmatched_detections == std::vector<int>{1});
    CHECK(a.unmatched_tracks == std::vector<int>{1});

    // Two detections compete for one track: the closer one wins.
    a = associate({at(12, 0), at(3, 0)}, {at(0, 0)}, 0.3);
    CHECK(a.matches.size() == 1 && a.matches[0].detection == 1);
    CHECK(a.unmatched_detections == std::vector<int>{0});

    // Nothing to match against.
    a = associate({at(0, 0)}, {}, 0.3);
    CHECK(a.matches.empty() && a.unmatched_detections == std::vector<int>{0});
    a = associate({}, {at(0, 0)}, 0.3);
    CHECK(a.matches.empty() && a.unmatched_tracks == std::vector<int>{0});
}

static void test_tracker_lifecycle() {
    SortTracker tracker;  // max_age 1, min_hits 3

    // One object moving right. It is reported from the first frame (the
    // start-of-video rule) and keeps id 1.
    for (int f = 1; f <= 10; ++f) {
        const auto out = tracker.update({at(10.0 * f, 50)});
        CHECK(out.size() == 1 && out[0].id == 1);
    }

    // One missed frame: nothing reported, but the track is kept.
    CHECK(tracker.update({}).empty());
    CHECK(tracker.live_tracks() == 1);

    // It comes back. Same track, but it must earn 3 matches in a row again
    // before it is reported.
    CHECK(tracker.update({at(120, 50)}).empty());
    CHECK(tracker.update({at(130, 50)}).empty());
    auto out = tracker.update({at(140, 50)});
    CHECK(out.size() == 1 && out[0].id == 1);

    // Two missed frames: the track is deleted.
    tracker.update({});
    tracker.update({});
    CHECK(tracker.live_tracks() == 0);

    // The same object returning now gets a new id. The frame that creates a
    // track does not count as a match, so it is reported on its fourth frame.
    CHECK(tracker.update({at(170, 50)}).empty());
    CHECK(tracker.update({at(180, 50)}).empty());
    CHECK(tracker.update({at(190, 50)}).empty());
    out = tracker.update({at(200, 50)});
    CHECK(out.size() == 1 && out[0].id == 2);
}

static void test_tracker_two_objects() {
    // Two objects walking towards each other on separate rows, with the
    // detections listed in a different order every other frame.
    SortTracker tracker;
    for (int f = 1; f <= 40; ++f) {
        const Box a = at(10.0 * f, 0), b = at(600 - 10.0 * f, 300);
        const auto out = tracker.update(f % 2 ? std::vector<Box>{a, b} : std::vector<Box>{b, a});
        CHECK(out.size() == 2);
        if (out.size() == 2) {
            CHECK(out[0].id == 1 && out[1].id == 2);
            CHECK(out[0].box.y1 < 150 && out[1].box.y1 > 150);  // id 1 stays on the top row
        }
    }
}

static void test_mot_io() {
    int frame = 0;
    Detection d;
    CHECK(parse_mot_line("3,-1,100.5,200,40,100,0.87,-1,-1,-1", frame, d));
    CHECK(frame == 3 && close_to(d.confidence, 0.87));
    CHECK(close_to(d.box.x1, 100.5) && close_to(d.box.y1, 200) && close_to(d.box.x2, 140.5) && close_to(d.box.y2, 300));
    CHECK(parse_mot_line("1, -1, 5, 5, 10, 10, 1", frame, d));  // spaces and only seven fields
    CHECK(!parse_mot_line("", frame, d));
    CHECK(!parse_mot_line("frame,id,x,y,w,h,conf", frame, d));  // a header line
    CHECK(!parse_mot_line("1,-1,5,5,10", frame, d));            // too short
    CHECK(!parse_mot_line("1,-1,5,5,0,10,1", frame, d));        // zero width
    CHECK(!parse_mot_line("0,-1,5,5,10,10,1", frame, d));       // frames start at 1

    std::ostringstream out;
    write_tracks(out, 7, {{4, Box{10, 20, 50.5, 120.25}}});
    CHECK(out.str() == "7,4,10.00,20.00,40.50,100.25,1,-1,-1,-1\n");
}

int main() {
    test_iou();
    test_box_conversion();
    test_kalman_straight_line();
    test_kalman_uncertainty();
    test_kalman_area_guard();
    test_hungarian();
    test_associate();
    test_tracker_lifecycle();
    test_tracker_two_objects();
    test_mot_io();
    if (failures == 0) std::printf("All tests passed\n");
    return failures == 0 ? 0 : 1;
}
