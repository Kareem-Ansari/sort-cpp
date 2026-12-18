#include "mot_io.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <ostream>
#include <stdexcept>

bool parse_mot_line(const std::string& line, int& frame, Detection& det) {
    // Split on commas and read the first seven numbers.
    double v[7];
    const char* p = line.c_str();
    for (int i = 0; i < 7; ++i) {
        char* end = nullptr;
        v[i] = std::strtod(p, &end);
        if (end == p) return false;  // no number here
        p = end;
        while (*p == ' ' || *p == '\t') ++p;
        if (i < 6) {
            if (*p != ',') return false;
            ++p;
        }
    }
    if (v[0] < 1 || v[4] <= 0 || v[5] <= 0) return false;  // bad frame number or empty box
    frame = static_cast<int>(v[0]);
    // The one place that converts MOT's left, top, width, height into corners.
    det.box = Box{v[2], v[3], v[2] + v[4], v[3] + v[5]};
    det.confidence = v[6];
    return true;
}

std::vector<std::vector<Detection>> read_detections(const std::string& path, double min_confidence) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Could not open " + path);
    std::vector<std::vector<Detection>> frames;
    std::string line;
    while (std::getline(in, line)) {
        int frame = 0;
        Detection det;
        if (!parse_mot_line(line, frame, det)) continue;
        if (static_cast<size_t>(frame) > frames.size()) frames.resize(frame);
        if (det.confidence < min_confidence) continue;
        frames[frame - 1].push_back(det);
    }
    return frames;
}

void write_tracks(std::ostream& out, int frame, const std::vector<TrackedBox>& tracks) {
    char line[160];
    for (const TrackedBox& t : tracks) {
        std::snprintf(line, sizeof(line), "%d,%d,%.2f,%.2f,%.2f,%.2f,1,-1,-1,-1\n", frame, t.id, t.box.x1,
                      t.box.y1, t.box.x2 - t.box.x1, t.box.y2 - t.box.y1);
        out << line;
    }
}
