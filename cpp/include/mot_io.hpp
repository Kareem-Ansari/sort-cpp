// Reading and writing the MOTChallenge text format.
// One line per box:  frame, id, left, top, width, height, confidence, ...
// Frames start at 1, and (left, top) is the top-left corner.
#pragma once
#include <iosfwd>
#include <string>
#include <vector>

#include "box.hpp"
#include "tracker.hpp"

struct Detection {
    Box box;
    double confidence = 0;
};

// Parses one line. Returns false for blank or malformed lines.
bool parse_mot_line(const std::string& line, int& frame, Detection& det);

// Reads a det.txt file into one list per frame: result[0] is frame 1.
// Frames with no detections get an empty list. Detections with a confidence
// below min_confidence are skipped. Throws std::runtime_error if the file
// cannot be opened.
std::vector<std::vector<Detection>> read_detections(const std::string& path, double min_confidence);

// Writes one frame's tracks as MOT result lines.
void write_tracks(std::ostream& out, int frame, const std::vector<TrackedBox>& tracks);
