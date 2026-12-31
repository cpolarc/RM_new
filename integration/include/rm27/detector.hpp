#pragma once

#include <opencv2/core.hpp>

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace rm27 {

inline constexpr std::array<const char*, 12> kNames{
    "red_1", "red_3", "red_4", "red_7", "blue_1", "blue_3", "blue_4", "blue_7",
    "red_base", "red_outpost", "blue_base", "blue_outpost"};

struct Quad {
    int cls;
    float score;
    std::array<cv::Point2f, 4> q;  // TL, TR, BR, BL in source image pixels
};

// Match the Python query validator for original-pixel TL, TR, BR, BL panels.
bool valid_quad(const Quad& panel);

class Detector {
public:
    explicit Detector(const std::string& model, int threads = 4, bool cuda = false);
    // Accepts CV_8UC3 BGR, including non-contiguous submatrices. The model includes NMS.
    std::vector<Quad> detect(const cv::Mat& bgr, float conf = 0.25f) const;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

}  // namespace rm27
