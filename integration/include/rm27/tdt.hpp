#pragma once

#include "rm27/detector.hpp"
#include <BaseInfer.hpp>
#if defined(RM27_TDT_WITH_TENSORRT)
#include <yolos.hpp>
#else
#include <rm27/tdt_box.hpp>  // The exact Box declarations from the pinned yolos.hpp.
#endif

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace rm27 {

// T-DT's single-class detector uses label 0. Keep the 12-way ID separately.
// https://github.com/T-DT-Algorithm-2026/T-DT_Radar/blob/0bc3e37a6c62edcf4852363e55874bceacca22aa/src/tdt_vision/detect/src/detect.cpp#L270-L407
inline int tdt_color(int cls) {
    if (cls < 0 || cls >= static_cast<int>(kNames.size()))
        throw std::invalid_argument("invalid RM27 class");
    return (cls < 4 || cls == 8 || cls == 9) ? 2 : 0;
}

inline yolo::Box to_tdt(const Quad& board) {
    if (!valid_quad(board)) throw std::invalid_argument("Invalid T-DT quadrilateral");
    const auto start = board.q.front();
    yolo::Box box(start.x, start.y, start.x, start.y, board.score, 0);
    box.points.reserve(8);
    for (const auto& p : board.q) {
        box.left = std::min(box.left, p.x);
        box.right = std::max(box.right, p.x);
        box.top = std::min(box.top, p.y);
        box.bottom = std::max(box.bottom, p.y);
        box.points.push_back(p.x);
        box.points.push_back(p.y);
    }
    return box;
}

struct TdtFrame {
    std::vector<Quad> predictions;
    yolo::BoxArray boxes;
};

// Same interface as armor_yolo. One item per ROI, in that ROI's pixel coordinates.
// https://github.com/T-DT-Algorithm-2026/T-DT_Radar/blob/0bc3e37a6c62edcf4852363e55874bceacca22aa/src/tdt_vision/infer/include/BaseInfer.hpp#L14-L35
class TdtDetector final : public tdt_radar::Infer<yolo::BoxArray> {
public:
    explicit TdtDetector(Detector detector) : detector_(std::move(detector)) {}

    TdtFrame detect(const cv::Mat& bgr, float threshold = .25f) const {
        TdtFrame frame{detector_.detect(bgr, threshold), {}};
        frame.boxes.reserve(frame.predictions.size());
        for (const auto& q : frame.predictions) frame.boxes.emplace_back(to_tdt(q));
        return frame;
    }

    TdtFrame forward_full(const tdt_radar::Image& image, float threshold = .25f) const {
        if (!image.bgrptr || image.width <= 0 || image.height <= 0)
            throw std::invalid_argument("expected a packed BGR image");
        // cv::Mat's borrowing constructor requires a mutable pointer. detect() only reads it.
        const cv::Mat view(image.height, image.width, CV_8UC3, const_cast<void*>(image.bgrptr));
        return detect(view, threshold);
    }

    yolo::BoxArray forward(const tdt_radar::Image& image, void* stream = nullptr) override {
        if (stream) throw std::invalid_argument("external CUDA streams are unsupported");
        return forward_full(image).boxes;
    }

    std::vector<yolo::BoxArray> forwards(const std::vector<tdt_radar::Image>& images,
                                         void* stream = nullptr) override {
        if (stream) throw std::invalid_argument("external CUDA streams are unsupported");
        std::vector<yolo::BoxArray> result;
        result.reserve(images.size());
        for (const auto& image : images) result.emplace_back(forward(image));
        return result;
    }
private:
    Detector detector_;
};

}  // namespace rm27
