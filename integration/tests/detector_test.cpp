#include "rm27/detector.hpp"

#include <opencv2/imgproc.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <typename Function>
void expect_invalid(Function fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Invalid input accepted");
}

void seven(cv::Mat& im, int x, cv::Scalar color) {
    cv::rectangle(im, {x - 4, 179}, {x + 30, 211}, cv::Scalar::all(19), -1);
    cv::rectangle(im, {x, 183}, {x + 26, 207}, color, 2);
    cv::line(im, {x + 8, 187}, {x + 17, 187}, color, 4);
    cv::line(im, {x + 17, 187}, {x + 17, 202}, color, 4);
}
}  // namespace

int main(int argc, char** argv) try {
    check(argc == 2, "Pass the path to model/armor.onnx");
    const rm27::Detector detector(argv[1], 2);
    expect_invalid([&] { detector.detect({}); });
    expect_invalid([&] { detector.detect(cv::Mat(20, 20, CV_8UC1)); });
    expect_invalid([&] { detector.detect(cv::Mat(20, 20, CV_32FC3)); });

    cv::Mat image(369, 768, CV_8UC3, cv::Scalar::all(60));
    seven(image, 156, {16, 20, 250});
    seven(image, 492, {250, 80, 12});
    for (float value : {0.001f, 1.01f, std::numeric_limits<float>::quiet_NaN()})
        expect_invalid([&] { detector.detect(image, value); });

    // 369 * 2.5 == 922.5, so Python round() gives height 922 and pad 79.
    cv::Mat storage(1080, 1940, CV_8UC3, cv::Scalar::all(114));
    cv::Mat canvas = storage(cv::Rect(5, 0, 1920, 1080));
    cv::Mat region = canvas(cv::Rect(0, 79, 1920, 922));
    cv::resize(image, region, region.size(), 0, 0, cv::INTER_LINEAR);
    check(!canvas.isContinuous(), "Expected a strided input");
    const auto native = detector.detect(canvas);
    const auto boxes = detector.detect(image);
    check(native.size() == 2 && boxes.size() == 2, "Expected both digit panels");
    check(boxes[0].score >= boxes[1].score, "Confidence order");
    check(boxes[0].cls != boxes[1].cls, "Expected separate red and blue classes");
    for (size_t i = 0; i < boxes.size(); ++i) {
        const auto& b = boxes[i];
        check(b.cls == 3 || b.cls == 7, "Unexpected glyph");
        check(std::string_view(rm27::kNames[b.cls]) == (b.cls == 3 ? "red_7" : "blue_7"),
              "Wrong class name");
        check(b.cls == native[i].cls && std::abs(b.score - native[i].score) < 1.e-4f,
              "Letterbox or strided input changed prediction");
        for (size_t j = 0; j < 4; ++j) {
            const auto& p = native[i].q[j];
            const auto& q = b.q[j];
            check(std::abs(q.x - ((p.x + .5) / 2.5 - .5)) < .001 &&
                  std::abs(q.y - ((p.y + .5 - 79) * 369 / 922 - .5)) < .001, "Pixel centers");
            const int x = (b.cls == 3 ? 156 : 492) + (j == 1 || j == 2 ? 26 : 0);
            check(std::abs(q.x - x) < 2 && std::abs(q.y - (j < 2 ? 183 : 207)) < 2,
                  "Expected TL TR BR BL");
        }
    }
    check(detector.detect(image, 1.f).empty(), "Threshold was ignored");
    check(detector.detect(image, .002f).size() >= 2, "Lower threshold boundary");
    std::cout << "Detector checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
