#include "rm27/fyt.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (0)

static void check_light(const fyt::auto_aim::Light& light, cv::Point2f top,
                        cv::Point2f bottom, int color) {
    CHECK(static_cast<int>(light.color) == color);
    CHECK(light.top == top && light.bottom == bottom);
    CHECK(light.center == (top + bottom) * 0.5f);
    CHECK(light.cv::RotatedRect::center == light.center);
    CHECK(light.width == 0 && light.size.width == 0);
    CHECK(std::abs(light.length - cv::norm(top - bottom)) < 1e-5);
    CHECK(std::abs(light.length - light.size.height) < 1e-5);
    CHECK(cv::norm(light.axis * light.length - (top - bottom)) < 1e-5);
    CHECK(std::abs(light.tilt_angle - std::abs(light.angle)) < 1e-5);
    cv::Point2f endpoints[4];
    light.points(endpoints);
    CHECK(cv::norm(endpoints[0] - bottom) < 1e-5 && cv::norm(endpoints[1] - top) < 1e-5);
}

static void must_reject(const rm27::Quad& input, const cv::Mat* image = nullptr) {
    try {
        if (image) rm27::to_fyt_2027(*image, input);
        else rm27::to_fyt(input);
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid FYT input accepted");
}

static void check_number_image() {
    // Identity transform on a strided ROI. Both colors are dark in grayscale.
    cv::Mat storage(90, 106, CV_8UC3, cv::Scalar(200, 0, 0));
    cv::Mat image = storage(cv::Rect(3, 1, 98, 88));
    image(cv::Rect(19, 24, 8, 33)).setTo(cv::Scalar(0, 0, 200));
    image(cv::Rect(35, 14, 21, 4)).setTo(cv::Scalar(0, 0, 200));
    cv::Mat expected = cv::Mat::zeros(88, 98, CV_8UC1);
    expected(cv::Rect(19, 24, 8, 33)).setTo(255);
    expected(cv::Rect(35, 14, 21, 4)).setTo(255);
    const rm27::Quad panel{0, .75f, {{{6, 6}, {91, 6}, {91, 81}, {6, 81}}}};
    const auto a = rm27::to_fyt_2027(image, panel);
    CHECK(a.number_img.type() == CV_8UC1 && a.number_img.size() == expected.size());
    CHECK(cv::norm(a.number_img, expected, cv::NORM_INF) == 0);

    // Perspective and extrapolation at the frame edge must preserve LED positions.
    cv::Mat edge(76, 96, CV_8UC3, cv::Scalar::all(0));
    const rm27::Quad skew{8, .75f, {{{0, 0}, {85, 0}, {95, 75}, {0, 75}}}};
    edge.at<cv::Vec3b>(0, 0) = edge.at<cv::Vec3b>(0, 85) = edge.at<cv::Vec3b>(75, 95) =
        cv::Vec3b(255, 255, 255);
    const auto bw = rm27::to_fyt_2027(edge, skew).number_img;
    CHECK(bw.at<uchar>(6, 6) == 255 && bw.at<uchar>(6, 91) == 255);
    CHECK(bw.at<uchar>(81, 91) == 255 && bw.at<uchar>(81, 6) == 0);
    CHECK(bw.at<uchar>(0, 0) == 255 && bw.at<uchar>(87, 97) == 255);

    const cv::Mat empty, gray(88, 98, CV_8UC1), floating(88, 98, CV_32FC3);
    for (const auto* bad : {&empty, &gray, &floating}) must_reject(panel, bad);
    must_reject({-1, panel.score, panel.q}, &image);
    must_reject({0, panel.score, {}}, &image);
}

int main() {
    check_number_image();
    const cv::Mat frame(60, 80, CV_8UC3, cv::Scalar::all(0));
    const char* numbers[] = {"1", "3", "4", "sentry", "1", "3", "4", "sentry",
                             "base", "outpost", "base", "outpost"};
    const int colors[] = {0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1};
    const rm27::Quad input{0, .875f, {{{14.5f, 11}, {65.5f, 10.5f}, {69, 50}, {10, 53}}}};
    const auto& q = input.q;
    for (int i = 0; i < 12; ++i) {
        const auto a = rm27::to_fyt({i, input.score, q});
        CHECK(a.type == fyt::auto_aim::ArmorType::SMALL);
        CHECK(a.number == numbers[i] && a.confidence == input.score && a.number_img.empty());
        CHECK(a.classfication_result == a.number + ":87.5%");
        check_light(a.left_light, q[0], q[3], colors[i]);
        check_light(a.right_light, q[1], q[2], colors[i]);
        const auto p = a.landmarks();
        CHECK(p.size() == 6 && p[2] == q[0] && p[3] == q[1] && p[5] == q[2] && p[0] == q[3]);
        CHECK(p[1] == a.left_light.center && p[4] == a.right_light.center);
        CHECK(a.center == (p[1] + p[4]) * 0.5f);
        const auto b = rm27::to_fyt_2027(frame, {i, input.score, q});
        CHECK(b.number == a.number && b.type == a.type && b.confidence == a.confidence);
        CHECK(b.left_light.color == a.left_light.color && b.right_light.color == a.right_light.color);
        CHECK(b.landmarks() == p && b.number_img.size() == cv::Size(98, 88));
        CHECK(b.number_img.type() == CV_8UC1 && cv::countNonZero(b.number_img) == 0);
    }
    for (int cls : {-1, 12}) must_reject({cls, input.score, q});
    for (float s : {-0.1f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) must_reject({0, s, q});
    auto invalid = input;
    invalid.q[0].x = std::numeric_limits<float>::infinity();
    must_reject(invalid);
    must_reject({0, .5f, {q[0], q[1], q[2], q[0]}});  // coincident
    must_reject({0, .5f, {q[0], q[3], q[2], q[1]}});  // reversed
    must_reject({0, .5f, {q[0], q[1], q[3], q[2]}});  // crossing
    must_reject({0, .5f, {q[0], q[1], {18, 15}, q[3]}});  // concave
    must_reject({0, .5f, {{{0, 0}, {2, 0}, {2, 2}, {0, 2}}}});  // area <= 4
    std::cout << "FYT verified 12 classes, RM27 binary patches, landmarks, lights and invalid inputs\n";
}
