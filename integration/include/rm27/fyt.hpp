#pragma once

#include "rm27/detector.hpp"

#if CV_VERSION_MAJOR >= 5
#include <opencv2/geometry.hpp>  // FYT calls minAreaRect in its inline Light constructor.
#endif
#include <opencv2/imgproc.hpp>
#include <armor_detector/types.hpp>

#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace rm27 {

// https://github.com/CSU-FYT-Vision/FYT2024_vision/blob/dae7547a37eaa9f51a663f277bbc6d0668b3c074/rm_auto_aim/armor_detector/include/armor_detector/types.hpp#L58-L158
// FYT landmarks()[1] and [4] are derived image midpoints. Use only the four
// measured corners in Quad::q for geometry, never these two extra points.
inline fyt::auto_aim::Armor to_fyt(const Quad& input) {
    if (!valid_quad(input)) throw std::invalid_argument("Invalid FYT quadrilateral");
    const auto& q = input.q;
    const std::string_view name{kNames[input.cls]};
    const bool red = name.substr(0, 4) == "red_";
    const auto light = [red](cv::Point2f top, cv::Point2f bottom) {
        fyt::auto_aim::Light l{};
        l.color = red ? fyt::EnemyColor::RED : fyt::EnemyColor::BLUE;
        l.top = top;
        l.bottom = bottom;
        l.cv::RotatedRect::center = l.center = (top + bottom) * 0.5f;
        const auto delta = top - bottom;
        l.length = cv::norm(delta);
        l.axis = delta / l.length;
        l.width = 0;  // Centerline only. The detector does not measure strip width.
        l.size = cv::Size2f(0, static_cast<float>(l.length));
        l.angle = static_cast<float>(std::atan2(delta.x, -delta.y) * 180.0 / CV_PI);
        l.tilt_angle = std::abs(l.angle);
        return l;
    };
    fyt::auto_aim::Armor armor(light(q[0], q[3]), light(q[1], q[2]));
    armor.type = fyt::auto_aim::ArmorType::SMALL;  // RM27 shape compatibility only.
    armor.confidence = input.score;
    armor.number = name.substr(red ? 4 : 5);
    if (armor.number == "7") armor.number = "sentry";
    std::ostringstream label;
    label.imbue(std::locale::classic());
    label << armor.number << ':' << std::fixed << std::setprecision(1) << input.score * 100.0 << '%';
    armor.classfication_result = label.str();
    return armor;
}

// Replace FYT's legacy two-strip crop without reclassifying or filtering the new panels.
// https://github.com/CSU-FYT-Vision/FYT2024_vision/blob/dae7547a37eaa9f51a663f277bbc6d0668b3c074/rm_auto_aim/armor_detector/src/number_classifier.cpp#L56-L95
inline fyt::auto_aim::Armor to_fyt_2027(const cv::Mat& bgr, const Quad& input) {
    if (bgr.empty() || bgr.dims != 2 || bgr.type() != CV_8UC3)
        throw std::invalid_argument("Expected a non-empty CV_8UC3 BGR image");
    auto armor = to_fyt(input);
    // Match patch_views in hud.py. The 17 by 15 LED spans are image geometry,
    // independent of the housing and detection-zone dimensions in Fig. 3-16.
    const cv::Point2f dst[] = {{6, 6}, {91, 6}, {91, 81}, {6, 81}};
    const auto transform = cv::getPerspectiveTransform(input.q.data(), dst);
    cv::Mat patch;
    cv::warpPerspective(bgr, patch, transform, {98, 88}, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    cv::cvtColor(patch, armor.number_img, cv::COLOR_BGR2GRAY);
    cv::threshold(armor.number_img, armor.number_img, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    return armor;
}

inline std::vector<fyt::auto_aim::Armor> detect_fyt(const Detector& detector, const cv::Mat& bgr,
                                                    float conf = 0.25f) {
    const auto quads = detector.detect(bgr, conf);
    std::vector<fyt::auto_aim::Armor> armors;
    armors.reserve(quads.size());
    for (const auto& quad : quads) armors.push_back(to_fyt(quad));
    return armors;
}

}  // namespace rm27
