#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <nlohmann/json.hpp>
#include <rm_utils/math/pnp_solver.hpp>

namespace rm27 {

// Offline 1920x1080 camera. The luminous frame spans 17 by 15 LED pitches.
// Six mm preserves the first replay. The new protocol supplies pitch explicitly.
// FYT IPPE: https://github.com/CSU-FYT-Vision/FYT2024_vision/blob/dae7547a37eaa9f51a663f277bbc6d0668b3c074/rm_utils/include/rm_utils/math/pnp_solver.hpp#L28-L58
inline nlohmann::json board_view(const std::array<cv::Point2f, 4>& q, double focal_px,
                                 double pitch_m=.006, bool include_alternate=false) {
    if (!std::isfinite(focal_px) || focal_px <= 0)
        throw std::invalid_argument("Expected a finite positive focal length in pixels");
    for (const auto& p : q)
        if (!std::isfinite(p.x) || !std::isfinite(p.y))
            throw std::invalid_argument("Expected finite board corners");

    constexpr double cx = 959.5, cy = 539.5, degrees = 180.0 / CV_PI;
    if (!(pitch_m > 0 && pitch_m < .02))
        throw std::invalid_argument("Expected an LED pitch in metres");
    const float w = static_cast<float>(8.5*pitch_m), h = static_cast<float>(7.5*pitch_m);
    constexpr float axis = .036f;
    // TL, TR, BR, BL. Local +X right, +Y down, -Z out of the board.
    const std::array<cv::Point3f, 8> points{{
        {-w,-h,0}, {w,-h,0}, {w,h,0}, {-w,h,0},
        {0,0,0}, {axis,0,0}, {0,axis,0}, {0,0,-axis}}};
    nlohmann::json view = nullptr, alternate = nullptr;
    double best = std::numeric_limits<double>::infinity(), second = best;
    try {
        if (!cv::isContourConvex(q) || cv::contourArea(q, true) <= 0) return nullptr;
        fyt::PnPSolver solver({focal_px, 0, cx, 0, focal_px, cy, 0, 0, 1}, {0, 0, 0, 0, 0});
        solver.setObjectPoints("board", {points.begin(), points.begin() + 4});
        std::vector<cv::Mat> rvecs, tvecs;
        if (!solver.solvePnPGeneric(q, rvecs, tvecs, "board")) return nullptr;

        for (size_t i = 0; i < rvecs.size(); ++i) {
            if (!cv::checkRange(rvecs[i]) || !cv::checkRange(tvecs[i])) continue;
            const cv::Vec3d t = tvecs[i];
            const double range = std::hypot(t[0], t[1], t[2]);
            if (!(t[2] > 0) || !std::isfinite(range)) continue;
            cv::Matx33d r;
            cv::Rodrigues(rvecs[i], r);
            std::array<std::array<double, 2>, 8> pixels;
            double error = 0;
            bool valid = true;
            for (size_t j = 0; j < points.size(); ++j) {
                const auto& p = points[j];
                const auto v = r * cv::Vec3d(p.x, p.y, p.z) + t;
                if (!(v[2] > 0)) { valid = false; break; }
                const double x = cx + focal_px * v[0] / v[2];
                const double y = cy + focal_px * v[1] / v[2];
                if (!std::isfinite(x) || !std::isfinite(y)) { valid = false; break; }
                pixels[j] = {x, y};
                if (j < 4) error += std::hypot(x - q[j].x, y - q[j].y);
            }
            if (!valid || !std::isfinite(error)) continue;
            error /= 4;
            if (error >= second) continue;
            // Board orientation only, R = Rz(roll) Ry(yaw) Rx(pitch).
            const double c = std::hypot(r(0,0), r(1,0));
            const double roll = c > 1.e-9 ? std::atan2(r(1,0), r(0,0)) : 0;
            const double pitch = c > 1.e-9 ? std::atan2(r(2,1), r(2,2)) : std::atan2(-r(1,2), r(1,1));
            nlohmann::json candidate = {{"range_m", range}, {"yaw_deg", degrees * std::atan2(-r(2,0), c)},
                    {"pitch_deg", degrees * pitch}, {"roll_deg", degrees * roll},
                    {"mean_error_px", error}, {"gap_px", nullptr},
                    {"axes", {pixels[4], pixels[5], pixels[6], pixels[7]}},
                    {"reprojected", {pixels[0], pixels[1], pixels[2], pixels[3]}}};
            if (error < best) {
                second = best;
                alternate = std::move(view);
                best = error;
                view = std::move(candidate);
            } else {
                second = error;
                alternate = std::move(candidate);
            }
        }
    } catch (const cv::Exception&) {
        return nullptr;
    }
    if (std::isfinite(second)) view["gap_px"] = second - best;
    if (include_alternate && !view.is_null()) view["alternate"] = std::move(alternate);
    return view;
}

}  // namespace rm27
