#pragma once

#include "rm27/tdt.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace rm27 {

// Offline RM2027 counterpart to T-DT detect.cpp:245-281 (0bc3e37). Both inputs
// already use full-image pixels. Keep all detections, including unassigned ones,
// and use the RM2027 class separately from the upstream single-class Box.
inline std::vector<int> associate_2027(const std::vector<std::array<float, 4>>& cars,
                                      const std::vector<Quad>& panels) {
    if (cars.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Too many vehicles for integer indices");
    for (const auto& car : cars) {
        const auto [l, t, r, b] = car;
        if (!std::isfinite(l) || !std::isfinite(t) || !std::isfinite(r) ||
            !std::isfinite(b) || l >= r || t >= b)
            throw std::invalid_argument("Invalid vehicle xyxy box");
    }

    // Offline heuristics relative to the panel's axis-aligned bounding box.
    constexpr double min_side_ratio = 1.25, min_area_ratio = 4.0, min_coverage = .80;
    std::vector<int> owner(panels.size(), -1);
    for (std::size_t i = 0; i < panels.size(); ++i) {
        const auto& panel = panels[i];
        const auto box = to_tdt(panel);  // Also validates the 12-way class and geometry.
        if (panel.cls >= 8) continue;    // Bases and outposts are independent.

        double cx = 0, cy = 0;
        for (const auto& point : panel.q) {
            cx += point.x * .25;
            cy += point.y * .25;
        }
        const double width = double(box.right) - box.left;
        const double height = double(box.bottom) - box.top;
        const double area = width * height;
        double best_area = std::numeric_limits<double>::infinity();
        for (std::size_t j = 0; j < cars.size(); ++j) {
            const auto [l, t, r, b] = cars[j];
            if (cx < l || cx >= r || cy < t || cy >= b) continue;
            const double w = double(r) - l, h = double(b) - t;
            const double car_area = w * h;
            // Smallest qualifying vehicle wins. Keep the first on equal areas.
            if (car_area >= best_area || w < min_side_ratio * width ||
                h < min_side_ratio * height || car_area < min_area_ratio * area) continue;
            const double dx = double(std::min(r, box.right)) - std::max(l, box.left);
            const double dy = double(std::min(b, box.bottom)) - std::max(t, box.top);
            if (dx * dy < min_coverage * area) continue;
            owner[i] = static_cast<int>(j);
            best_area = car_area;
        }
    }
    return owner;
}

}  // namespace rm27
