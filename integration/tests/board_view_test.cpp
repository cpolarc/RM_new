#include "../src/board_view.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (0)

using Corners = std::array<cv::Point2f, 4>;

static double error(const nlohmann::json& point, double x, double y) {
    CHECK(point.is_array() && point.size() == 2);
    return std::hypot(point.at(0).get<double>() - x, point.at(1).get<double>() - y);
}

static void must_reject(const Corners& q, double focal) {
    try { rm27::board_view(q, focal); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Invalid board-view input accepted");
}

int main() try {
    // Independent pinhole projection, t=(.24,-.18,1.6) m, Rz(17) Ry(-26) Rx(13) degrees.
    Corners q{{{1133.502887f, 348.517185f}, {1198.240632f, 375.077334f},
               {1168.803127f, 440.671113f}, {1103.978250f, 416.263965f}}};
    const auto view = rm27::board_view(q, 1280);
    CHECK(std::abs(view.at("range_m").get<double>() - std::sqrt(2.65)) < 1.e-5);
    CHECK(std::abs(view.at("yaw_deg").get<double>() + 26) < .001);
    CHECK(std::abs(view.at("pitch_deg").get<double>() - 13) < .001);
    CHECK(std::abs(view.at("roll_deg").get<double>() - 17) < .001);
    CHECK(view.at("mean_error_px").get<double>() < .001);
    CHECK(std::abs(view.at("gap_px").get<double>() - 1.20765) < .001);
    const auto& axes = view.at("axes");
    CHECK(axes.size() == 4);
    CHECK(error(axes[0], 1151.5, 395.5) < .001);
    CHECK(error(axes[1], 1174.137164, 404.400652) < .001);
    CHECK(error(axes[2], 1139.759547, 422.039690) < .001);
    CHECK(error(axes[3], 1165.427546, 402.594457) < .001);

    q[1].x += .8f;
    const auto noisy = rm27::board_view(q, 1280);
    const auto& points = noisy.at("reprojected");
    CHECK(points.size() == 4);
    double sum = 0;
    for (size_t i = 0; i < q.size(); ++i) sum += error(points[i], q[i].x, q[i].y);
    CHECK(sum > .01 && std::abs(noisy.at("mean_error_px").get<double>() - sum / 4) < 1.e-6);
    CHECK(noisy.at("gap_px").get<double>() >= 0);

    // At normal incidence a 102 x 90 pixel projection has two equally good solutions.
    const Corners front{{{908.5f,494.5f}, {1010.5f,494.5f}, {1010.5f,584.5f}, {908.5f,584.5f}}};
    for (double f : {1000., 1500.}) {
        const auto frontal = rm27::board_view(front, f);
        CHECK(std::abs(frontal.at("range_m").get<double>() - f / 1000.) < 1.e-5);
        CHECK(std::abs(frontal.at("gap_px").get<double>()) < .001);
    }

    for (double f : {-1., 0., std::numeric_limits<double>::quiet_NaN(),
                     std::numeric_limits<double>::infinity()}) must_reject(q, f);
    CHECK(rm27::board_view({}, 1280).is_null());
    q[0].x = std::numeric_limits<float>::infinity();
    must_reject(q, 1280);
    std::cout << "FYT board view verified on asymmetric synthetic projection and invalid inputs\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
