#include "rm27/tdt_group.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using Car = std::array<float, 4>;
using rm27::associate_2027;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename F>
void must_reject(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid association input accepted");
}

rm27::Quad plate(int cls, float x = 100.f) {
    return {cls, .9f, {{{x, 80}, {x + 20, 80}, {x + 20, 90}, {x, 90}}}};
}
}  // namespace

int main() {
    const Car large{0, 0, 350, 180}, first{80, 60, 140, 120}, second{190, 60, 250, 120};
    const auto panel = plate(0);
    check(associate_2027({large}, {}).empty(), "empty panel list");
    check(associate_2027({}, {panel, plate(8)}) == std::vector<int>{-1, -1}, "empty car list");
    const std::vector<rm27::Quad> panels{panel, plate(1, 113), plate(6, 215), plate(4, 410)};
    check(associate_2027({large, first, second, first}, panels) == std::vector<int>{1, 1, 2, -1},
          "one owner per panel, smallest eligible car, equal-area tie, unassigned retained");
    check(associate_2027({first, large}, {panel})[0] == 0, "later large car replaced a better match");
    for (int cls = 0; cls < 12; ++cls) {
        const auto q = plate(cls);
        check(associate_2027({first}, {q})[0] == (cls < 8 ? 0 : -1), "vehicle and fixed classes");
        check(rm27::to_tdt(q).class_label == 0 && q.cls == cls, "changed class namespace");
    }

    // 20 x 10 panel. Require at least 4x its area and 1.25x in each dimension.
    check(associate_2027({{90, 75, 130, 95}}, {panel})[0] == 0, "exact area threshold");
    check(associate_2027({{90, 75, 129, 95}}, {panel})[0] == -1, "panel-sized candidate");
    check(associate_2027({{98, 10, 122, 150}}, {panel})[0] == -1, "narrow candidate");
    check(associate_2027({{70, 79, 160, 91}}, {panel})[0] == -1, "short candidate");
    check(associate_2027({{104, 60, 154, 105}}, {panel})[0] == 0, "exact 80 percent coverage");
    check(associate_2027({{105, 60, 155, 105}, large}, {panel})[0] == 1, "inadequate overlap");
    check(associate_2027({{103, 81, 155, 126}}, {panel})[0] == -1, "two-axis coverage");
    check(associate_2027({{111, 10, 171, 120}}, {panel})[0] == -1, "outside center");
    const rm27::Quad skew{7, .8f, {{{103, 80}, {120, 82}, {117, 90}, {100, 88}}}};
    check(associate_2027({{104, 60, 154, 105}}, {skew})[0] == 0, "skewed global pixel bounds");

    const float nan = std::numeric_limits<float>::quiet_NaN();
    must_reject([&] { associate_2027({{0, 0, nan, 200}}, {panel}); });
    must_reject([&] { associate_2027({{90, 60, 90, 100}}, {}); });
    must_reject([&] { associate_2027({{90, 100, 120, 80}}, {panel}); });
    must_reject([&] { associate_2027({}, {plate(12)}); });
    must_reject([&] { associate_2027({large}, {plate(1, nan)}); });
    std::cout << "T-DT offline association checks passed\n";
}
