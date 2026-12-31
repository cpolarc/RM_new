// Minimal C ABI for Python replay. C++ users call the two typed adapters directly.
#include "rm27/tdt.hpp"
#include "rm27/tdt_group.hpp"
#include "rm27/recheck.hpp"
#include "rm27/fyt.hpp"
#include "board_view.hpp"
#include <nlohmann/json.hpp>
#include <chrono>
#include <cstdio>
#include <limits>

namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
thread_local char message[1024]{};
thread_local std::string result;

template <typename F>
auto checked(F operation) noexcept -> decltype(operation()) {
    try {
        return operation();
    } catch (const std::exception& ex) {
        std::snprintf(message, sizeof message, "%s", ex.what());
    } catch (...) {
        std::snprintf(message, sizeof message, "unknown native error");
    }
    return nullptr;
}

template <typename Points>
Json coords(const Points& points) {
    auto out = Json::array();
    for (const auto& p : points) out.push_back({p.x, p.y});
    return out;
}

Json describe(const rm27::TdtFrame& frame, const std::vector<fyt::auto_aim::Armor>& armors) {
    auto predictions = Json::array(), tdt = Json::array(), fyt_rows = Json::array();
    for (size_t i = 0; i < frame.predictions.size(); ++i) {
        const auto& q = frame.predictions[i];
        const auto& box = frame.boxes.at(i);
        const auto& armor = armors.at(i);
        predictions.push_back({{"cls", q.cls}, {"score", q.score}, {"q", coords(q.q)}});
        auto points = Json::array();
        for (size_t j = 0; j < 8; j += 2)
            points.push_back({box.points.at(j), box.points.at(j+1)});
        tdt.push_back({{"box", {box.left, box.top, box.right, box.bottom}},
                       {"points", std::move(points)}, {"confidence", box.confidence},
                       {"class_label", box.class_label}, {"color", rm27::tdt_color(q.cls)},
                       {"cls", q.cls}});
        fyt_rows.push_back({{"number", armor.number}, {"type", armorTypeToString(armor.type)},
                            {"color", static_cast<int>(armor.left_light.color)},
                            {"confidence", armor.confidence}, {"landmarks", coords(armor.landmarks())}});
    }
    return {{"predictions", std::move(predictions)}, {"tdt", std::move(tdt)},
            {"fyt", std::move(fyt_rows)}};
}
}  // namespace

extern "C" {
const char* rm27_error() noexcept { return message; }

rm27::TdtDetector* rm27_open(const char* model, int threads, int cuda) noexcept {
    return checked([&] {
        if (!model) throw std::invalid_argument("missing model");
        return new rm27::TdtDetector(rm27::Detector(model, threads, cuda != 0));
    });
}

void rm27_close(rm27::TdtDetector* instance) noexcept { delete instance; }

const char* rm27_panel_options(const float* xy, double focal, double pitch_m, int alternate) noexcept {
    return checked([&] {
        if (!xy) throw std::invalid_argument("missing panel corners");
        std::array<cv::Point2f,4> corners;
        for (size_t i = 0; i < corners.size(); ++i)
            corners[i] = {xy[2*i], xy[2*i+1]};
        result = rm27::board_view(corners, focal, pitch_m, alternate != 0).dump();
        return result.c_str();
    });
}

const char* rm27_panel_view(const float* xy, double focal) noexcept {
    return rm27_panel_options(xy,focal,.006,0);
}

// Result string is owned by the calling thread until its next invocation.
const char* rm27_observe(const rm27::TdtDetector* instance, const void* bgr, size_t bytes,
                         int width, int height, float threshold,
                         const float* cars, size_t n_cars, int use_2027) noexcept {
    return checked([&] {
        if (!instance || !bgr || width <= 0 || height <= 0 ||
            size_t(width) > std::numeric_limits<size_t>::max() / 3 / height ||
            bytes != size_t(width) * height * 3)
            throw std::invalid_argument("invalid BGR buffer");
        if (n_cars > 12 || (!cars && n_cars))
            throw std::invalid_argument("invalid T-DT vehicle list");
        std::vector<std::array<float,4>> vehicles(n_cars);
        for (size_t i=0; i<n_cars; ++i) {
            std::copy_n(cars+i*4, 4, vehicles[i].begin());
            const auto [l, t, r, b] = vehicles[i];
            if (!(0 <= l && l < r && double(r) <= width && 0 <= t && t < b && double(b) <= height))
                throw std::invalid_argument("invalid T-DT vehicle xyxy box");
        }
        const cv::Mat image(height, width, CV_8UC3, const_cast<void*>(bgr));
        const auto started = Clock::now();
        auto frame = instance->forward_full({bgr, width, height}, threshold);
        std::vector<std::optional<rm27::LocalReview>> reviews;
        if (use_2027) {
            reviews = rm27::recheck_2027(image,frame.predictions,[&](const cv::Mat& roi) {
                return instance->detect(roi,threshold).predictions;
            });
            for (size_t i=0; i<reviews.size(); ++i)
                if (reviews[i] && reviews[i]->adopted) frame.boxes[i]=rm27::to_tdt(frame.predictions[i]);
        }
        std::vector<fyt::auto_aim::Armor> armors;
        armors.reserve(frame.predictions.size());
        for (const auto& q : frame.predictions)
            armors.push_back(use_2027 ? rm27::to_fyt_2027(image,q) : rm27::to_fyt(q));
        const auto owners = use_2027 ? rm27::associate_2027(vehicles,frame.predictions) : std::vector<int>{};
        const double ms = std::chrono::duration<double, std::milli>(Clock::now()-started).count();
        auto doc = describe(frame, armors);
        if (use_2027) {
            // Retain the exact upstream number_img pixels for replay. Four binary pixels per hex digit.
            auto observations = Json::array();
            constexpr char hex[] = "0123456789abcdef";
            for (size_t i=0; i<armors.size(); ++i) {
                const auto& bw = armors[i].number_img;
                std::string data;
                data.reserve(bw.total()/4);
                int value = 0, shift = 0;
                for (int y=0; y<bw.rows; ++y)
                    for (int x=0; x<bw.cols; ++x) {
                        value = (value<<1) | (bw.at<unsigned char>(y,x)>0);
                        if (++shift==4) {
                            data.push_back(hex[value]);
                            value = shift = 0;
                        }
                    }
                Json trial=nullptr;
                if (reviews[i]) {
                    const auto& r=*reviews[i];
                    trial={{"initial_cls",r.initial.cls},{"initial_score",r.initial.score},
                           {"origin",{r.region.x,r.region.y}},{"adopted",r.adopted},{"proposal",nullptr}};
                    if (r.proposal) trial["proposal"]={{"cls",r.proposal->cls},
                        {"score",r.proposal->score},{"q",coords(r.proposal->q)}};
                }
                observations.push_back({{"vehicle_id",owners[i]}, {"binary_hex",std::move(data)},
                                        {"review",std::move(trial)}});
            }
            doc["board_2027"] = std::move(observations);
        }
        doc["inference_ms"] = ms;
        result = doc.dump();
        return result.c_str();
    });
}

const char* rm27_run(const rm27::TdtDetector* instance, const void* bgr, size_t bytes,
                     int width, int height, float threshold) noexcept {
    return rm27_observe(instance,bgr,bytes,width,height,threshold,nullptr,0,0);
}
}
