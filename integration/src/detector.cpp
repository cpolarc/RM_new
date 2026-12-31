#include "rm27/detector.hpp"

#include <nlohmann/json.hpp>
#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/geometry/2d.hpp>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace rm27 {
namespace {
constexpr int width = 1920, height = 1080;
constexpr std::array<int64_t, 4> input_shape{1, height, width, 3};
constexpr std::array<int64_t, 3> output_shape{1, 8, 20};
constexpr const char* input_name = "bgr";
constexpr const char* output_name = "armor";
constexpr float score_floor = .002f;

void enable_cuda(Ort::SessionOptions& options) {
    const auto providers = Ort::GetAvailableProviders();
    if (std::find(providers.begin(), providers.end(), "CUDAExecutionProvider") == providers.end())
        throw std::runtime_error("CUDAExecutionProvider unavailable");

    const auto& api = Ort::GetApi();
    OrtCUDAProviderOptionsV2* raw = nullptr;
    Ort::ThrowOnError(api.CreateCUDAProviderOptions(&raw));
    std::unique_ptr<OrtCUDAProviderOptionsV2, decltype(api.ReleaseCUDAProviderOptions)>
        cuda(raw, api.ReleaseCUDAProviderOptions);
    const char* keys[] = {"use_tf32", "cudnn_conv_algo_search"};
    const char* values[] = {"0", "HEURISTIC"};
    Ort::ThrowOnError(api.UpdateCUDAProviderOptions(cuda.get(), keys, values, 2));
    options.AppendExecutionProvider_CUDA_V2(*cuda);
}

template <size_t N>
bool matches(const Ort::TypeInfo& info, ONNXTensorElementDataType type,
             const std::array<int64_t, N>& shape) {
    if (info.GetONNXType() != ONNX_TYPE_TENSOR) return false;
    const auto tensor = info.GetTensorTypeAndShapeInfo();
    return tensor.GetElementType() == type &&
           tensor.GetShape() == std::vector<int64_t>(shape.begin(), shape.end());
}

void validate(const Ort::Session& session) {
    Ort::AllocatorWithDefaultOptions allocator;
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 1 ||
        std::string_view(session.GetInputNameAllocated(0, allocator).get()) != input_name ||
        std::string_view(session.GetOutputNameAllocated(0, allocator).get()) != output_name ||
        !matches(session.GetInputTypeInfo(0), ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, input_shape) ||
        !matches(session.GetOutputTypeInfo(0), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, output_shape))
        throw std::invalid_argument("Expected bgr uint8[1,1080,1920,3] and armor float[1,8,20]");

    const auto metadata = session.GetModelMetadata();
    const auto field = [&](const char* key) {
        const auto value = metadata.LookupCustomMetadataMapAllocated(key, allocator);
        if (!value) throw std::invalid_argument(std::string("Missing model metadata: ") + key);
        return std::string(value.get());
    };
    const auto number = [&](const char* key) {
        std::istringstream stream(field(key));
        stream.imbue(std::locale::classic());
        double value;
        if (!(stream >> value) || !stream.eof() || !std::isfinite(value))
            throw std::invalid_argument(std::string("Invalid model metadata: ") + key);
        return value;
    };
    if (nlohmann::json::parse(field("names"), nullptr, false) != nlohmann::json(kNames) ||
        field("order") != "TL TR BR BL")
        throw std::invalid_argument("Unexpected Armor class names or corner order");
    const double detector_width = number("detector_width"), threshold = number("threshold");
    if (detector_width <= 0 || detector_width != std::floor(detector_width) ||
        number("score_floor") != .002 || threshold < .002 || threshold > 1)
        throw std::invalid_argument("Invalid Armor detector width or thresholds");
}

}  // namespace

bool valid_quad(const Quad& panel) {
    if (panel.cls < 0 || panel.cls >= static_cast<int>(kNames.size()) ||
        !(panel.score >= 0 && panel.score <= 1)) return false;
    const auto& q = panel.q;
    for (const auto& p : q)
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) return false;
    const auto& [a, b, c, d] = q;
    const cv::Mat poly(q);
    return cv::isContourConvex(poly) && cv::contourArea(poly, true) > 4. &&
           a.x < b.x && d.x < c.x && a.y < d.y && b.y < c.y;
}

struct Detector::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "rm27"};
    Ort::Session session{nullptr};
    Ort::MemoryInfo cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    Impl(const std::string& model, int threads, bool cuda) {
        if (threads <= 0) throw std::invalid_argument("Expected positive thread count");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(threads);
        options.SetInterOpNumThreads(1);
        if (cuda) enable_cuda(options);
        session = Ort::Session(env, model.c_str(), options);
        validate(session);
    }
};

Detector::Detector(const std::string& model, int threads, bool cuda)
    : impl_(std::make_shared<Impl>(model, threads, cuda)) {}

std::vector<Quad> Detector::detect(const cv::Mat& bgr, float conf) const {
    if (bgr.empty() || bgr.dims != 2 || bgr.type() != CV_8UC3)
        throw std::invalid_argument("Expected a non-empty CV_8UC3 BGR image");
    if (!(conf >= score_floor && conf <= 1.f))
        throw std::invalid_argument("Threshold must be within 0.002..1");

    const int w = bgr.cols, h = bgr.rows;
    const double scale = std::min(double(width) / w, double(height) / h);
    // Match Python round() at half-integers, including odd source dimensions.
    const int rw = std::max(1, int(std::nearbyint(w * scale)));
    const int rh = std::max(1, int(std::nearbyint(h * scale)));
    const int x = (width - rw) / 2, y = (height - rh) / 2;
    cv::Mat input;
    if (w == width && h == height) {
        input = bgr.isContinuous() ? bgr : bgr.clone();
    } else {
        input = cv::Mat(height, width, CV_8UC3, cv::Scalar::all(114));
        cv::Mat region = input(cv::Rect(x, y, rw, rh));
        cv::resize(bgr, region, region.size(), 0, 0, scale <= 1 ? cv::INTER_AREA : cv::INTER_LINEAR);
    }

    std::array<float, output_shape[1] * output_shape[2]> raw{};
    auto in = Ort::Value::CreateTensor<uint8_t>(impl_->cpu, input.data, input.total() * input.elemSize(),
                                                input_shape.data(), input_shape.size());
    auto out = Ort::Value::CreateTensor<float>(impl_->cpu, raw.data(), raw.size(),
                                              output_shape.data(), output_shape.size());
    // https://onnxruntime.ai/docs/api/c/struct_ort_1_1_session.html
    impl_->session.Run(Ort::RunOptions{nullptr}, &input_name, &in, 1, &output_name, &out, 1);
    if (!std::all_of(raw.begin(), raw.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("Non-finite Armor output");

    const double gx = double(rw) / w, gy = double(rh) / h;
    std::vector<Quad> boxes;
    for (size_t i = 0; i < raw.size(); i += output_shape[2]) {
        const float* row = raw.data() + i;
        const float* best = std::max_element(row + 8, row + output_shape[2]);
        if (*best < conf) continue;
        Quad box{int(best - (row + 8)), *best, {}};
        for (size_t j = 0; j < box.q.size(); ++j) {
            box.q[j].x = float(std::clamp((row[2*j] + .5 - x) / gx - .5, 0., w - 1.));
            box.q[j].y = float(std::clamp((row[2*j + 1] + .5 - y) / gy - .5, 0., h - 1.));
        }
        if (valid_quad(box)) boxes.push_back(box);
    }
    std::stable_sort(boxes.begin(), boxes.end(),
                     [](const Quad& a, const Quad& b) { return a.score > b.score; });
    return boxes;
}
}  // namespace rm27
