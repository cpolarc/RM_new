#include "rm27/tdt.hpp"
#include "rm27/fyt.hpp"

#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <stdexcept>

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

template <typename F> void must_reject(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid_argument");
}

int main(int argc, char** argv) {
    CHECK(argc >= 2);
    rm27::Quad q{0, .85f, {{{17.5f,12.5f},{39.f,14.25f},{38.f,33.25f},{14.f,31.f}}}};
    for (int i=0; i<12; ++i) {
        q.cls = i;
        auto box = rm27::to_tdt(q);
        CHECK(box.left==14 && box.top==12.5f && box.right==39 && box.bottom==33.25f);
        CHECK(box.confidence==q.score && !box.seg && box.class_label==0);
        CHECK(box.points.size()==8);
        for (size_t k=0; k<4; ++k) {
            CHECK(box.points.at(2*k)==q.q[k].x && box.points.at(2*k+1)==q.q[k].y);
        }
        CHECK(rm27::tdt_color(i) == ((i<4 || i==8 || i==9) ? 2 : 0));
    }
    auto bad = q;
    bad.cls = 12;
    must_reject([&]{ rm27::to_tdt(bad); });
    bad = q;
    bad.score = 1.5f;
    must_reject([&]{ rm27::to_tdt(bad); });
    bad = q;
    std::swap(bad.q[0],bad.q[1]);
    must_reject([&]{ rm27::to_tdt(bad); });
    must_reject([]{ rm27::tdt_color(12); });
    must_reject([]{ rm27::tdt_color(-1); });
    const rm27::Detector detector(argv[1]);
    rm27::TdtDetector engine(detector);
    tdt_radar::Infer<yolo::BoxArray>& api = engine;
    CHECK(api.forwards({}).empty());
    must_reject([&]{ api.forward({}); });
    cv::Mat blank(1080,1920,CV_8UC3,cv::Scalar::all(0));
    tdt_radar::Image empty(blank.data, blank.cols, blank.rows);
    CHECK(api.forward(empty).empty());
    CHECK(rm27::detect_fyt(detector, blank).empty());
    CHECK(api.forwards({empty, empty}).size()==2);
    must_reject([&]{ api.forward(empty,&engine); });
    // Optional real images verify the original batch entry point and the FYT entry separately.
    for (int k=2; k<argc; ++k) {
        const cv::Mat image=cv::imread(argv[k]);
        CHECK(!image.empty() && image.isContinuous());
        const tdt_radar::Image bgr(image.data, image.cols, image.rows);
        const auto batch=api.forwards({empty,bgr});
        const auto armors=rm27::detect_fyt(detector, image);
        const auto detail=engine.detect(image);
        CHECK(batch.size()==2 && batch[0].empty() && !batch[1].empty());
        CHECK(batch[1].size()==armors.size() && armors.size()==detail.predictions.size());
        for (size_t i=0; i<armors.size(); ++i) {
            const auto& box=batch[1].at(i);
            CHECK(box.points==detail.boxes.at(i).points);
            CHECK(box.confidence==armors[i].confidence);
            const auto marks=armors[i].landmarks();
            int order[]={2,3,5,0};
            for (int p=0; p<4; ++p) {
                CHECK(marks.at(order[p])==cv::Point2f(box.points[2*p],box.points[2*p+1]));
            }
        }
    }
    std::cout<<"T-DT and FYT entry points verified on "<<argc-2<<" supplied images\n";
}
