#pragma once

#include "rm27/detector.hpp"
#include <algorithm>
#include <cmath>
#include <optional>

namespace rm27 {
struct LocalReview {
    Quad initial;
    cv::Rect region;
    std::optional<Quad> proposal;
    bool adopted = false;
};

inline cv::Rect review_region(const Quad& panel) {
    cv::Point2f center{};
    for (const auto& point:panel.q) center+=point*.25f;
    return {std::clamp(cvRound(center.x)-480,0,960),
            std::clamp(cvRound(center.y)-270,0,540),960,540};
}

// Test correspondence against the measured corners, not against a class or a car ID.
inline double corner_ratio(const Quad& a, const Quad& b) {
    double delta = 0, horizontal = 0, vertical = 0;
    for (size_t j=0;j<4;++j) {
        delta += cv::norm(a.q[j]-b.q[j]);
        (j%2 ? vertical : horizontal) += cv::norm(a.q[j]-a.q[(j+1)%4]);
    }
    return delta / (2*std::max(.01,std::min(horizontal,vertical)));
}

inline bool accept_class_review(const Quad& initial, const Quad& proposal) {
    const auto red=[](int n){ return n<4 || n==8 || n==9; };
    return initial.score<.65f && proposal.score>=.50f &&
           proposal.score-initial.score>=.10f &&
           initial.cls!=proposal.cls && red(initial.cls)==red(proposal.cls) &&
           corner_ratio(initial,proposal)<=.16;
}

// Class-only second read. Never invent a new panel, remove one, or move corners.
template<class Inference>
inline std::vector<std::optional<LocalReview>> recheck_2027(
        const cv::Mat& image, std::vector<Quad>& panels, Inference infer) {
    std::vector<std::optional<LocalReview>> decisions(panels.size());
    if (image.size()!=cv::Size(1920,1080)) return decisions;
    for (size_t i=0;i<panels.size();++i) {
        auto& obs=panels[i];
        if (obs.score>=.65f) continue;
        auto& trial=decisions[i].emplace(LocalReview{obs,review_region(obs),std::nullopt,false});
        double best=.16;
        for (auto candidate:infer(image(trial.region))) {
            for (auto& p:candidate.q) {
                p.x+=trial.region.x;
                p.y+=trial.region.y;
            }
            const double delta=corner_ratio(obs,candidate);
            if (delta<=best) { trial.proposal=candidate; best=delta; }
        }
        if (trial.proposal && accept_class_review(obs,*trial.proposal)) {
            obs.cls=trial.proposal->cls;
            obs.score=trial.proposal->score;
            trial.adopted=true;
        }
    }
    return decisions;
}
} // namespace rm27
