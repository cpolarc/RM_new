#include "rm27/recheck.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using rm27::Quad;
#define VERIFY(x) if (!(x)) throw std::runtime_error(#x)

int main() try {
    const Quad first{8,.41f,{{{12,22},{26,20},{29,53},{14,54}}}};
    const Quad close{3,.64f,{{{12,22},{26,20},{29,52},{14,54}}}};
    VERIFY(rm27::accept_class_review(first,close));
    for (int id: {1,3,8,9}) {
        auto other=close;
        other.cls=id;
        VERIFY(rm27::accept_class_review(first,other)==(id!=8));
    }
    auto far=close;
    for(auto& p:far.q)p.x+=6.f;
    VERIFY(!rm27::accept_class_review(first,far));
    for(auto score:{.17f,.45f,.49f}) {
        auto low=close;low.score=score;
        VERIFY(!rm27::accept_class_review(first,low));
    }
    auto blue=close;blue.cls=7;
    VERIFY(!rm27::accept_class_review(first,blue));
    auto certain=first; certain.score=.65f;
    auto high=close;high.score=.99f;
    VERIFY(!rm27::accept_class_review(certain,high));
    auto tiny_gain=first; tiny_gain.score=.59f;
    VERIFY(!rm27::accept_class_review(tiny_gain,close));
    const auto region=rm27::review_region(first);
    VERIFY(region==cv::Rect(0,0,960,540));
    Quad right=first;
    for (auto& p:right.q) { p.x+=1870; p.y+=1000; }
    VERIFY(rm27::review_region(right)==cv::Rect(960,540,960,540));
    std::cout<<"RM27 local review checked\n";
    return 0;
} catch(std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
