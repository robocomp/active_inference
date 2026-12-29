#pragma once
#include "shadow_engine.h"

namespace rc::shadow {
using Vec = Eigen::Vector3f;
struct Capsule {
    Vec a,b;
    float radius;
    float hit(const Vec &ray) const;
};
struct Volume {
    std::vector<Capsule> parts;
    Volume(const Pose &p,float scale);
    float first(const Vec &ray) const;
};
struct Candidate {
    float depth,score;
    Pose points;
    Volume volume;
};
std::vector<Candidate> alternatives(const Person &p,const Depth *image,float predicted,float scale);
std::vector<int> selectScene(const std::vector<std::vector<Candidate>> &options);
struct Correction { float shift{}; int support{},blocked{}; };
std::vector<Correction> refine(std::vector<Pose> &poses,const std::vector<float> &scales,const Depth &d);
float median(std::vector<float> v);
}
