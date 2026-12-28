#pragma once
#include <memory>
namespace rc {
class HumanFitter;
class ShadowWorker {
public:
    explicit ShadowWorker(const HumanFitter &fitter);
    ~ShadowWorker();
    void step(const HumanFitter &fitter, unsigned long long stamp);
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
