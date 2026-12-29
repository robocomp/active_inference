#pragma once
#include <memory>
#include <string>
namespace rc {
class HumanFitter;
class PostureShadow {
public:
    explicit PostureShadow(const std::string &path);
    ~PostureShadow();
    void step(const HumanFitter &, unsigned long long stamp, float threshold);
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
