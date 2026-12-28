#pragma once
#include "vfe_inference.h"
#include <QJsonObject>
#include <QJsonArray>
#include <deque>
#include <map>
#include <memory>
#include <vector>
namespace rc::shadow {
using Pose = human::KpArray;
using Confidence = std::array<float,18>;
struct Depth {
    int w{},h{};
    float fx{},fy{};
    qint64 stamp{};
    std::vector<float> z;
    bool valid() const;
    float at(int x,int y) const;
    Eigen::Vector3f ray(int x,int y) const;
};
struct Person {
    QString node;
    int tracker{};
    Pose camera, baseline;
    Confidence confidence{};
    std::vector<float> descriptor;
    bool transformed=false;
};
struct Frame {
    qint64 stamp{};
    int id{};
    Eigen::Isometry3f room=Eigen::Isometry3f::Identity();
    std::shared_ptr<const Depth> depth;
    std::vector<Person> people;
};
class Engine {
public:
    explicit Engine(const human::InferenceConfig &cfg);
    ~Engine();
    QJsonArray push(Frame frame,const QJsonArray &priors={});
    QJsonArray flush(qint64 stamp);
private:
    struct Track;
    struct Pending;
    human::InferenceConfig config;
    std::map<QString,std::unique_ptr<Track>> tracks;
    std::deque<std::unique_ptr<Pending>> queue;
    qint64 last=0;
    QJsonArray resolve(qint64 stamp,bool force);
};
}
