#pragma once
#include "recognition.h"
#include <QJsonObject>
#include <vector>

namespace rc::human {
class PostureRules {
public:
    using Confidence = std::optional<std::array<float,NUM_KP>>;
    struct State {
        double last = -1;
        Eigen::Vector3f hip = Eigen::Vector3f::Zero();
        std::vector<float> scores;
        std::vector<double> since;
        int generation = 0;
    };
    // Invalid replacements leave the active repertoire and temporal beliefs intact.
    bool load(const QByteArray &json, QString &error);
    QJsonObject update(State &state, double seconds, const KpArray &pose,
                       const Confidence &confidence, float threshold, const QString &target = {}) const;
    bool contains(const QString &target) const;
private:
    struct Term { int index; float mean, sigma; };
    struct Rule {
        QString name, parent;
        int hold = 0;
        std::vector<Term> terms;
    };
    std::vector<Rule> classes, tags;
    QByteArray active;
    int generation = 0;
};
}
