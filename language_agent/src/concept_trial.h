#pragma once
// A new concept on trial: its record on disk (written by tools/class_gen/install_concept.py, ended by conclude_concept.py) and what the
// robot has seen of its object so far. Pure (std + Eigen + Qt Core JSON).
#include "../../common/ai_belief/viewpoint.h"

#include <QJsonDocument>
#include <QJsonObject>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numbers>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace rc::chat
{
struct TrialRecord { std::string state, cls, label, agent, run_dir, shape, error_ratio, size_note;
                     std::string give{}, back{}; };   // the two claims of a concept made for an object held as another class (handover.json). shape: "box" = one solid box. error_ratio:
// the synthetic test's worst size error in units of the error the engine claimed ("1.36"; "" = not recorded). size_note: the card reviewer's
// doubt about the typical size the card starts from ("" = none)

[[nodiscard]] inline std::optional<TrialRecord> read_trial(const std::filesystem::path& run_dir)
{
    std::ifstream f(run_dir / "trial.json", std::ios::binary);
    if (not f) return std::nullopt;
    const std::string s{std::istreambuf_iterator<char>(f), {}};
    const auto o = QJsonDocument::fromJson(QByteArray::fromStdString(s)).object();
    const auto get = [&](const char* k) { return o.value(QLatin1String(k)).toString().toStdString(); };
    TrialRecord r{get("state"), get("class"), get("label"), get("agent"), run_dir.string(), get("shape"), get("error_ratio"), get("size_note")};
    if (std::ifstream h(run_dir / "handover.json", std::ios::binary); h)
    {
        const std::string t{std::istreambuf_iterator<char>(h), {}};
        const auto j = QJsonDocument::fromJson(QByteArray::fromStdString(t)).object();
        r.give = j.value(QLatin1String("give")).toString().toStdString();
        r.back = j.value(QLatin1String("back")).toString().toStdString();
    }
    if (r.state.empty() or r.cls.empty() or r.label.empty() or r.agent.empty()) return std::nullopt;
    return r;
}
/// Every readable record, oldest first (the run folders start with their date and time).
[[nodiscard]] inline std::vector<TrialRecord> read_trials(const std::filesystem::path& runs_dir)
{
    std::vector<TrialRecord> out;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(runs_dir, ec))
        if (auto r = read_trial(e.path()); r.has_value()) out.push_back(std::move(*r));
    std::ranges::sort(out, {}, &TrialRecord::run_dir);
    return out;
}
/// The open trial, the newest if several.
[[nodiscard]] inline std::optional<TrialRecord> find_trial(const std::filesystem::path& runs_dir)
{
    std::optional<TrialRecord> t;
    for (auto& r : read_trials(runs_dir)) if (r.state == "trial") t = std::move(r);
    return t;
}
[[nodiscard]] inline std::set<std::string> rejected_labels(const std::filesystem::path& runs_dir)
{
    std::set<std::string> s;
    for (const auto& r : read_trials(runs_dir))
        if (r.state == "rejected") s.insert(r.label); else s.erase(r.label);   // the newest verdict on a label counts
    return s;
}

struct SizeSeen { float w = 0, d = 0, h = 0; };
/// The standpoints the object has been seen from, and the size held from each. Two camera positions are different standpoints when the
/// engine's own correlation between their views is below 1/e: the camera has moved by the object's angular half-width, or by its range.
/// Net displacement, so the pose jitter of a parked robot never adds one.
class TrialViews
{
public:
    void look(const Eigen::Vector2f& cam, const Eigen::Vector2f& object, const SizeSeen& s)
    {
        float best = -1.f;
        View* same = nullptr;
        for (auto& v : views_)
            if (const float r = rho(v.cam, cam, object, std::max(s.w, s.d)); r > best) { best = r; same = &v; }
        if (same == nullptr or best < 1.f / std::numbers::e_v<float>) views_.push_back({cam, s});
        else same->size = s;   // the latest estimate from that standpoint
    }
    [[nodiscard]] int count() const { return static_cast<int>(views_.size()); }
    /// Standard deviation of the larger footprint side over the standpoints; 0 with one.
    [[nodiscard]] float size_sd() const
    {
        if (views_.size() < 2) return 0.f;
        double m = 0, q = 0;
        for (const auto& v : views_) { const double x = std::max(v.size.w, v.size.d); m += x; q += x * x; }
        m /= double(views_.size());
        return float(std::sqrt(std::max(0.0, q / double(views_.size()) - m * m)));
    }
    void clear() { views_.clear(); }

private:
    struct View { Eigen::Vector2f cam; SizeSeen size; };
    static float rho(const Eigen::Vector2f& a, const Eigen::Vector2f& b, const Eigen::Vector2f& obj, float width)
    {
        const Eigen::Vector2f ra = a - obj, rb = b - obj;
        const float za = ra.norm(), zb = rb.norm();
        if (not (za > 0.f and zb > 0.f and width > 0.f)) return 1.f;   // at the centre there is no bearing
        rc::ai::view::ViewpointPath p;
        p.dphi_rad = std::abs(std::atan2(ra.x() * rb.y() - ra.y() * rb.x(), ra.dot(rb)));
        p.dz_m = std::abs(za - zb);
        return rc::ai::view::rho_camera(p, zb, width);
    }
    std::vector<View> views_;
};

/// The latest reading of the trial.
struct TrialFacts
{
    bool covers = false, dissolved = false, agent_alive = false;
    int views = 0;
    SizeSeen size;
    float size_sd = 0.f;
    bool moving = false;     // an order is being carried out: the view is changing, and the person is looking at something else
    int times_started = 0;   // graph nodes of the class seen there: more than one = it was lost and started again (its name may repeat)
};
}   // namespace rc::chat
