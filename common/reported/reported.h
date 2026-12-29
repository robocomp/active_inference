// Reported evidence (pure, stdlib only; shared by LTOM, door_concept and the chat). Spec:
// docs/superpowers/specs/2026-12-08-reported-evidence-design.md §1-§2.
// A person's report ("door_2 is shut", "the chair is gone") is one noisy observation whose strength is the
// speaker's reliability for that family of claims: a Beta count recomputed from dated outcomes, never a bare number.
#pragma once
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace rc::reported
{
// The last seven are ANSWERS to a question the robot asked about one object it holds, with its model drawn on the image (spec
// 2026-12-27-ask-when-unsure-design.md): a family of their own, trusted more and folded by the agent that owns the object.
enum class Predicate { door_open, door_shut, gone, moved, is_a, is_not, exists, not_there, size, pose_ok, pose_off };
enum class Family { door, object, confirmation };
inline constexpr std::array kPredicates{Predicate::door_open, Predicate::door_shut, Predicate::gone, Predicate::moved, Predicate::is_a,
                                        Predicate::is_not, Predicate::exists, Predicate::not_there, Predicate::size, Predicate::pose_ok,
                                        Predicate::pose_off};

inline Family family_of(Predicate p)
{
    switch (p)
    {
        case Predicate::door_open: case Predicate::door_shut: return Family::door;
        case Predicate::gone: case Predicate::moved: return Family::object;
        case Predicate::is_a: case Predicate::is_not: case Predicate::exists: case Predicate::not_there:
        case Predicate::size: case Predicate::pose_ok: case Predicate::pose_off: return Family::confirmation;
    }
    return Family::object;
}

struct Report { Predicate predicate = Predicate::gone; std::string target; };
struct OpenReport { std::uint64_t stamp = 0; Report report; double nats = 0.0; };   // as LTOM publishes it (report_nodes.h)

inline const char* predicate_name(Predicate p)
{
    switch (p)
    {
        case Predicate::door_open: return "door_open";
        case Predicate::door_shut: return "door_shut";
        case Predicate::gone: return "gone";
        case Predicate::moved: return "moved";
        case Predicate::is_a: return "is_a";
        case Predicate::is_not: return "is_not";
        case Predicate::exists: return "exists";
        case Predicate::not_there: return "not_there";
        case Predicate::size: return "size";
        case Predicate::pose_ok: return "pose_ok";
        case Predicate::pose_off: return "pose_off";
    }
    return "gone";
}

// "door_shut|door_2", "gone|mem:41", "is_a|sofa_1#sofa", "exists|sofa_1", "pose_ok|sofa_1", "size|sofa_1#w#0.9#0.05"
inline std::string encode_claim(const Report& r) { return std::string(predicate_name(r.predicate)) + "|" + r.target; }

inline std::optional<Report> decode_claim(std::string_view s)
{
    const auto bar = s.find('|');
    if (bar == std::string_view::npos) return std::nullopt;
    const std::string_view name = s.substr(0, bar), target = s.substr(bar + 1);
    if (target.empty()) return std::nullopt;
    for (const Predicate p : kPredicates)
        if (name == predicate_name(p)) return Report{p, std::string(target)};
    return std::nullopt;
}

// The target of a `size` answer: "about value_m, to the nearest rounding_m" along one side of the object as it was drawn.
struct SizeClaim { std::string object; char dof = 'w'; double value_m = 0.0, rounding_m = 0.0; };   // dof: w, d or h
inline std::string encode_size(const SizeClaim& c)
{
    const auto num = [](double v) { std::array<char, 32> b{}; return std::string(b.data(), std::to_chars(b.data(), b.data() + b.size(), v).ptr); };
    return c.object + "#" + c.dof + "#" + num(c.value_m) + "#" + num(c.rounding_m);
}
inline std::optional<SizeClaim> decode_size(std::string_view s)
{
    std::array<std::string_view, 4> f;
    for (std::size_t k = 0; k < f.size(); ++k)
    {
        const auto at = s.find('#');
        if ((at == std::string_view::npos) != (k + 1 == f.size())) return std::nullopt;   // four fields, no more and no fewer
        f[k] = s.substr(0, at);
        if (at != std::string_view::npos) s.remove_prefix(at + 1);
    }
    const auto num = [](std::string_view t) -> std::optional<double>
    {
        double v = 0.0;
        const auto [end, ec] = std::from_chars(t.data(), t.data() + t.size(), v);
        if (ec != std::errc{} or end != t.data() + t.size() or not std::isfinite(v) or not (v > 0.0)) return std::nullopt;
        return v;
    };
    const auto v = num(f[2]), r = num(f[3]);
    if (f[0].empty() or f[1].size() != 1 or std::string_view("wdh").find(f[1][0]) == std::string_view::npos or not v or not r) return std::nullopt;
    return SizeClaim{std::string(f[0]), f[1][0], *v, *r};
}

// The target of an answer about the CLASS (is_a, is_not): the object and the class said, with or without the object's place. The place
// lets the agent of the class said take the object over THERE, also after the object's own node has gone: the physical room's name; the
// centre and the yaw in the room's frame; width and depth.
struct Place { std::string room; float x = 0.0f, y = 0.0f, yaw = 0.0f, w = 0.0f, d = 0.0f; };
struct ClassClaim { std::string object, cls; std::optional<Place> place; };
inline std::string encode_class(const ClassClaim& c)
{
    std::string out = c.object + "#" + c.cls;
    if (not c.place) return out;
    out += "#" + c.place->room;
    for (const float v : {c.place->x, c.place->y, c.place->yaw, c.place->w, c.place->d})
    { std::array<char, 48> b{}; out += "#"; out.append(b.data(), std::to_chars(b.data(), b.data() + b.size(), v).ptr); }
    return out;
}
inline std::optional<ClassClaim> decode_class(std::string_view s)
{
    std::array<std::string_view, 8> f;
    std::size_t n = 0;
    for (;; ++n)
    {
        if (n == f.size()) return std::nullopt;
        const auto at = s.find('#');
        f[n] = s.substr(0, at);
        if (f[n].empty()) return std::nullopt;
        if (at == std::string_view::npos) { ++n; break; }
        s.remove_prefix(at + 1);
    }
    if (n != 2 and n != f.size()) return std::nullopt;                  // without a place or with a whole one
    ClassClaim c{std::string(f[0]), std::string(f[1]), std::nullopt};
    if (n == 2) return c;
    std::array<float, 5> v{};
    for (std::size_t k = 0; k < v.size(); ++k)
    {
        const std::string_view t = f[3 + k];
        const auto [end, ec] = std::from_chars(t.data(), t.data() + t.size(), v[k]);
        if (ec != std::errc{} or end != t.data() + t.size() or not std::isfinite(v[k])) return std::nullopt;
    }
    if (not (v[3] > 0.0f) or not (v[4] > 0.0f)) return std::nullopt;
    c.place = Place{std::string(f[2]), v[0], v[1], v[2], v[3], v[4]};
    return c;
}

// The class an object's node name speaks of: the name up to its first part with a digit ("sofa_12", "tv_stand_3", "cabinet_w0_base").
inline std::string class_of_node(std::string_view name)
{
    for (std::size_t at = 0; at < name.size();)
    {
        const auto end = std::min(name.find('_', at), name.size());
        if (name.substr(at, end - at).find_first_of("0123456789") != std::string_view::npos)
            return std::string(name.substr(0, at == 0 ? 0 : at - 1));
        at = end + 1;
    }
    return std::string(name);
}
// A class is named by the slug of the detector's words ("tv stand" -> "tv_stand"); this is the way back.
inline std::string label_of_class(std::string_view cls)
{ std::string s(cls); for (char& c : s) if (c == '_') c = ' '; return s; }

// Which QUESTION a report answers: a newer report on the same one replaces the older. For an answer, the object and the parameter
// asked about ("sofa_1#w", "sofa_1#class"); for the others, the target itself.
inline std::string question_of(const Report& r)
{
    const std::string object = r.target.substr(0, r.target.find('#'));
    switch (r.predicate)
    {
        case Predicate::is_a: case Predicate::is_not: return object + "#class";
        case Predicate::exists: case Predicate::not_there: return object + "#existence";
        case Predicate::pose_ok: case Predicate::pose_off: return object + "#pose";
        case Predicate::size: { const auto z = decode_size(r.target); return z ? object + "#" + z->dof : r.target; }
        case Predicate::door_open: case Predicate::door_shut: case Predicate::gone: case Predicate::moved: break;
    }
    return r.target;
}

// Beta(a, b) over "this speaker's report of this family is right". Generic prior Beta(4, 1): a speaker is trusted
// until shown otherwise. An outcome in [0, 1] is a soft count (1 = the report was right, 0 = wrong).
struct Reliability
{
    double a = 4, b = 1;
    double mean() const { return a / (a + b); }
    // The caller guarantees outcome is in [0, 1]; there is no clamp.
    void score(double outcome) { a += outcome; b += 1.0 - outcome; }
};

// An answer given on the drawing of one object is trusted at 99 % (owner, 2026-12-27); any other report at 80 %.
inline Reliability prior_reliability(Family f) { return f == Family::confirmation ? Reliability{99, 1} : Reliability{}; }

inline double logit(double p) { return std::log(p / (1.0 - p)); }
// Evidence a report carries, in nats: the speaker's log-odds of being right against the prior probability of the claim.
inline double report_llr(const Reliability& r, double prior_p = 0.5) { return logit(r.mean()) - logit(prior_p); }

// The prior plus the scored outcomes of ONE family (the caller gathers them from its dated records).
inline Reliability reliability(std::span<const double> outcomes, Family f = Family::object)
{
    Reliability r = prior_reliability(f);
    for (const double o : outcomes) r.score(o);
    return r;
}
}
