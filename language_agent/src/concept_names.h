#pragma once
// What the unexplained thing is called: retina's own labels on the cluster, and the name in the developer's correction. Pure (std + Eigen).
#include "concept_view.h"
#include "residual_watch.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rc::chat
{
struct LabelledPoints { std::string label; float confidence = 0; std::span<const Eigen::Vector3f> points; };   // one mask, room frame

/// Points of the masks inside the cluster's box, times the mask's confidence, summed over the frames seen while the cluster is a candidate.
class LabelVotes
{
public:
    void add(const ResidualObs& o, std::span<const LabelledPoints> masks)
    {
        const float c = std::cos(o.yaw), s = std::sin(o.yaw);
        for (const auto& m : masks)
            for (const auto& p : m.points)
            {
                const float dx = p.x() - o.x, dy = p.y() - o.y;
                if (std::abs(c * dx + s * dy) <= 0.5f * o.w and std::abs(c * dy - s * dx) <= 0.5f * o.d and std::abs(p.z() - o.z) <= 0.5f * o.h)
                    votes_[concept_view::normalize_label(m.label)] += double(m.confidence);
            }
    }
    /// The label most of the evidence carries, whether or not a concept can be made for it; none without a mask there.
    [[nodiscard]] std::optional<std::string> top() const
    {
        const auto it = std::ranges::max_element(votes_, {}, [](const auto& kv) { return kv.second; });
        if (it == votes_.end() or not (it->second > 0.0)) return std::nullopt;
        return it->first;
    }
    [[nodiscard]] const std::map<std::string, double>& all() const { return votes_; }

private:
    std::map<std::string, double> votes_;
};

namespace concept_names
{
inline std::string lower(std::string_view t)
{
    std::string s(t);
    std::ranges::transform(s, s.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return s;
}
inline bool word_char(char ch) { return std::isalnum(static_cast<unsigned char>(ch)) or static_cast<unsigned char>(ch) >= 0x80; }
/// `phrase` in `text` as whole words.
inline bool has_words(std::string_view text, std::string_view phrase)
{
    for (auto at = text.find(phrase); at != std::string_view::npos; at = text.find(phrase, at + 1))
        if ((at == 0 or not word_char(text[at - 1])) and (at + phrase.size() == text.size() or not word_char(text[at + phrase.size()])))
            return true;
    return false;
}
inline bool eat(std::string_view& t, std::string_view word)
{
    if (not t.starts_with(word) or (t.size() > word.size() and word_char(t[word.size()]))) return false;
    t.remove_prefix(word.size());
    while (not t.empty() and not word_char(t.front()) and t.front() != '\'') t.remove_prefix(1);
    return true;
}
/// "a bathtub", "an armchair"
inline std::string with_article(std::string_view label)
{
    const bool vowel = not label.empty() and std::string_view("aeiou").contains(label.front());
    return (vowel ? "an " : "a ") + std::string(label);
}
}   // namespace concept_names

/// What the developer says the thing is: "no, it is an armchair", "it's a sink", "no, a tv stand", "no, sofa". nullopt when the message
/// names nothing ("no", "no, leave it", "where is the sofa?").
[[nodiscard]] inline std::optional<std::string> corrected_label(std::string_view text, const std::vector<std::string>& detected)
{
    using namespace concept_names;
    const std::string low = lower(text);
    std::string_view t = low;
    while (not t.empty() and not word_char(t.front())) t.remove_prefix(1);
    if (t.contains('?')) return std::nullopt;
    const bool no = eat(t, "no");
    bool is = false;
    for (const std::string_view s : {"it is", "it's", "that is", "that's", "this is"}) if (eat(t, s)) { is = true; break; }
    if (is and eat(t, "not")) return std::nullopt;   // "it is not a sofa" says what it is not
    bool article = false;
    for (const std::string_view a : {"an", "a", "the"}) if (eat(t, a)) { article = true; break; }
    while (not t.empty() and not word_char(t.back())) t.remove_suffix(1);
    if (t.empty() or not (no or is)) return std::nullopt;
    const std::string label = concept_view::normalize_label(t);
    if (std::ranges::find(detected, label) != detected.end() or (is and article)) return label;
    return std::nullopt;
}

struct NamedObject { std::string object, label; };   // object: the name of the one meant, "" = "that"
/// "sofa_1 is an armchair", "that is a tv stand, not a cabinet". The whole sentence must be the statement: "that is a nice sink" is talk.
/// With a name, a label retina does not know is returned too (the caller says so); with "that" it is not taken for a naming.
[[nodiscard]] inline std::optional<NamedObject> named_object(std::string_view text, const std::vector<std::string>& held, const std::vector<std::string>& detected)
{
    using namespace concept_names;
    const std::string low = lower(text);
    std::string_view t = low;
    if (t.contains('?')) return std::nullopt;
    t = t.substr(0, t.find(", not "));
    while (not t.empty() and not word_char(t.front())) t.remove_prefix(1);
    while (not t.empty() and not word_char(t.back())) t.remove_suffix(1);
    const auto space = t.find(' ');
    if (space == std::string_view::npos) return std::nullopt;
    NamedObject n;
    if (const auto it = std::ranges::find(held, t.substr(0, space), [](const std::string& h) { return lower(h); }); it != held.end())
    {
        n.object = *it;
        t.remove_prefix(space + 1);
        if (not eat(t, "is")) return std::nullopt;
    }
    else if (not (eat(t, "that is") or eat(t, "that's") or eat(t, "this is"))) return std::nullopt;
    if (not (eat(t, "an") or eat(t, "a")) or t.empty()) return std::nullopt;
    n.label = concept_view::normalize_label(t);
    const bool known = std::ranges::contains(detected, n.label);
    if (not known and (n.object.empty() or t.contains(' '))) return std::nullopt;
    return n;
}

/// "create a concept for the bathtub", typed at any time: the label may be offered again after a rejection.
[[nodiscard]] inline std::optional<std::string> requested_concept(std::string_view text, const std::vector<std::string>& labels)
{
    const std::string low = concept_names::lower(text);
    if (low.contains('?') or not concept_names::has_words(low, "concept")) return std::nullopt;
    if (not std::ranges::any_of(std::vector<std::string_view>{"create", "make", "learn"}, [&](auto v) { return concept_names::has_words(low, v); }))
        return std::nullopt;
    std::optional<std::string> best;
    for (const auto& l : labels)
        if (concept_names::has_words(low, l) and (not best or l.size() > best->size())) best = l;
    return best;
}
}   // namespace rc::chat
