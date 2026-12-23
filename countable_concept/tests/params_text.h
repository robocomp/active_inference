// params_text.h — a locale-proof text dump of every field of the CountableBeliefParams a card loads to (Task 6 fixture).
// load_card_params(cls, rel) = load_countable_config from <cls>_concept/ then the agent's own builder countable_belief_params.
// params_text(p) walks the replay codec's fields() visitor (every recorded member, nested records, vectors, arrays, optionals) and
// writes "path = value" lines; floats go through std::to_chars (shortest round trip, no locale). Used by tools of the pre-change
// baseline (params_dump.cpp) and by cylinder_card_test, so both sides print through ONE function.
#pragma once
#include <array>
#include <charconv>
#include <filesystem>
#include <string>
#include <type_traits>

#include "countable_belief_params.h"
#include "countable_config.h"
#include "countable_replay.h"
#include <genericworker.h>

namespace ptext
{
using namespace rc::replay::detail;

template <class T> void put(std::string& o, const std::string& path, const T& v);

template <class T> std::string num(T v)
{
    char b[64];
    const auto r = std::to_chars(b, b + sizeof b, v);
    return std::string(b, r.ptr);
}

template <Record T> void put_record(std::string& o, const std::string& path, const T& rec)
{
    T& r = const_cast<T&>(rec);
    const auto field = [&]<class F>(const char* name, F& f) { put(o, path.empty() ? std::string(name) : path + "." + name, f); };
    rc::replay::fields(field, r);
}

template <class T> void put(std::string& o, const std::string& path, const T& v)
{
    if constexpr (std::is_same_v<T, bool>) o += path + " = " + (v ? "1" : "0") + "\n";
    else if constexpr (std::is_floating_point_v<T> or std::is_integral_v<T>) o += path + " = " + num(v) + "\n";
    else if constexpr (std::is_enum_v<T>) o += path + " = " + num(static_cast<long long>(v)) + "\n";
    else if constexpr (FixedEigen<T>)
    {
        o += path + " =";
        for (int i = 0; i < int(T::RowsAtCompileTime * T::ColsAtCompileTime); ++i) o += " " + num(v.data()[i]);
        o += "\n";
    }
    else if constexpr (std::is_same_v<T, std::string>) o += path + " = \"" + v + "\"\n";
    else if constexpr (is_std_array<T>::value) { int i = 0; for (const auto& e : v) put(o, path + "[" + std::to_string(i++) + "]", e); }
    else if constexpr (Record<T>) put_record(o, path, v);
    else if constexpr (requires { v.has_value(); })
    {
        o += path + ".has = " + (v.has_value() ? "1" : "0") + "\n";
        if (v.has_value()) put(o, path, *v);
    }
    else
    {   // std::vector<E>
        o += path + ".n = " + num(v.size()) + "\n";
        int i = 0;
        for (const auto& e : v) put(o, path + "[" + std::to_string(i++) + "]", e);
    }
}

inline std::string params_text(const rc::CountableBeliefParams& p) { std::string o; put_record(o, "", p); return o; }

inline rc::CountableConfig load_cfg(const std::string& repo, const std::string& cls, const std::string& rel)
{
    std::filesystem::current_path(std::filesystem::path(repo) / (cls + "_concept"));
    ConfigLoader cl;
    cl.load(rel);
    return rc::load_countable_config(cl);
}

inline rc::CountableBeliefParams card_params(const rc::CountableConfig& cfg)
{
    return rc::countable_belief_params(cfg, true, rc::ai::beam::BeamConfig{});
}

// the shipped box cards and the config file each loads from
inline const std::array<std::array<const char*, 2>, 7> kBoxCards{{
    {"bed", "etc/config.toml"}, {"nightstand", "etc/config.toml"}, {"toilet", "etc/config.toml"},
    {"refrigerator", "etc/countable.toml"}, {"hood", "etc/countable.toml"}, {"chair", "etc/countable.toml"}, {"table", "etc/countable.toml"}}};
}  // namespace ptext
