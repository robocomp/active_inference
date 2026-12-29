// Record stream from depth_tap to producer.py: one JSON line, then `bytes` of little-endian float32.
// Standard library only, so the offline tests compile it without DSR or FastDDS.
#pragma once
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <format>
#include <optional>
#include <string>
#include <vector>

namespace rc::geometry_tap
{
static_assert(std::endian::native == std::endian::little);

struct Depth
{
    std::uint64_t stamp = 0, frame_id = 0;
    std::int64_t received_ms = 0;
    int width = 0, height = 0;
    double fx = 0, fy = 0;
    std::string room;
    std::optional<std::array<double, 16>> room_T_camera;    // row-major
    std::int64_t gap_ms = 0;
    std::vector<float> metres;
};
struct Mask { std::string label; std::vector<std::array<float, 3>> points; };
struct Object { std::string name, kind; std::array<std::array<double, 2>, 4> polygon; };

// std::format ignores LC_NUMERIC, so es_ES cannot put a comma in a number. JSON has no NaN.
inline std::string number(double v) { return std::isfinite(v) ? std::format("{}", v) : "null"; }

inline std::string text(const std::string &s)
{
    std::string out = "\"";
    for (const char c : s)
        if (c == '"' or c == '\\') { out += '\\'; out += c; }
        else if (static_cast<unsigned char>(c) < 0x20) out += std::format("\\u{:04x}", static_cast<unsigned>(c));
        else out += c;
    return out + '"';
}

template <class Items, class F>
std::string list(const Items &items, F &&one)
{
    std::string out = "[";
    for (bool first = true; const auto &i : items) { if (not first) out += ','; first = false; out += one(i); }
    return out + ']';
}

inline bool put(std::FILE *out, const std::string &line, const std::vector<float> &data = {})
{
    return std::fwrite(line.data(), 1, line.size(), out) == line.size() and
           std::fwrite(data.data(), 4, data.size(), out) == data.size() and std::fflush(out) == 0;
}

inline bool write(std::FILE *out, const Depth &d)
{
    std::string T = "null";
    if (d.room_T_camera)
    {
        std::array<std::array<double, 4>, 4> rows;
        for (int i = 0; i < 16; ++i) rows[i / 4][i % 4] = (*d.room_T_camera)[i];
        T = list(rows, [](const auto &r) { return list(r, number); });
    }
    return put(out, std::format(R"({{"kind":"depth","stamp":{},"received_ms":{},"frame_id":{},"width":{},"height":{},)"
                                R"("fx":{},"fy":{},"cx":{},"cy":{},"room":{},"room_T_camera":{},"transform_gap_ms":{},"bytes":{}}})" "\n",
                                d.stamp, d.received_ms, d.frame_id, d.width, d.height, number(d.fx), number(d.fy),
                                number(d.width * .5), number(d.height * .5), text(d.room), T, d.gap_ms, 4 * d.metres.size()),
               d.metres);
}

inline bool write_masks(std::FILE *out, std::uint64_t stamp, std::int64_t received_ms, const std::vector<Mask> &masks)
{
    return put(out, std::format(R"({{"kind":"masks","stamp":{},"received_ms":{},"items":{}}})" "\n", stamp, received_ms,
        list(masks, [](const Mask &m) {
            return std::format(R"({{"label":{},"points":{}}})", text(m.label),
                               list(m.points, [](const auto &p) { return list(p, number); }));
        })));
}

// nullopt means the graph could not be read completely. It is never the same as an empty list.
inline bool write_objects(std::FILE *out, std::int64_t now_ms, const std::string &room,
                          const std::optional<std::vector<Object>> &objects)
{
    return put(out, std::format(R"({{"kind":"objects","stamp":{0},"received_ms":{0},"room":{1},"items":{2}}})" "\n",
        now_ms, text(room), not objects ? std::string("null") : list(*objects, [](const Object &o) {
            return std::format(R"({{"name":{},"kind":{},"polygon":{}}})", text(o.name), text(o.kind),
                               list(o.polygon, [](const auto &p) { return list(p, number); }));
        })));
}
}
