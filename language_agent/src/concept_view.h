#pragma once
// Pure helpers of the concept-creation loop's wiring (std only): the crop of a residual box in the camera frame, retina's
// label vocabulary, and the VLM question. No graph, no Qt: tests/test_concept_view.cpp.
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <expected>
#include <format>
#include <optional>
#include <string>
#include <set>
#include <string_view>
#include <vector>

namespace rc::chat::concept_view
{

struct PixelRect
{
    int x = 0, y = 0, w = 0, h = 0;
    bool operator==(const PixelRect&) const = default;
};

/// Pinhole intrinsics of the ZED; the principal point is the frame centre (the graph carries no cx/cy).
struct PinholeCamera
{
    int w = 0, h = 0;
    double fx = 0, fy = 0;
};

/// The ZED's nearest usable depth (m): the near plane the box is clipped at before projecting. Physical (the sensor's minimum
/// range), not a tuned gate; any positive value fixes the blow-up, this one also means "nothing nearer is seen".
inline constexpr double kNearPlane = 0.3;

/// The points of the 8-corner box (corner index bits: 4*ix + 2*iy + iz, as corners_in_zed builds it) that lie in front of the
/// near plane: the corners with y >= near, plus the points where the 12 edges cross y = near. A corner a few cm in front of the
/// lens projects to thousands of pixels and would blow the rectangle up to the full frame; clipping the edges keeps the visible
/// part only. Any other point count (not a box) is kept per point.
[[nodiscard]] inline std::vector<std::array<double, 3>> clip_at_near(const std::vector<std::array<double, 3>>& c, double near = kNearPlane)
{
    std::vector<std::array<double, 3>> out;
    for (const auto& p : c) if (p[1] >= near) out.push_back(p);
    if (c.size() != 8) return out;
    for (int i = 0; i < 8; ++i)
        for (const int bit : {1, 2, 4})
        {
            const int j = i ^ bit;
            if (j < i) continue;
            const auto &a = c[i], &b = c[j];
            if ((a[1] >= near) == (b[1] >= near)) continue;
            const double t = (near - a[1]) / (b[1] - a[1]);
            out.push_back({a[0] + t * (b[0] - a[0]), near, a[2] + t * (b[2] - a[2])});
        }
    return out;
}

/// The box's edges as pixel segments, cut at the near plane; an edge wholly behind it is left out. Corner order as clip_at_near.
[[nodiscard]] inline std::vector<std::array<std::array<double, 2>, 2>> box_edges(const std::vector<std::array<double, 3>>& c, const PinholeCamera& cam,
                                                                                 double near = kNearPlane)
{
    std::vector<std::array<std::array<double, 2>, 2>> out;
    if (c.size() != 8) return out;
    const auto px = [&](const std::array<double, 3>& p) { return std::array{cam.w / 2.0 + cam.fx * p[0] / p[1], cam.h / 2.0 - cam.fy * p[2] / p[1]}; };
    for (int i = 0; i < 8; ++i)
        for (const int bit : {1, 2, 4})
        {
            const int j = i ^ bit;
            if (j < i) continue;
            auto a = c[i], b = c[j];
            if (a[1] < near and b[1] < near) continue;
            if (a[1] < near or b[1] < near)
            {
                auto& behind = a[1] < near ? a : b;
                const auto& front = a[1] < near ? b : a;
                const double t = (near - behind[1]) / (front[1] - behind[1]);
                behind = {behind[0] + t * (front[0] - behind[0]), near, behind[2] + t * (front[2] - behind[2])};
            }
            out.push_back({px(a), px(b)});
        }
    return out;
}

/// How the ZED's measured depth at a pixel relates to an unexplained cell drawn there (near/far = the cell's nearest and
/// farthest depth along the camera's depth axis). The stereo depth noise grows with the square of the range
/// (sigma = 0.02 + 0.0025 d^2 m: ~0.08 m at 5 m); a pixel is called hidden or seen-through only beyond 2 sigma of it.
/// This is the CANVAS classification (owner 12-19, "what is behind the sofa"); the evidence the surprise trigger will use
/// is the continuous likelihood, not these classes.
enum class CellView { seen, hidden, through, unknown };
[[nodiscard]] inline double depth_sigma(double d) { return 0.02 + 0.0025 * d * d; }
[[nodiscard]] inline CellView classify_view(double scene, double near, double far)
{
    if (not std::isfinite(scene) or scene <= 0.0) return CellView::unknown;   // no return at this pixel
    const double s = 2.0 * depth_sigma(scene);
    if (scene < near - s) return CellView::hidden;    // something nearer covers the cell
    if (scene > far + s) return CellView::through;    // the camera sees past it: the cell is empty space here
    return CellView::seen;
}

/// The bounding rectangle of the box's visible part (clip_at_near), grown by `grow` of its size on each side
/// (spec: 20 %), clipped to the image. Points are in the ZED frame (x right, y DEPTH, z up). nullopt: the box is entirely
/// behind the near plane, or the grown rectangle misses the image.
[[nodiscard]] inline std::optional<PixelRect> crop_of_corners(const std::vector<std::array<double, 3>>& corners_in,
                                                              const PinholeCamera& cam, double grow = 0.2)
{
    if (cam.w <= 0 or cam.h <= 0 or cam.fx <= 0 or cam.fy <= 0) return std::nullopt;
    const auto corners = clip_at_near(corners_in);
    double u0 = 0, v0 = 0, u1 = 0, v1 = 0;
    bool any = false;
    for (const auto& p : corners)
    {
        const double u = cam.w / 2.0 + cam.fx * p[0] / p[1];
        const double v = cam.h / 2.0 - cam.fy * p[2] / p[1];
        if (not any) { u0 = u1 = u; v0 = v1 = v; any = true; continue; }
        u0 = std::min(u0, u); u1 = std::max(u1, u);
        v0 = std::min(v0, v); v1 = std::max(v1, v);
    }
    if (not any) return std::nullopt;
    const double gu = grow * (u1 - u0), gv = grow * (v1 - v0);
    const double x0 = std::max(0.0, u0 - gu), y0 = std::max(0.0, v0 - gv);
    const double x1 = std::min(static_cast<double>(cam.w), u1 + gu), y1 = std::min(static_cast<double>(cam.h), v1 + gv);
    if (not (x1 > x0 and y1 > y0)) return std::nullopt;
    const int ix0 = static_cast<int>(std::floor(x0)), iy0 = static_cast<int>(std::floor(y0));
    const int ix1 = static_cast<int>(std::ceil(x1)), iy1 = static_cast<int>(std::ceil(y1));
    return PixelRect{ix0, iy0, std::max(1, ix1 - ix0), std::max(1, iy1 - iy0)};
}

/// Retina's own label normalisation, MIRRORED here because retina's is a private member of YoloProcessor
/// (retina/src/yolo_processor.cpp normalize_yolo_label) and retina is frozen. Keep the two in step: this is the ONLY copy
/// in the language agent, used for the VLM's label AND for retina's accepted_labels.
[[nodiscard]] inline std::string normalize_label(std::string_view label)
{
    std::string n(label);
    for (auto& c : n) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    while (not n.empty() and std::isspace(static_cast<unsigned char>(n.front()))) n.erase(n.begin());
    while (not n.empty() and std::isspace(static_cast<unsigned char>(n.back()))) n.pop_back();
    if (n == "dining table" or n == "coffee table") return "table";
    if (n == "range hood") return "hood";
    if (n == "tv") return "monitor";
    return n;
}

/// The [Yolo] accepted_labels of retina's config.toml, each normalised, sorted, unique (as retina does at start).
/// Reads the quoted strings of that one line; no numbers. Empty when the section or the key is missing.
[[nodiscard]] inline std::vector<std::string> parse_accepted_labels(std::string_view toml)
{
    std::vector<std::string> out;
    bool in_yolo = false;
    for (std::size_t pos = 0; pos < toml.size();)
    {
        auto eol = toml.find('\n', pos);
        if (eol == std::string_view::npos) eol = toml.size();
        std::string_view line = toml.substr(pos, eol - pos);
        pos = eol + 1;
        while (not line.empty() and std::isspace(static_cast<unsigned char>(line.front()))) line.remove_prefix(1);
        if (line.starts_with('['))
        {
            in_yolo = line.starts_with("[Yolo]");
            continue;
        }
        if (not in_yolo or not line.starts_with("accepted_labels")) continue;
        const auto open = line.find('[');
        const auto close = line.find(']');
        if (open == std::string_view::npos or close == std::string_view::npos or close < open) break;
        const auto body = line.substr(open + 1, close - open - 1);
        for (std::size_t i = 0; i < body.size(); ++i)
        {
            if (body[i] != '"') continue;
            const auto end = body.find('"', i + 1);
            if (end == std::string_view::npos) break;
            out.push_back(normalize_label(body.substr(i + 1, end - i - 1)));
            i = end;
        }
        break;
    }
    std::ranges::sort(out);
    out.erase(std::ranges::unique(out).begin(), out.end());
    return out;
}

/// assemble_manifest.slug: lower-case, every run of non [a-z] becomes ONE underscore, no leading / trailing underscore.
[[nodiscard]] inline std::string slug(std::string_view label)
{
    std::string out;
    for (const char ch : label)
    {
        const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (c >= 'a' and c <= 'z') out += c;
        else if (not out.empty() and out.back() != '_') out += '_';
    }
    while (not out.empty() and out.back() == '_') out.pop_back();
    return out;
}

/// The vocabulary the VLM may answer from: only labels create_concept can build (lower-case words with single spaces: the label can be
/// read back from the slug) and that have no <slug>.concept.toml yet (`existing`: the stems of common/concept_manifest/).
[[nodiscard]] inline std::vector<std::string> usable_labels(const std::vector<std::string>& labels, const std::set<std::string>& existing)
{
    std::vector<std::string> out;
    for (const auto& l : labels)
    {
        const std::string cls = slug(l);
        std::string words = cls;
        std::ranges::replace(words, '_', ' ');
        if (not l.empty() and words == l and not existing.contains(cls)) out.push_back(l);
    }
    return out;
}

/// The question to the VLM. `with_crop`: the second image is a crop around the object.
[[nodiscard]] inline std::string vlm_prompt(const std::vector<std::string>& labels, bool with_crop)
{
    std::string list;
    for (const auto& l : labels) list += (list.empty() ? "" : ", ") + l;
    return std::format(
        "You are looking through a robot's camera. {} There is an object here that the robot has no concept for. "
        "What is it? Answer with ONE JSON object and nothing else: "
        "{{\"label\": \"<the single best word from the allowed list>\", \"description\": \"<one paragraph describing the object>\"}}. "
        "The label must be exactly one entry of this list: {}. If the image shows no single object (a piece of wall, floor or something "
        "too small to tell), or an object that is none of the list, the label is \"none\".",
        with_crop ? "The image is a crop around the unexplained object: name the object that fills most of the image, "
                    "not something at its edges."
                  : "The image is the whole front frame; the unexplained object is in it, near the middle of the robot's view.",
        list);
}

/// The first {...} of a model reply (a reply may wrap the JSON in a fence or a sentence); "" when there is none.
[[nodiscard]] inline std::string extract_json_object(std::string_view reply)
{
    const auto a = reply.find('{');
    const auto b = reply.rfind('}');
    if (a == std::string_view::npos or b == std::string_view::npos or b < a) return {};
    return std::string(reply.substr(a, b - a + 1));
}

/// The last non-empty line of a driver's stdout: the one final JSON line it prints.
[[nodiscard]] inline std::string last_line(std::string_view out)
{
    while (not out.empty() and std::isspace(static_cast<unsigned char>(out.back()))) out.remove_suffix(1);
    const auto nl = out.rfind('\n');
    return std::string(nl == std::string_view::npos ? out : out.substr(nl + 1));
}

}   // namespace rc::chat::concept_view
