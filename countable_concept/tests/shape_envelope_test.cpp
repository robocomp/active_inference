// shape_envelope_test — the shape gate's solid can be the belief's ENVELOPE (whole box + panel) instead of its parts.
// Spec 2026-12-25 shape-statistic-envelope §2, §3 A, §5, §6 U2-U5, §8.
//   U2  the real chair pair (tourEQ chair_example_1.csv): the six parts reject the chair's own mask points (t ~ 174.87); the box they
//       span accepts them (t ~ 10.60 < the joint gate). Variances are the gate CSV row's; var_edge = kZedYoloBoundaryStdM².
//   U3  convention: the envelope part is centred at (cx, cy), half (w/2, h/2, H/2) in the state's yaw; outside() of the converted part.
//   U4  a solid = "box" class (bed + back panel, nightstand, refrigerator, hood hanging): envelope parts == solid parts, bit for bit.
//   U5  a parts class's every solid part lies inside the envelope within 1 mm (an overhang is REPORTED, not fixed by growing the box).
// Run: ./shape_envelope_test MANIFEST_DIR DATA_DIR
#include <algorithm>
#include <charconv>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include "countable_belief.h"
#include "countable_latent_inputs.h"
#include "countable_tracker_cycle.h"
#include "concept_manifest/shape_parts.h"
#include "concept_manifest/back_panel.h"
#include "instance_tracker/shape_gate.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)
static bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

using rc::CountableBelief;
using rc::CountableBeliefParams;
using rc::CountableBeliefState;
namespace trk = rc::countable::trk;

static float num(std::string_view s)
{
    float v = 0.0f;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    if (r.ec != std::errc{}) { std::printf("FAIL number '%.*s'\n", int(s.size()), s.data()); ++bad; }
    return v;
}
struct Fixture { std::vector<rc::assoc::ShapePart> parts; std::vector<Eigen::Vector3f> pts; };
static Fixture load_fixture(const std::string& path)
{
    Fixture F;
    std::ifstream f(path);
    if (not f) { std::printf("FAIL cannot open %s\n", path.c_str()); ++bad; return F; }
    std::string line;
    std::getline(f, line);   // header
    while (std::getline(f, line))
    {
        std::vector<std::string_view> c;
        std::string_view v = line;
        for (std::size_t p; (p = v.find(',')) != std::string_view::npos; v.remove_prefix(p + 1)) c.push_back(v.substr(0, p));
        c.push_back(v);
        if (c[0] == "part" and c.size() >= 14)
            F.parts.push_back({Eigen::Vector2f(num(c[7]), num(c[8])), num(c[9]), num(c[10]), num(c[11]), num(c[12]), num(c[13])});
        else if (c[0] == "pt" and c.size() >= 4) F.pts.emplace_back(num(c[1]), num(c[2]), num(c[3]));
    }
    return F;
}

static CountableBeliefParams class_params(const std::string& dir, const char* name, bool panel, float extent = -1.0f)
{
    const std::string p = dir + "/" + name + ".concept.toml";
    CountableBeliefParams cp;
    cp.shape_parts = rc::manifest::load_shape_parts(p);
    cp.solid_parts = rc::manifest::load_solid_is_parts(p);
    if (panel)
    {
        const auto bp = rc::manifest::load_back_panel(p);
        CHECK(bp.has_value());
        if (bp) { cp.headboard_h_m = bp->height_m; cp.headboard_t_m = bp->thickness_m; }
    }
    if (extent > 0.0f) cp.vertical_extent_m = extent;
    return cp;
}

int main(int argc, char** argv)
{
    std::setlocale(LC_ALL, "");
    if (argc < 3) { std::printf("usage: %s MANIFEST_DIR DATA_DIR\n", argv[0]); return 2; }
    const std::string dir = argv[1], data = argv[2];
    const float var_edge = rc::kZedYoloBoundaryStdM * rc::kZedYoloBoundaryStdM;
    const Fixture F = load_fixture(data + "/chair_example_1.csv");
    CHECK(F.parts.size() == 6 and F.pts.size() == 1321);

    // U2: the six parts reject, their box accepts
    {
        rc::assoc::ShapeEnvelope env;
        env.parts = F.parts;
        env.var_side = 0.01182573f; env.var_top = 0.00402330f; env.var_bot = 0.0f;
        const auto st = rc::assoc::shape_statistic(env, F.pts, var_edge, 1.0f);
        std::printf("U2 parts: t %.3f k %d gate %.3f\n", st.t, st.k, rc::assoc::joint_gate(9.0, st.k));
        CHECK(near(st.t, 174.87, 0.5));
        CHECK(st.t > rc::assoc::joint_gate(9.0, st.k));
    }
    if (not F.parts.empty())
    {
        const double yaw = F.parts[0].yaw, c = std::cos(yaw), s = std::sin(yaw);
        double xlo = 1e9, xhi = -1e9, ylo = 1e9, yhi = -1e9, zlo = 1e9, zhi = -1e9;
        for (const auto& p : F.parts)
        {
            for (const double sx : {-1.0, 1.0})
                for (const double sy : {-1.0, 1.0})
                {
                    const double wx = p.c.x() + c * sx * p.hx - s * sy * p.hy, wy = p.c.y() + s * sx * p.hx + c * sy * p.hy;
                    const double lx = c * wx + s * wy, ly = -s * wx + c * wy;   // into the common yaw frame
                    xlo = std::min(xlo, lx); xhi = std::max(xhi, lx); ylo = std::min(ylo, ly); yhi = std::max(yhi, ly);
                }
            zlo = std::min(zlo, double(p.z_lo)); zhi = std::max(zhi, double(p.z_hi));
        }
        const double lcx = 0.5 * (xlo + xhi), lcy = 0.5 * (ylo + yhi);
        rc::assoc::ShapeEnvelope env;
        env.parts.push_back({Eigen::Vector2f(float(c * lcx - s * lcy), float(s * lcx + c * lcy)), float(yaw),
                             float(0.5 * (xhi - xlo)), float(0.5 * (yhi - ylo)), float(zlo), float(zhi)});
        env.var_side = 0.01182573f; env.var_top = 0.00402330f; env.var_bot = 0.0f;
        const auto st = rc::assoc::shape_statistic(env, F.pts, var_edge, 1.0f);
        std::printf("U2 envelope: t %.3f k %d gate %.3f\n", st.t, st.k, rc::assoc::joint_gate(9.0, st.k));
        CHECK(st.t < rc::assoc::joint_gate(9.0, st.k));
        CHECK(near(st.t, 10.60, 0.3));
    }

    // U3: convention at yaw = pi/2
    {
        const CountableBelief b(CountableBeliefState{1.0f, 2.0f, 0.9f, 0.6f, 0.4f, float(M_PI / 2.0)}, class_params(dir, "chair", false));
        const auto E = b.envelope_parts();
        CHECK(E.size() == 1);
        if (E.size() == 1)
        {
            CHECK(near(E[0].c.x(), 1.0, 1e-6) and near(E[0].c.y(), 2.0, 1e-6) and near(E[0].c.z(), 0.45, 1e-6));
            CHECK(near(E[0].half.x(), 0.3, 1e-6) and near(E[0].half.y(), 0.2, 1e-6) and near(E[0].half.z(), 0.45, 1e-6));
            const rc::assoc::ShapePart sp{Eigen::Vector2f(float(E[0].c.x()), float(E[0].c.y())), float(E[0].yaw), float(E[0].half.x()),
                                          float(E[0].half.y()), 0.0f, 0.9f};
            // yaw pi/2: the local x (half 0.3) runs along world y; local y (half 0.2) along world -x
            CHECK(rc::assoc::detail::outside(sp, Eigen::Vector2f(1.19f, 2.0f)) == 0.0f);
            CHECK(rc::assoc::detail::outside(sp, Eigen::Vector2f(1.0f, 2.25f)) == 0.0f);
            CHECK(near(rc::assoc::detail::outside(sp, Eigen::Vector2f(1.25f, 2.0f)), 0.05, 1e-4));
        }
    }

    // U4: a solid = "box" class: envelope == solid parts, bit for bit
    {
        // hood: H 2.05 = its top (manifest support extent_m 0.50 hangs it over [1.55, 2.05], hood.concept.toml), as parts_geometry_test uses
        struct Case { const char* name; bool panel; float extent; };
        for (const Case& k : {Case{"bed", true, -1.0f}, Case{"nightstand", false, -1.0f}, Case{"refrigerator", false, -1.0f},
                              Case{"hood", false, 0.5f}})
        {
            const CountableBelief b(CountableBeliefState{0.4f, -0.2f, k.extent > 0.0f ? 2.05f : 0.9f, 0.7f, 0.5f, 0.37f},
                                    class_params(dir, k.name, k.panel, k.extent));
            const auto a = trk::shape_envelope(b, Eigen::Matrix2f::Identity() * 0.01f, true);
            const auto p = trk::shape_envelope(b, Eigen::Matrix2f::Identity() * 0.01f, false);
            bool same = a.parts.size() == p.parts.size() and not a.parts.empty();
            for (std::size_t i = 0; same and i < a.parts.size(); ++i)
                same = a.parts[i].c == p.parts[i].c and a.parts[i].yaw == p.parts[i].yaw and a.parts[i].hx == p.parts[i].hx and
                       a.parts[i].hy == p.parts[i].hy and a.parts[i].z_lo == p.parts[i].z_lo and a.parts[i].z_hi == p.parts[i].z_hi;
            CHECK(a.parts.size() == (std::string(k.name) == "bed" ? 2u : 1u));   // bed = box + back panel; the others one box
            std::printf("U4 %-12s parts %zu same %d\n", k.name, a.parts.size(), int(same));
            CHECK(same);
            CHECK(a.var_side == p.var_side and a.var_top == p.var_top and a.var_bot == p.var_bot);
            if (k.extent > 0.0f and not a.parts.empty())
                CHECK(a.parts[0].z_lo == b.params().span().z0(b.state().H) and a.parts[0].z_lo > 0.0f);
            if (k.extent > 0.0f)
            {   // 12-28: a hanging object that learns its own height: the underside H - e is as uncertain as both; then what is learned moves it
                CountableBelief m = b;
                m.set_own_height(0.7f, 0.01f);
                const auto em = trk::shape_envelope(m, Eigen::Matrix2f::Identity() * 0.01f, true);
                CHECK(a.var_bot == a.var_top and em.var_top == a.var_top and em.var_bot == a.var_top + 0.01f);
                CHECK(std::abs(em.parts[0].z_lo - 1.35f) < 1e-5f and std::abs(em.parts[0].z_hi - 2.05f) < 1e-5f);
            }
        }
    }

    // U5: a parts class's solid parts lie inside its envelope
    {
        struct Case { const char* name; CountableBeliefState s; };
        for (const Case& k : {Case{"chair", {0.3f, -0.5f, 0.80f, 0.483f, 0.483f, 0.6f}}, Case{"toilet", {-1.0f, 0.7f, 0.80f, 0.40f, 0.70f, 2.2f}},
                              Case{"table", {2.0f, 1.0f, 0.75f, 1.20f, 0.80f, -0.9f}}})
        {
            const CountableBelief b(k.s, class_params(dir, k.name, false));
            const auto E = b.envelope_parts();
            const auto P = b.solid_parts();
            // not vacuous: the solid really is the manifest's non-region rows (a region claims no solid), not the single envelope box
            const auto rows = rc::manifest::load_shape_parts(dir + "/" + k.name + ".concept.toml");
            const std::size_t n_solid = std::size_t(std::count_if(rows.begin(), rows.end(), [](const auto& r) { return not r.region; }));
            std::printf("U5 %-8s manifest rows %zu, non-region %zu, solid parts %zu\n", k.name, rows.size(), n_solid, P.size());
            CHECK(P.size() == n_solid);
            if (std::string(k.name) != "table") CHECK(P.size() > 1);   // the table's solid is its top only (legs are regions)
            CHECK(not E.empty());
            double worst = 0.0;
            if (not E.empty())
            {
                const auto& e = E[0];
                const double c = std::cos(e.yaw), s = std::sin(e.yaw);
                for (const auto& p : P)
                {
                    for (const double sx : {-1.0, 1.0})
                        for (const double sy : {-1.0, 1.0})
                            for (const double sz : {-1.0, 1.0})
                            {
                                const double wx = p.c.x() + std::cos(p.yaw) * sx * p.half.x() - std::sin(p.yaw) * sy * p.half.y() - e.c.x();
                                const double wy = p.c.y() + std::sin(p.yaw) * sx * p.half.x() + std::cos(p.yaw) * sy * p.half.y() - e.c.y();
                                const double lx = c * wx + s * wy, ly = -s * wx + c * wy, lz = p.c.z() + sz * p.half.z() - e.c.z();
                                worst = std::max({worst, std::fabs(lx) - e.half.x(), std::fabs(ly) - e.half.y(), std::fabs(lz) - e.half.z()});
                            }
                }
            }
            std::printf("U5 %-8s solid parts %zu, largest overhang past the envelope %.6f m (%s)\n", k.name, P.size(), worst,
                        worst <= 1e-3 ? "inside" : "OVERHANG");
            CHECK(worst <= 1e-3);
        }
    }
    std::printf(bad ? "FAILED (%d)\n" : "shape_envelope_test OK\n", bad);
    return bad ? 1 : 0;
}
