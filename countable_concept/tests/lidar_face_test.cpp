// lidar_face_test — Task 4 (2026-12-20): the LiDAR channel as FACE OBSERVATIONS (CountableBelief::accumulate_lidar_faces, routed through
// CountableEngineModel::accumulate_lidar_override, Model.LidarFaceObservations). LIKELIHOOD.md §3.2. Run: ./lidar_face_test
// The fixture is a box-only class, a ray fan from (0, −1.5, 1.075) and a staged complement whose camera sees the whole box (the labeller).
#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <limits>
#include <optional>
#include <vector>
#include <Eigen/Dense>
#include "countable_belief.h"
#include "beam_fixture.h"

using namespace rc;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

using Mat6 = Eigen::Matrix<float, 6, 6>;
using Vec6 = Eigen::Matrix<float, 6, 1>;
constexpr double kDeg = M_PI / 180.0;

struct Slab { double x0, x1, y0, y1, z0, z1; };   // an axis-aligned box of the truth
// first hit of the ray o + t d on the union of boxes (slab method); nullopt on a miss
static std::optional<Eigen::Vector3d> first_hit(const Eigen::Vector3d& o, const Eigen::Vector3d& d, const std::vector<Slab>& bx)
{
    double best = std::numeric_limits<double>::infinity();
    for (const auto& b : bx)
    {
        const double lo[3] = {b.x0, b.y0, b.z0}, hi[3] = {b.x1, b.y1, b.z1};
        double t0 = 0.0, t1 = std::numeric_limits<double>::infinity();
        bool ok = true;
        for (int a = 0; a < 3 and ok; ++a)
        {
            if (std::abs(d[a]) < 1e-12) { ok = o[a] >= lo[a] and o[a] <= hi[a]; continue; }
            double ta = (lo[a] - o[a]) / d[a], tb = (hi[a] - o[a]) / d[a];
            if (ta > tb) std::swap(ta, tb);
            t0 = std::max(t0, ta); t1 = std::min(t1, tb);
            ok = t0 <= t1;
        }
        if (ok and t0 > 0.0) best = std::min(best, t0);
    }
    if (not std::isfinite(best)) return std::nullopt;
    return o + best * d;
}

struct Fixture
{
    CountableBeliefParams p;
    Eigen::Vector3d origin{0.0, -1.5, 1.075};
    CountableFrame f;
    std::vector<double> ring_deg;
    Fixture(const std::vector<Slab>& truth, double az_deg = 0.2, double el_step_deg = 2.0, double el_lo = -20.0, double el_hi = 6.0)
    {
        p.beam = rc::test::test_beam_config();
        for (double e = el_lo; e <= el_hi + 1e-9; e += el_step_deg) ring_deg.push_back(e);
        f.beam.origin = origin;
        for (const double e : ring_deg)
            for (double a = -30.0; a <= 30.0 + 1e-9; a += az_deg)
            {
                const double el = e * kDeg, az = a * kDeg;
                const Eigen::Vector3d d(std::cos(el) * std::sin(az), std::cos(el) * std::cos(az), std::sin(el));
                if (const auto h = first_hit(origin, d, truth)) { f.beam.endpoints.push_back(*h); }
            }
        const double eps = 0.02;
        f.mask_error_rate = eps;
        for (std::size_t i = 0; i < f.beam.endpoints.size(); ++i)
        {
            const double q = 0.9;   // the labeller attributes every return to the object
            f.beam.q.push_back(q);
            f.beam.m.push_back(eps + (1.0 - 2.0 * eps) * q);
            f.beam.q_sum += q;
        }
        f.beam.sigma_s = p.model_sigma_m;
        f.lidar_sensor.ring_elev_rad.clear();
        for (const double e : ring_deg) f.lidar_sensor.ring_elev_rad.push_back(e * kDeg);
        f.lidar_sensor.az_step_rad = az_deg * kDeg;
        f.lidar_sensor.range_sigma_floor_m = 0.01;
        f.lidar_sensor.range_k_rel = 0.005;
    }
    void stage_complement()
    {   // a camera 2 m in front of the object centre line, seeing everything: the mask covers the whole image
        rc::complement::MaskComplement mc;
        mc.origin = Eigen::Vector3f(0.0f, -3.0f, 1.2f);
        mc.f_px = 500.0f; mc.stride_px = 1.0f;
        const Eigen::Vector3f o = mc.origin;
        mc.project = [o](const Eigen::Vector3f& x) -> std::optional<Eigen::Vector3f>
        {
            const float dy = x.y() - o.y();
            if (dy <= 0.1f) return std::nullopt;
            const float col = 640.0f + 500.0f * (x.x() - o.x()) / dy, row = 360.0f - 500.0f * (x.z() - o.z()) / dy;
            if (col < 0.0f or col > 1279.0f or row < 0.0f or row > 719.0f) return std::nullopt;
            return Eigen::Vector3f(col, row, dy);
        };
        mc.signed_px = [](float, float) { return 200.0f; };   // everywhere well inside the mask
        mc.sigma_range_m = 0.01f;
        mc.eps = 0.02; mc.px_per_point = 1.0;
        mc.source.cols = 1280; mc.source.rows = 720;
        f.complement = mc;
    }
};

static CountableBeliefState box_state(float depth, float H = 0.81f, float w = 1.8f)
{   // the front fixed at y = 0
    return CountableBeliefState{0.0f, 0.5f * depth, H, w, depth, 0.0f};
}

struct Out { Mat6 Id = Mat6::Zero(); Vec6 bd = Vec6::Zero(); double E = 0.0; };
static Out faces(const CountableBelief& b, const CountableBeliefState& s, const CountableFrame& f)
{
    Out o;
    b.accumulate_lidar_faces(s, f, o.Id, o.bd, &o.E);
    return o;
}

static double beam_E(const CountableBelief& b, const CountableBeliefState& s, const CountableFrame& f)
{
    const CountableEngineModel m{const_cast<CountableBelief*>(&b)};
    Eigen::Matrix<double, 6, 6> W = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
    double E = 0.0;
    rc::ai::beam::accumulate_beam_rays<6>(m.beam_parts(s), f.beam, m.beam_config(), W, g, &E);
    return E;
}

static const std::vector<Slab> kBox{{-0.9, 0.9, 0.0, 0.92, 0.0, 0.8}};

static void flag_off_beam_unchanged()
{
    Fixture fx(kBox); fx.stage_complement();
    CountableBelief b(box_state(0.92f), fx.p);   // flag off
    const CountableEngineModel m{&b};
    CHECK(not b.lidar_faces_apply(fx.f));
    Mat6 Id = Mat6::Zero(); Vec6 bd = Vec6::Zero(); double E = 0.0;
    CHECK(not m.accumulate_lidar_override(b.state(), fx.f, &Id, &bd, &E));
    CHECK(E == 0.0 and Id.isZero() and bd.isZero());   // the hook added nothing: the engine adds the beam's own
    CHECK(not m.accumulate_lidar_override(b.state(), fx.f, nullptr, nullptr, nullptr));
    CHECK(std::isfinite(beam_E(b, b.state(), fx.f)));  // the beam term the engine adds
}

static void zero_q_no_term()
{
    Fixture fx(kBox); fx.stage_complement(); fx.p.lidar_face_observations = true;
    CountableBelief b(box_state(0.92f), fx.p);
    CHECK(b.lidar_faces_apply(fx.f));
    std::fill(fx.f.beam.q.begin(), fx.f.beam.q.end(), 0.0);
    fx.f.beam.q_sum = 0.0;
    CHECK(not b.lidar_faces_apply(fx.f));
    const CountableEngineModel m{&b};
    CHECK(not m.accumulate_lidar_override(b.state(), fx.f, nullptr, nullptr, nullptr));
}

static void no_sensor_falls_back()
{
    Fixture fx(kBox); fx.stage_complement(); fx.p.lidar_face_observations = true;
    fx.f.lidar_sensor = LidarSensor{};
    CountableBelief b(box_state(0.92f), fx.p);
    CHECK(not b.lidar_faces_apply(fx.f));
    const CountableEngineModel m{&b};
    CHECK(not m.accumulate_lidar_override(b.state(), fx.f, nullptr, nullptr, nullptr));
}

static void q_reconstructed_from_m()
{
    Fixture fx(kBox); fx.p.lidar_face_observations = true;
    CountableBelief b(box_state(0.92f), fx.p);
    const std::vector<double> q0 = fx.f.beam.q;
    fx.f.beam.q.clear();
    fx.f.mask_error_rate = 0.001;
    // re-derive m at eps = 0.001 from the original q
    for (std::size_t i = 0; i < fx.f.beam.m.size(); ++i) fx.f.beam.m[i] = 0.001 + (1.0 - 0.002) * q0[i];
    const auto q = b.lidar_q(fx.f);
    CHECK(q.size() == q0.size());
    double worst = 0.0;
    for (std::size_t i = 0; i < q.size() and i < q0.size(); ++i) worst = std::max(worst, std::abs(q[i] - q0[i]));
    CHECK(worst < 1e-9);
    fx.f.beam.m.clear();   // neither the labels nor m: nothing to weigh the rays by
    CHECK(b.lidar_q(fx.f).empty());
    fx.f.beam.m.assign(fx.f.beam.endpoints.size(), 0.5); fx.f.mask_error_rate = 0.0;
    CHECK(b.lidar_q(fx.f).empty());
    CHECK(not b.lidar_faces_apply(fx.f));
}

static void no_labeller_all_censored()
{
    Fixture fx(kBox); fx.p.lidar_face_observations = true;   // no complement staged
    CountableBelief b(box_state(0.92f), fx.p);
    const auto lo = faces(b, box_state(0.92f, 0.9f), fx.f);   // (the diag is of the last call: take the energies in order)
    (void)lo;
    const auto d = b.last_lidar_face_diag();
    for (int k = 0; k < 4; ++k) CHECK(d.m[std::size_t(k)] == 0.0);
    // a censored face never prefers a smaller box: E(h = 0.9 m) >= E(h = 1.3 m) − 1e-9 (front fixed; the depth h is the box's y size)
    const double Es = faces(b, box_state(0.9f), fx.f).E, El = faces(b, box_state(1.3f), fx.f).E;
    std::printf("  no_labeller: E(h=0.9)=%.4f  E(h=1.3)=%.4f\n", Es, El);
    CHECK(Es >= El - 1e-9);
}

static void energy_only_equals_full()
{
    Fixture fx(kBox); fx.stage_complement(); fx.p.lidar_face_observations = true;
    CountableBelief b(box_state(0.92f), fx.p);
    const CountableEngineModel m{&b};
    const auto s = box_state(1.0f);
    double Ef = 0.0, Ee = 0.0;
    Mat6 Id = Mat6::Zero(); Vec6 bd = Vec6::Zero();
    CHECK(m.accumulate_lidar_override(s, fx.f, &Id, &bd, &Ef));
    CHECK(m.accumulate_lidar_override(s, fx.f, nullptr, nullptr, &Ee));
    CHECK(std::memcmp(&Ef, &Ee, sizeof Ef) == 0);
    CHECK(Ef > 0.0 and not Id.isZero());
    CHECK(m.accumulate_lidar_override(s, fx.f, nullptr, nullptr, nullptr));   // the readiness probe: true, nothing computed
    // the information alone (E null) adds the same Id
    Mat6 Id2 = Mat6::Zero(); Vec6 bd2 = Vec6::Zero();
    CHECK(m.accumulate_lidar_override(s, fx.f, &Id2, &bd2, nullptr));
    CHECK((Id2 - Id).norm() == 0.0f);
}

static void lshape_backrest_does_not_pin_depth()
{
    // truth: an L-shaped sofa — seat H 0.45 over depth 0.92, back H 0.81 and 0.25 deep at the rear, w 1.8
    const std::vector<Slab> truth{{-0.9, 0.9, 0.0, 0.92, 0.0, 0.45}, {-0.9, 0.9, 0.67, 0.92, 0.0, 0.81}};
    Fixture fx(truth); fx.stage_complement(); fx.p.lidar_face_observations = true;
    CountableBelief b(box_state(0.92f), fx.p);
    { double ymax=-9, ymin=9; std::size_t n6=0, nz=0; for (const auto& p : fx.f.beam.endpoints) { ymax=std::max(ymax,p.y()); ymin=std::min(ymin,p.y()); n6+=p.y()>0.6; nz+=p.z()>0.79; }
      std::printf("  endpoints y in [%.3f, %.3f], n(y>0.6)=%zu n(z>0.79)=%zu\n", ymin, ymax, n6, nz); }
    std::printf("  lshape: %zu rays, Σq = %.1f\n", fx.f.beam.endpoints.size(), fx.f.beam.q_sum);
    double Ef[2], Eb[2];
    const float depth[2] = {0.92f, 1.06f};
    for (int i = 0; i < 2; ++i)
    {
        const auto s = box_state(depth[i]);
        Ef[i] = faces(b, s, fx.f).E;
        const auto& d = b.last_lidar_face_diag();
        std::printf("  h=%.2f  E_face=%.4f  faces (+x -x +y -y):\n", depth[i], Ef[i]);
        for (int k = 0; k < 4; ++k)
            std::printf("    k=%d  e=%+.4f  half=%.3f  r=%+.3f  m=%.3f  sigma=%.4f  top_share=%.3f  across=%.4f\n", k, d.e[std::size_t(k)],
                        d.half[std::size_t(k)], d.r[std::size_t(k)], d.m[std::size_t(k)], d.sigma[std::size_t(k)], d.top_share[std::size_t(k)], d.across[std::size_t(k)]);
        Eb[i] = beam_E(b, s, fx.f);
    }
    std::printf("  E_beam(0.92)=%.2f  E_beam(1.06)=%.2f  (information only)\n", Eb[0], Eb[1]);
    CHECK(Ef[0] <= Ef[1] + 0.5);
}

int main()
{
    std::setlocale(LC_ALL, "");
    flag_off_beam_unchanged();
    zero_q_no_term();
    no_sensor_falls_back();
    q_reconstructed_from_m();
    no_labeller_all_censored();
    energy_only_equals_full();
    lshape_backrest_does_not_pin_depth();
    std::printf(bad ? "lidar_face_test: %d FAILED\n" : "lidar_face_test: ALL PASS\n", bad);
    return bad ? 1 : 0;
}
