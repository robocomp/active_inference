// dense_cloud_test — a dense camera cloud's information has no negative direction (32-bit sums over ~20k points made it indefinite: the
// engine then wiped the belief back to the class prior, 9 times on the vanity of ncVanity1, 12-28).
// Run: ./dense_cloud_test MANIFEST_DIR
#include <clocale>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include <Eigen/Eigenvalues>
#include "countable_belief.h"
#include "concept_manifest/shape_parts.h"
#include "beam_fixture.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

using rc::CountableBelief;
using rc::CountableBeliefParams;
using rc::CountableBeliefState;
using rc::CountableFrame;
namespace bm = rc::ai::beam;
namespace ts = rc::test;

// The synthetic toilet: (0, 0), yaw 0 (back +y, front −y), w 0.58, h 0.74, H 1.0, bowl 0.76 w, tank 0.29 h, bowl top 0.46·H.
static constexpr float kW = 0.58f, kH = 0.74f, kTop = 1.0f, kQtrue = 0.46f;
static std::vector<ts::SceneBox> truth_boxes()
{
    const float yt = 0.5f * kH - 0.5f * 0.29f * kH;
    return {{Eigen::Vector2f(0.0f, 0.0f), 0.0f, 0.76f * kW, kH, kQtrue * kTop, 0.0f},
            {Eigen::Vector2f(0.0f, yt), 0.0f, kW, 0.29f * kH, kTop, kQtrue * kTop}};
}
static CountableBeliefParams toilet_params(const std::string& dir)
{
    CountableBeliefParams p;
    p.prior_footprint_m = 0.58f; p.prior_footprint_std = 0.08f; p.prior_depth_m = 0.73f;
    p.prior_height_m = 0.90f; p.prior_height_std = 0.15f;
    p.plaus_height_min = 0.50f; p.plaus_height_soft = 0.08f;
    p.room_axis_std = 3.0f * 0.017453293f;
    p.persistent = true;
    p.beam = ts::test_beam_config();
    const std::string mf = dir + "/toilet.concept.toml";
    p.shape_parts = rc::manifest::load_shape_parts(mf);
    p.solid_parts = rc::manifest::load_solid_is_parts(mf);
    p.shape_proportions = rc::manifest::load_shape_proportions(mf);
    return p;
}
static const Eigen::Vector3f kHelios(0.0f, -0.37f - 1.5f, 1.1075f);
static void set_latents(CountableFrame& f, const CountableBeliefParams& p)
{
    const float pp = p.common_mode_pos_std * p.common_mode_pos_std, ss = p.common_mode_size_std * p.common_mode_size_std,
                yy = p.common_mode_yaw_std * p.common_mode_yaw_std;
    f.sig2_cam = {pp, pp, ss, ss, ss, yy};
    f.sig2_L   = {pp, pp, ss, ss, ss, yy};
    f.sigma_pose = Eigen::Vector3d(1e-4, 1e-4, 0.0).asDiagonal();
    f.rho_cam.fill(1.0f); f.rho_L.fill(1.0f); f.rho_chain = 1.0f;
    f.robot_xy = kHelios.head<2>();
}
// Camera points on the faces a camera in front sees: the bowl front, the bowl top in front of the tank, the tank front.
static CountableFrame frame(const CountableBeliefParams& p)
{
    CountableFrame f;
    const float bw = 0.76f * kW, zt = kQtrue * kTop, yf = -0.5f * kH, ytf = 0.5f * kH - 0.29f * kH;
    for (int i = 0; i < 10; ++i) for (int j = 0; j < 8; ++j)
        f.points.emplace_back(-0.5f * bw + bw * (i + 0.5f) / 10.0f, yf, zt * (j + 0.5f) / 8.0f);
    for (int i = 0; i < 10; ++i) for (int j = 0; j < 6; ++j)
        f.points.emplace_back(-0.5f * bw + bw * (i + 0.5f) / 10.0f, yf + (ytf - yf) * (j + 0.5f) / 6.0f, zt);
    for (int i = 0; i < 10; ++i) for (int j = 0; j < 8; ++j)
        f.points.emplace_back(-0.5f * kW + kW * (i + 0.5f) / 10.0f, ytf, zt + (kTop - zt) * (j + 0.5f) / 8.0f);
    f.R.assign(f.points.size(), p.sigma_base_m * p.sigma_base_m);
    f.z_top_obs = kTop;
    f.room_axis_ok = true; f.room_axis = 0.0f;
    const auto boxes = truth_boxes();
    const ts::SceneBox sel{Eigen::Vector2f(0.0f, 0.0f), 0.0f, kW, kH, kTop};
    f.beam = ts::helios_beam(kHelios, boxes, {}, sel, 0.10f, ts::hand_labels(boxes));
    set_latents(f, p);
    return f;
}
int main(int argc, char** argv)
{
    std::setlocale(LC_ALL, "");
    if (argc < 2) { std::printf("usage: %s MANIFEST_DIR\n", argv[0]); return 2; }
    const CountableBeliefParams p = toilet_params(argv[1]);
    const CountableFrame still = frame(p);

    {   // one near face, 20k points at the ZED's near-range noise
        CountableFrame f = still;
        f.points.clear();
        for (int i = 0; i < 200; ++i) for (int j = 0; j < 100; ++j)
            f.points.emplace_back(-0.29f + 0.58f * (float(i) + 0.5f) / 200.0f + 1.7f, 0.0f - 0.37f - 0.9f, 0.05f + 0.35f * (float(j) + 0.5f) / 100.0f);
        f.R.assign(f.points.size(), 1e-5f);
        CountableBelief b(CountableBeliefState{1.7f, -0.9f, 0.90f, 0.58f, 0.74f, 0.63f}, p);
        const float c = std::cos(0.63f), s = std::sin(0.63f);
        for (auto& q : f.points) { const float x = q.x() - 1.7f, y = q.y() + 0.9f; q.x() = 1.7f + c * x - s * y; q.y() = -0.9f + s * x + c * y; }
        f.beam.endpoints.clear();
        b.update(f);
        const auto e = Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>>(b.dbg_Id_cam().cast<double>()).eigenvalues();
        std::printf("camera information: smallest %.4g, largest %.4g\n", e(0), e(5));
        CHECK(e(5) > 1e6 and e(0) > -1e-6 * e(5));            // float storage of the result: 6e-8 relative
    }
    std::printf(bad ? "FAILED (%d)\n" : "dense_cloud_test: all passed\n", bad);
    return bad ? 1 : 0;
}
