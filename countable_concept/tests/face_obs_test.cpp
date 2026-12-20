// face_obs_test — step 3b (2026-12-20): the face-observation camera term (countable_face_obs.h) on a synthetic sofa box.
// Run: ./face_obs_test. Checks the design's properties: a seen uncut face is a measurement; a cut or hidden face only bounds;
// the energy is smooth and its GN gradient is its true gradient.
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <Eigen/Dense>
#include "countable_face_obs.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

using Mat6 = Eigen::Matrix<float, 6, 6>;
using Vec6 = Eigen::Matrix<float, 6, 1>;

// the sofa: centre (0, 3), w 1.95 along x, depth 0.92 along y, H 0.8, yaw 0; the camera at (0, 0, zc) looking along +y
struct Scene
{
    float cx = 0.0f, cy = 3.0f, w = 1.95f, d = 0.92f, H = 0.80f;
    float zc = 1.2f;
    float x_cut = 1e9f;   // points with x > x_cut are off the image (a right-side cut)
    std::vector<Eigen::Vector3f> pts;
    float noise = 0.01f;   // range noise along the camera ray (m)
    // the cut is a FRUSTUM plane (a fixed image column), x/y = x_cut / front depth: what the right image border removes
    float rmax() const { return x_cut < 1e8f ? x_cut / (cy - 0.5f * d) : 1e9f; }
    bool keep(float x, float y) const { return x / y <= rmax(); }
    void build()
    {
        pts.clear();
        std::mt19937 rng(7);
        std::normal_distribution<float> N(0.0f, 1.0f);
        const auto jitter = [&](Eigen::Vector3f p)
        {   // along the ray from the camera: the depth noise
            const Eigen::Vector3f cam(0.0f, 0.0f, zc);
            const Eigen::Vector3f u = (p - cam).normalized();
            return Eigen::Vector3f(p + u * (noise * N(rng)));
        };
        for (int i = 0; i <= 390; ++i)
            for (int k = 0; k <= 80; ++k)
            {   // front face (y = cy − d/2)
                const float x = cx - 0.5f * w + w * float(i) / 390.0f, z = H * float(k) / 80.0f;
                if (keep(x, cy - 0.5f * d)) pts.push_back(jitter({x, cy - 0.5f * d, z}));
            }
        if (zc > H)
            for (int i = 0; i <= 390; ++i)
                for (int j = 0; j <= 120; ++j)
                {   // top (z = H)
                    const float x = cx - 0.5f * w + w * float(i) / 390.0f, y = cy - 0.5f * d + d * float(j) / 120.0f;
                    if (keep(x, y)) pts.push_back(jitter({x, y, H}));
                }
    }
    rc::face::Input input() const
    {
        rc::face::Input in;
        in.points = &pts;
        in.sigma2 = 0.01f * 0.01f;
        in.cam = {0.0f, 0.0f, zc};
        in.pixel_sigma_over_f = 1.0f / 700.0f;
        in.q = 0.025f;
        in.sigma_yaw = 0.05f; in.sigma_H = 0.05f;
        in.cols = 1280; in.rows = 720; in.stride_px = 4.0f; in.f_px = 700.0f;
        const float f = 700.0f, rm = rmax(), z0 = zc;
        in.project = [f, rm, z0](const Eigen::Vector3f& p) -> std::optional<Eigen::Vector3f>
        {
            if (p.y() <= 0.0f) return std::nullopt;
            // uncut: the principal point at the centre; cut: shifted so the ray x/y = rmax lands on the last column
            const float col = rm < 1e8f ? 1279.0f - f * (rm - p.x() / p.y()) : 640.0f + f * p.x() / p.y();
            const float row = 360.0f - f * (p.z() - z0) / p.y();
            if (col < 0.0f or col > 1279.5f or row < 0.0f or row > 719.0f) return std::nullopt;
            return Eigen::Vector3f(col, row, p.y());
        };
        in.touch = {false, x_cut < 1e8f, false, false};
        return in;
    }
};

static double energy(const rc::face::Input& in, const Vec6& s, rc::face::Diag* dg = nullptr)
{
    Mat6 I = Mat6::Zero(); Vec6 b = Vec6::Zero(); double E = 0.0;
    rc::face::accumulate(in, s(0), s(1), s(2), s(3), s(4), s(5), I, b, &E, dg);
    return E;
}

int main()
{
    // (1) frontal, uncut, camera above the top: every face measured, residuals ~0 at the truth
    {
        Scene sc; sc.build();
        const auto in = sc.input();
        Vec6 t; t << sc.cx, sc.cy, sc.H, sc.w, sc.d, 0.0f;
        rc::face::Diag dg;
        const double E = energy(in, t, &dg);
        std::printf("(1) frontal uncut at truth: E %.3f; r = %+.2f %+.2f %+.2f %+.2f; m = %.2f %.2f %.2f %.2f\n", E, dg.r[0], dg.r[1], dg.r[2],
                    dg.r[3], dg.m[0], dg.m[1], dg.m[2], dg.m[3]);
        for (int k = 0; k < 4; ++k) { CHECK(std::abs(dg.r[std::size_t(k)]) < 1.0); CHECK(dg.m[std::size_t(k)] > 0.9); }
        // the width is MEASURED: 10 cm too narrow or too wide both cost
        Vec6 n = t; n(3) -= 0.10f; Vec6 wd = t; wd(3) += 0.10f;
        std::printf("    w −10 cm: E %.1f, w +10 cm: E %.1f\n", energy(in, n), energy(in, wd));
        CHECK(energy(in, n) > E + 10.0);
        CHECK(energy(in, wd) > E + 10.0);
    }
    // (2) the right side cut by the image border at x = 0.3: the +x face only bounds — a WIDER box costs nothing, a narrower one does
    {
        Scene sc; sc.x_cut = 0.30f; sc.build();
        const auto in = sc.input();
        Vec6 t; t << sc.cx, sc.cy, sc.H, sc.w, sc.d, 0.0f;
        rc::face::Diag dg;
        (void)energy(in, t, &dg);
        std::printf("(2) right-cut view: m = %.2f %.2f %.2f %.2f (+x, −x, +y, −y)\n", dg.m[0], dg.m[1], dg.m[2], dg.m[3]);
        CHECK(dg.m[0] < 0.05);   // +x cut
        CHECK(dg.m[1] > 0.9);    // −x seen
        // the fragment hypothesis: a box that ENDS at the cut (w = 1.275, centre shifted so −x stays put) vs the truth
        // the fragment ends where the cloud ends: the frustum cut lets the top reach x = rmax·(back y)
        float xmax = -1e9f; for (const auto& p : sc.pts) xmax = std::max(xmax, p.x());
        const float wf = xmax - (sc.cx - 0.5f * sc.w);
        Vec6 frag = t; frag(3) = wf; frag(0) = sc.cx - 0.5f * sc.w + 0.5f * wf;
        const double Et = energy(in, t), Ef = energy(in, frag);
        std::printf("    E(truth w 1.95) %.2f vs E(fragment w %.3f) %.2f\n", Et, wf, Ef);
        CHECK(std::abs(Et - Ef) < 2.0);   // the cut frame does not prefer the fragment (nor refute it): the prior decides
        Vec6 shorter = frag; shorter(3) = 1.0f; shorter(0) = sc.cx - 0.5f * sc.w + 0.5f;
        CHECK(energy(in, shorter) > Ef + 10.0);   // shorter than what is SEEN is refuted
    }
    // (3) camera below the top: the back face is hidden, the depth only bounded from below
    {
        Scene sc; sc.zc = 0.5f; sc.build();
        const auto in = sc.input();
        Vec6 t; t << sc.cx, sc.cy, sc.H, sc.w, sc.d, 0.0f;
        rc::face::Diag dg;
        (void)energy(in, t, &dg);
        std::printf("(3) low camera: m = %.2f %.2f %.2f %.2f (+y = back)\n", dg.m[0], dg.m[1], dg.m[2], dg.m[3]);
        CHECK(dg.m[2] < 0.05);   // +y (back) hidden
        CHECK(dg.m[3] > 0.9);    // −y (front) seen
    }
    // (4) the GN gradient is the energy's gradient (m held fixed is exact where m is flat), off the truth
    {
        Scene sc; sc.build();
        const auto in = sc.input();
        Vec6 s; s << 0.05f, 3.03f, 0.8f, 1.85f, 0.97f, 0.04f;
        Mat6 I = Mat6::Zero(); Vec6 b = Vec6::Zero(); double E = 0.0;
        rc::face::accumulate(in, s(0), s(1), s(2), s(3), s(4), s(5), I, b, &E);
        double worst = 0.0;
        for (int j = 0; j < 6; ++j)
        {
            if (j == 2) continue;   // H: no face term (the top anchor's)
            const float h = 1e-3f;
            Vec6 p = s, m = s; p(j) += h; m(j) -= h;
            const double fd = (energy(in, p) - energy(in, m)) / (2.0 * double(h));
            const double rel = std::abs(fd + double(b(j))) / std::max(1.0, std::abs(fd));
            worst = std::max(worst, rel);
            std::printf("(4) dof %d: −bd %.3f, fd %.3f\n", j, -double(b(j)), fd);
        }
        CHECK(worst < 0.05);
    }
    // (5) smooth: a 10 µm sweep of cy changes E by a smooth amount (step 0's hard-count jump would show as a spike)
    {
        Scene sc; sc.x_cut = 0.30f; sc.build();
        const auto in = sc.input();
        Vec6 s; s << 0.0f, 3.0f, 0.8f, 1.2f, 0.6f, 0.0f;
        double prev = energy(in, s), worst = 0.0, sum = 0.0;
        for (int i = 1; i <= 2000; ++i)
        {
            Vec6 t = s; t(1) = s(1) + float(i) * 1e-5f;
            const double e = energy(in, t);
            worst = std::max(worst, std::abs(e - prev)); sum += std::abs(e - prev); prev = e;
        }
        std::printf("(5) 10 µm sweep: max |ΔE| %.4f, mean %.4f\n", worst, sum / 2000.0);
        CHECK(worst < 20.0 * (sum / 2000.0) + 1e-6);
    }
    // (6) weighted points and the caller's noise model (LiDAR faces, task 1)
    {
        Scene sc; sc.build();
        Vec6 t; t << sc.cx, sc.cy, sc.H, sc.w, sc.d, 0.0f;
        const auto run = [&](const rc::face::Input& in, Mat6& I, Vec6& b, double& E, rc::face::Diag* dg = nullptr)
        {
            I = Mat6::Zero(); b = Vec6::Zero(); E = 0.0;
            rc::face::accumulate(in, t(0), t(1), t(2), t(3), t(4), t(5), I, b, &E, dg);
        };
        Mat6 I0, I1; Vec6 b0, b1; double E0, E1;
        auto in0 = sc.input();
        run(in0, I0, b0, E0);
        // unit weights are bit-identical to no weights
        const std::vector<double> ones(sc.pts.size(), 1.0);
        auto in1 = sc.input(); in1.weights = &ones;
        run(in1, I1, b1, E1);
        const bool same = std::memcmp(&E0, &E1, sizeof E0) == 0 and std::memcmp(I0.data(), I1.data(), sizeof(float) * 36) == 0 and
                          std::memcmp(b0.data(), b1.data(), sizeof(float) * 6) == 0;
        std::printf("(6a) unit weights: E %.17g vs %.17g\n", E0, E1);
        CHECK(same);
        // zero-weight points far outside are ignored
        std::vector<Eigen::Vector3f> ext = sc.pts;
        std::vector<double> wz(sc.pts.size(), 1.0);
        for (int i = 0; i < 500; ++i) { ext.push_back({1.0f + 0.001f * float(i), 6.5f, 0.4f}); wz.push_back(0.0); }
        auto in2 = sc.input(); in2.points = &ext; in2.weights = &wz;
        run(in2, I1, b1, E1);
        std::printf("(6b) zero-weight extras: dE %.3g, dI %.3g\n", std::abs(E1 - E0), double((I1 - I0).norm()));
        CHECK(std::abs(E1 - E0) < 1e-9);
        CHECK(double((I1 - I0).norm()) < 1e-6);
        // all-zero weights: no term
        const std::vector<double> zeros(sc.pts.size(), 0.0);
        auto in3 = sc.input(); in3.weights = &zeros;
        run(in3, I1, b1, E1);
        CHECK(E1 == 0.0); CHECK(I1.norm() == 0.0f); CHECK(b1.norm() == 0.0f);
        // the noise hook sets sigma
        auto in4 = sc.input(); in4.weights = &ones; in4.sigma_s2 = 1e-4;
        in4.noise = [](int, const Eigen::Vector3d&) { return rc::face::FaceNoise{0.02, 0.01}; };
        rc::face::Diag dg;
        run(in4, I1, b1, E1, &dg);
        const double qW = double(in4.q) * double(sc.pts.size());
        double worst = 0.0;
        for (int k = 0; k < 4; ++k)
        {
            const double c2 = dg.cpsi[std::size_t(k)] * dg.cpsi[std::size_t(k)];
            const double want = std::sqrt(0.02 * 0.02 * (1.0 - c2) + 0.01 * 0.01 * c2 + 0.02 * 0.02 + 1e-4) * std::sqrt(1.0 + 1.0 / std::max(1.0, qW));
            worst = std::max(worst, std::abs(dg.sigma[std::size_t(k)] - want));
        }
        // noise hook that depends on the point, weights null vs all ones: the same
        {
            const Eigen::Vector3d cam(0.0, 0.0, double(sc.zc));
            auto inA = sc.input(); inA.sigma_s2 = 1e-4;
            inA.noise = [cam](int, const Eigen::Vector3d& at) { return rc::face::FaceNoise{0.005 * (at - cam).norm(), 0.01}; };
            auto inB = inA; inB.weights = &ones;
            Mat6 IA, IB; Vec6 bA, bB; double EA, EB;
            run(inA, IA, bA, EA); run(inB, IB, bB, EB);
            std::printf("(6e) point-dependent noise, null vs ones: dE %.3g\n", std::abs(EA - EB));
            CHECK(std::abs(EA - EB) < 1e-12);
            CHECK(double((IA - IB).norm()) < 1e-6);
            // and it is not evaluated at the origin: a noise that reads |at| must differ from a constant one
            auto inC = inA; inC.noise = [](int, const Eigen::Vector3d&) { return rc::face::FaceNoise{0.005 * 3.0, 0.01}; };
            Mat6 IC; Vec6 bC; double EC; run(inC, IC, bC, EC);
            CHECK(std::abs(EA - EC) > 1e-9);
        }
        std::printf("(6d) noise hook: worst |sigma - expected| %.3g\n", worst);
        CHECK(worst < 1e-9);
    }
    std::printf("face_obs_test: %s\n", bad ? "FAILED" : "all passed");
    return bad ? 1 : 0;
}
