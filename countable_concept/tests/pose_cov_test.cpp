// pose_cov_test — CS1(a): what the object agent publishes IS the belief's Σ, off-diagonals included, on ONE scale with size_std_m.
//   1. the 36-float block round-trips: symmetric, translation block and translation↔yaw column equal the linear image J·Σ·Jᵀ of the
//      belief's Σ under the map the RT edge applies (z = the BASE, OF1: floor-anchored z = 0, hanging z = H − e, resting z = the
//      support top b̄ with its σ_b² added; int10 merge — CS1 had z = H/2 for floor-anchored), the reader recovers the xy block;
//   2. a wall-backed Σ (cy and depth anti-correlated) keeps its sign through the block (the old diagonal-only block lost it);
//   3. the block is positive semi-definite (chain variance and the yaw entropy only add to diagonal entries);
//   4. one scale: size_std_m = √diag(scale·Σ) and the block's variances are scale·Σ_ii — their ratio is the same constant, scale 1 or 4.
// Run: ./pose_cov_test
#include <cmath>
#include <cstdio>
#include "countable_pose_cov.h"
#include "countable_size_std.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static Eigen::Matrix<float, 6, 6> some_sigma()
{
    Eigen::Matrix<float, 6, 6> A = Eigen::Matrix<float, 6, 6>::Zero();
    A.diagonal() << 0.04f, 0.09f, 0.02f, 0.03f, 0.05f, 0.1f;
    A(1, 4) = A(4, 1) = -0.035f;   // cy ↔ depth: the wall pins the back face
    A(0, 5) = A(5, 0) = 0.012f;    // cx ↔ yaw
    A(1, 2) = A(2, 1) = 0.008f;
    A(2, 5) = A(5, 2) = -0.004f;
    return A;
}

int main()
{
    using rc::countable::VerticalSpan;
    const auto S = some_sigma();
    for (const float extent : {-1.0f, 0.4f})
        for (const float scale : {1.0f, 4.0f})
        {
            const VerticalSpan span{extent};
            const auto Ss = rc::scaled_covariance(S, scale);
            const float a = extent > 0 ? 1.0f : 0.0f;   // ∂z0/∂H
            const Eigen::Vector2f chain{0.001f, 0.002f};
            const float yaw_marg = Ss(5, 5) + 0.05f;
            const auto v = rc::published_pose_cov(Ss, yaw_marg, chain, span);
            const auto b = rc::rtcov::block(v);
            CHECK(b.size() == 36);
            const auto at = [&](int r, int c) { return b[r * 6 + c]; };
            for (int r = 0; r < 6; ++r) for (int c = 0; c < 6; ++c) CHECK(at(r, c) == at(c, r));                   // symmetric
            CHECK(std::abs(at(0, 1) - scale * S(0, 1)) < 1e-7f);                                                    // cx↔cy
            CHECK(std::abs(at(1, 2) - scale * a * S(1, 2)) < 1e-7f);                                                // cy↔z
            CHECK(std::abs(at(0, 5) - scale * S(0, 5)) < 1e-7f and std::abs(at(5, 0) - scale * S(0, 5)) < 1e-7f);   // x↔yaw both triangles
            CHECK(std::abs(at(2, 5) - scale * a * S(2, 5)) < 1e-7f);                                                // z↔yaw
            CHECK(std::abs(at(0, 0) - (scale * S(0, 0) + chain.x())) < 1e-7f);
            CHECK(std::abs(at(2, 2) - scale * a * a * S(2, 2)) < 1e-7f);                                            // var_z = a²var_H
            CHECK(std::abs(at(5, 5) - yaw_marg) < 1e-7f);
            CHECK(at(3, 3) == rc::rtcov::kFlatRollPitchVar and at(3, 0) == 0.0f);                                   // roll/pitch pinned, uncorrelated
            // the reader gives back the room-frame xy block, off-diagonal intact
            const auto xy = rc::rtcov::position_cov_xy(b);
            CHECK(xy.has_value() and std::abs((*xy)(0, 1) - scale * S(0, 1)) < 1e-7f and (*xy)(0, 1) == (*xy)(1, 0));
            // PSD
            Eigen::Matrix<float, 6, 6> M;
            for (int r = 0; r < 6; ++r) for (int c = 0; c < 6; ++c) M(r, c) = at(r, c);
            const float lmin = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXf>(M).eigenvalues().minCoeff();
            CHECK(lmin > -1e-7f);
            // one scale with the size std
            const auto sd = rc::published_size_std(Ss, span);
            CHECK(std::abs(sd[0] * sd[0] - scale * S(3, 3)) < 1e-6f and std::abs(sd[1] * sd[1] - scale * S(4, 4)) < 1e-6f);
        }
    // 1b. a resting body (OF1): z = the support top b̄, not a DOF of θ ⇒ var_z = scale·σ_b², no θ cross-term
    for (const float scale : {1.0f, 4.0f})
    {
        VerticalSpan span{};
        span.rests = true; span.base_m = 0.74f; span.base_var = 0.0009f;
        const auto b = rc::rtcov::block(rc::published_pose_cov(rc::scaled_covariance(S, scale), S(5, 5), Eigen::Vector2f::Zero(), span, scale));
        CHECK(std::abs(b[2 * 6 + 2] - scale * 0.0009f) < 1e-7f);
        CHECK(b[1 * 6 + 2] == 0.0f and b[2 * 6 + 5] == 0.0f);
    }
    // 2. the wall's anti-correlation survives: the old publisher wrote 0 here
    {
        const auto v = rc::published_pose_cov(S, S(5, 5), Eigen::Vector2f::Zero(), VerticalSpan{});
        CHECK(v.xyz(0, 1) == S(0, 1));
        auto b = rc::rtcov::block(rc::published_pose_cov(S, S(5, 5), Eigen::Vector2f::Zero(), VerticalSpan{}));
        CHECK(b[1 * 6 + 5] == S(1, 5));
    }
    // a malformed block is refused, not guessed
    CHECK(not rc::rtcov::position_cov_xy(std::vector<float>(35, 0.f)).has_value());
    { auto b = rc::rtcov::block(rc::rtcov::Se3Var{}); b[0] = -1.f; CHECK(not rc::rtcov::position_cov_xy(b).has_value()); }
    std::printf(bad == 0 ? "ALL PASS\n" : "FAILURES\n");
    return bad == 0 ? 0 : 1;
}
