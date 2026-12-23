// countable_point_mixture.h — the camera point mixture (box / clutter / wall) shared by every countable object model.
//
// Moved VERBATIM out of CountableBelief (Task 4 of the cylinder plan): the same expressions, the same float / double types, the same
// operation order, so every box number stays bit-identical. The cylinder reuses it with its own box term.
//
// The mixture's three components are u[0]=object, u[1]=clutter, u[2]=wall. Only the OBJECT term differs between models, and the
// caller supplies it in one of the two forms the box already used:
//   SdfTerm{d}     the Gaussian of the signed distance d, exp(−d²/2R)   (no camera origin staged)
//   LogTerm{lb}    the soft-silhouette log density lb = camera_log_box   (a camera origin staged)
// (The brief's single `log_box` argument would have turned the SDF form's float exp(float) into exp(double) rounded to float, which is
// not bit-identical; the two forms are therefore two overloads.)
//
// This header is a leaf (templated on the params and wall types, so it does not include countable_belief.h). The params are passed per call.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <Eigen/Dense>

namespace rc
{
struct SdfTerm { float d; };
struct LogTerm { double lb; };

template <class ParamsT, class WallRefT>
class PointMixtureT
{
public:
    // Holds only the staged wall + outline. The params are passed per call, not held: CountableBelief is copied and moved
    // (a held reference / pointer would keep pointing at the source object's params after a copy).

    void stage(const WallRefT& true_wall, const std::vector<Eigen::Vector2f>& polygon) { wall_ = true_wall; polygon_ = polygon; }
    void clear() { wall_ = WallRefT{}; polygon_.clear(); }
    const WallRefT& wall() const { return wall_; }
    const std::vector<Eigen::Vector2f>& polygon() const { return polygon_; }

    // Prior weight actually available to the wall component this frame: 0 unless a room polygon was pushed AND the
    // feature is on, and never so large that box+clutter lose their mass.
    float wall_component_frac(const ParamsT& P) const
    {
        if (not wall_.ok) return 0.0f;
        const float eps = std::clamp(P.clutter_frac, 0.0f, 0.99f);
        return std::clamp(P.wall_explain_frac, 0.0f, std::max(0.0f, 0.99f - eps));
    }

    // π_wall · N(distance-to-wall-plane; 0, R + σ_wall²), ONE-SIDED. Horizontal offset only — a wall is a vertical
    // plane. dw > 0 is the room interior: the wall explains a point less and less as it stands further in front.
    // dw ≤ 0 is ON or BEYOND the wall, i.e. inside the masonry or outside the room altogether — there the exterior
    // explains the point FULLY (flat at π_wall, no decay), because "beyond the room envelope" is a place the room
    // model already accounts for and no bed of ours can occupy. That one-sidedness is what stops a detection
    // landing outside the layout from ever looking like unexplained evidence for a new bed.
    float wall_component(const ParamsT& P, const Eigen::Vector3f& p, float R, float pw) const
    {
        if (pw <= 0.0f) return 0.0f;
        const float sw  = P.wall_explain_sigma_m + wall_.sigma_m;
        const float Rw  = std::max(1e-9f, R + sw * sw);
        const float dw  = (p.head<2>() - wall_.p).dot(wall_.n);   // signed: >0 into the room
        const float din = std::max(0.0f, dw);                     // outside/on the wall ⇒ fully explained
        return pw * std::exp(-din * din * 0.5f / Rw);
    }

    // Un-normalised mixture components u[0]=box, u[1]=clutter, u[2]=wall, and their sum = the marginal likelihood
    // numerator p(point|model) ∝ Σ_k π_k N(d_k; 0, R). The FREE ENERGY reads −log(sum); the clutter term keeps a
    // far/misfit point at a large real penalty (−log clutter likelihood) rather than silently zeroing the energy.
    // (The wall component is the room's already-inferred surface entering as a COMPETING EXPLANATION; see wall_component.)
    float unnormalized(const ParamsT& P, const Eigen::Vector3f& p, float R, SdfTerm t, std::array<float, 3>& u) const
    {
        const float eps   = std::clamp(P.clutter_frac, 0.0f, 0.99f);
        const float pw    = wall_component_frac(P);
        const float inv2R = 0.5f / std::max(1e-9f, R);
        u[0] = (1.0f - eps - pw) * std::exp(-t.d * t.d * inv2R);
        return rest(P, p, R, eps, pw, inv2R, u);
    }
    float unnormalized(const ParamsT& P, const Eigen::Vector3f& p, float R, LogTerm t, std::array<float, 3>& u) const
    {
        const float eps   = std::clamp(P.clutter_frac, 0.0f, 0.99f);
        const float pw    = wall_component_frac(P);
        const float inv2R = 0.5f / std::max(1e-9f, R);
        u[0] = (1.0f - eps - pw) * float(std::exp(t.lb));
        return rest(P, p, R, eps, pw, inv2R, u);
    }

    template <class Term>
    std::array<float, 3> responsibilities(const ParamsT& P, const Eigen::Vector3f& p, float R, Term t) const
    {
        std::array<float, 3> u{};
        const float sum = unnormalized(P, p, R, t, u);
        if (sum <= 0.0f) { u = {0.0f, 1.0f, 0.0f}; return u; }
        u[0] /= sum; u[1] /= sum; u[2] /= sum;
        return u;
    }

    // One point's −log of the mixture (box + clutter + wall), in double from the float SDF. Its gradient is Σ r_box·(d/R)·∇d — the
    // EM identity, so the responsibilities need not be held fixed.
    double point_energy(const ParamsT& P, const Eigen::Vector3f& p, float R, SdfTerm t) const
    {
        const double Rd  = double(std::max(1e-9f, R));
        const double d   = double(t.d);
        return energy_of(P, p, R, std::exp(-0.5 * d * d / Rd));
    }
    double point_energy(const ParamsT& P, const Eigen::Vector3f& p, float R, LogTerm t) const { return energy_of(P, p, R, std::exp(t.lb)); }

private:
    float rest(const ParamsT& P, const Eigen::Vector3f& p, float R, float eps, float pw, float inv2R, std::array<float, 3>& u) const
    {
        const float cs = P.clutter_scale_m;
        u[1] = eps * std::exp(-cs * cs * inv2R);
        u[2] = wall_component(P, p, R, pw);
        return u[0] + u[1] + u[2];
    }
    double energy_of(const ParamsT& P, const Eigen::Vector3f& p, float R, double box) const
    {
        const double eps = double(std::clamp(P.clutter_frac, 0.0f, 0.99f));
        const double pw  = double(wall_component_frac(P));
        const double cs2 = double(P.clutter_scale_m) * double(P.clutter_scale_m);
        const double Rd  = double(std::max(1e-9f, R));
        const double sum = (1.0 - eps - pw) * box + eps * std::exp(-0.5 * cs2 / Rd) + double(wall_component(P, p, R, float(pw)));
        return -std::log(std::max(1e-300, sum));
    }

        WallRefT wall_{};
    std::vector<Eigen::Vector2f> polygon_;
};
}   // namespace rc
