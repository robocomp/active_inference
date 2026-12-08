// test_door_slide_prior — DU1 round 1 regression: the leaf-angle field's SLIDE PRIOR is the variance of where a sweep sees the
// doorway along the wall, s + b (b = the scan's along-wall registration offset, door_opening_edges.h AlongWallState), NOT
// the aperture's Σ_ss alone. DU1 removed the constant process noise that kept Σ_ss inflated and had been standing in for Pb;
// with Σ_ss alone the field locked the leaf on pf2diag_01 and the crossed-back door ended at P(exists) 0.19.
// Asserts the model's own algebra (fuse_along_wall's H = [1 0 0 1]): var(s + b) = Σ_ss + Pb + 2·cov(s, b); before the offset
// is initialised, b is at its stationary prior σ0², uncorrelated with s; the cross term is held to Cauchy-Schwarz.
#include "../src/door_opening_edges.h"
#include <cmath>
#include <print>

static int fails = 0, checks = 0;
static void check(bool ok, const char* what) { ++checks; if (not ok) ++fails; std::println("  [{}] {}", ok ? "ok" : "FAIL", what); }
static bool near(float a, float b) { return std::abs(a - b) <= 1e-6f * std::max(1.0f, std::abs(b)); }

int main()
{
    const float var_s = 0.03f * 0.03f, Pb = 0.08f * 0.08f, sigma0_sq = 0.1f * 0.1f;
    rc::door::AlongWallState st;
    check(near(rc::door::sweep_slide_var(var_s, st, sigma0_sq), var_s + sigma0_sq),
          "uninitialised offset: Σ_ss + σ0² (b at its stationary prior)");
    check(rc::door::sweep_slide_var(var_s, st, sigma0_sq) > var_s, "the slide prior is WIDER than Σ_ss alone (the DU1 regression)");
    st.init = true; st.Pb = Pb; st.c.setZero();
    check(near(rc::door::sweep_slide_var(var_s, st, sigma0_sq), var_s + Pb), "initialised, uncorrelated: Σ_ss + Pb");
    st.c(0) = -0.5f * std::sqrt(var_s * Pb);
    check(near(rc::door::sweep_slide_var(var_s, st, sigma0_sq), var_s + Pb + 2.0f * st.c(0)), "correlated: Σ_ss + Pb + 2·cov(s,b)");
    st.c(0) = -10.0f;   // outside Cauchy-Schwarz: held to −√(Σ_ss·Pb), so the variance is (σ_s − σ_b)² ≥ 0
    const float v = rc::door::sweep_slide_var(var_s, st, sigma0_sq);
    check(near(v, (0.03f - 0.08f) * (0.03f - 0.08f)) and v >= 0.0f, "cross term held to Cauchy-Schwarz: variance stays ≥ 0");
    std::println("{} / {} checks passed", checks - fails, checks);
    return fails == 0 ? 0 : 1;
}
