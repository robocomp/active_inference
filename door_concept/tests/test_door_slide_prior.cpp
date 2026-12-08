// test_door_slide_prior — DU1 round 1 regression: the leaf-angle field's SLIDE PRIOR is the variance of where a sweep sees the
// doorway along the wall, s + b (b = the scan's along-wall registration offset, door_opening_edges.h AlongWallState), NOT
// the aperture's Σ_ss alone. DU1 removed the constant process noise that kept Σ_ss inflated and had been standing in for Pb;
// with Σ_ss alone the field locked the leaf on pf2diag_01 and the crossed-back door ended at P(exists) 0.19.
// Asserts the model's own algebra (fuse_along_wall's H = [1 0 0 1]): var(s + b) = Σ_ss + Pb + 2·cov(s, b); before the offset
// is initialised, b is at its stationary prior σ0², uncorrelated with s; the cross term is held to Cauchy-Schwarz.
#include "../src/door_slide_prior.h"
#include <fstream>
#include <sstream>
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
    // The function door_fit uses: a fitted door (σ_s 3 cm) whose offset is carried (Pb = (8 cm)²) gets the WIDER prior.
    {
        rc::DoorBeliefParams p;
        p.wall_O = {-2, 0}; p.wall_u = {1, 0}; p.prior_s_std = 0.03f;
        rc::DoorFitState inst;
        inst.ai2_belief = rc::DoorBelief({2.0f, 1.0f, 2.1f}, p);
        inst.along_wall.init = true; inst.along_wall.Pb = Pb; inst.along_wall.c.setZero();
        const float vs = inst.ai2_belief.covariance()(0, 0);
        const float sg = rc::door::field_slide_sigma(inst, std::nullopt, 0.0f);
        check(near(sg * sg, vs + Pb), "field_slide_sigma (what door_fit sets nz.lat_sigma from) = sqrt(Σ_ss + Pb)");
    }
    // …and door_fit really sets the field's slide prior from it (a source check: the call is the contract).
    {
        std::ifstream f(DOOR_FIT_CPP);
        std::stringstream ss; ss << f.rdbuf();
        const std::string src = ss.str();
        check(src.find("nz.lat_sigma = rc::door::field_slide_sigma(") != std::string::npos,
              "door_fit.cpp sets nz.lat_sigma from rc::door::field_slide_sigma (sweep_slide_var)");
    }
    std::println("{} / {} checks passed", checks - fails, checks);
    return fails == 0 ? 0 : 1;
}
