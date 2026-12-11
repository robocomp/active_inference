// support_mixture_test — OF1 Task 4: the pure support mixture (countable_support_mixture.h).
// Which surface does an object rest on? A soft mixture over {floor, unmodelled surface, support nodes}. The engine path is the
// READOUT over the cumulative beliefs (no recursion):
//   r_k ∝ π_k · p(centre | k) · p(H data | k),   p(centre | node) = mass_k / A_k,   p(centre | floor, unmodelled) = 1 / A_room,
// with π_k = P(rests on k). step() (HMM with hazard, r⁻ = (1−p) r + p π, p = 1 − e^(−λ·dt)) is tested only as the future
// per-observation path. Prior: floor π 0.05; unmodelled π 0.15 at 0.8 ± 0.4 m; table π 0.80 at 0.74 ± 0.03 m, 1.8 × 0.8 m;
// cup own height 0.10 ± 0.03 m. Synthetic room: 5 m × 4 m (A_room 20 m²), containing every centre used below.
// Every expected value is a physical statement (which surface wins), exact arithmetic, or an independent computation in this
// file (brute 2-D quadrature of the footprint, brute 1-D quadrature of the height likelihood, the HMM recursion). No fitted number.
// Run: ./support_mixture_test
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <vector>
#include "countable_support_mixture.h"
#include "countable_support_stager.h"   // Task 8: stage_support, the candidate set's fixed members

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

// The brief's ORIGINAL pass bounds (ruled a plan defect, not asserted): reported, never changed.
#define BRIEF(c) std::printf("  brief bound %-40s %s\n", #c, (c) ? "HOLDS" : "does not hold")

namespace s = rc::countable::support;
using Eigen::Matrix2f; using Eigen::Vector2f;

namespace
{
constexpr std::uint64_t TABLE = 101, TRAY = 202, SHELF = 303;
const Vector2f TABLE_C{1.0f, 2.0f};
constexpr float TABLE_YAW = 0.3f;   // rotated, so the support-frame rotation is exercised

s::Candidate floor_c() { return {s::Kind::floor, 0, 0.0f, 0.0f, Vector2f::Zero(), 0.0f, Vector2f::Zero(), false, 0.05f}; }
s::Candidate unmod_c() { return {s::Kind::unmodelled, 0, 0.8f, 0.4f * 0.4f, Vector2f::Zero(), 0.0f, Vector2f::Zero(), false, 0.15f}; }
s::Candidate table_c() { return {s::Kind::node, TABLE, 0.74f, 0.03f * 0.03f, TABLE_C, TABLE_YAW, Vector2f{0.9f, 0.4f}, false, 0.80f}; }
const s::ClassHeight CUP{0.10f, 0.03f * 0.03f};
constexpr double ROOM_AREA = 5.0 * 4.0;   // synthetic room, m²

// p(centre | k), written in the test from the generative model: node mass over its top area, everywhere components 1 / A_room.
double fp_lik(const s::Candidate& k, const s::Evidence& e)
{
    if (k.kind != s::Kind::node) return 1.0 / ROOM_AREA;
    const double area = k.round ? std::numbers::pi * k.half_extent.x() * k.half_extent.x() : (2.0 * k.half_extent.x()) * (2.0 * k.half_extent.y());
    return s::footprint_prob(k, e.centre, e.centre_cov) / area;
}

Vector2f table_point(float u, float v)   // a point given in the table's own frame
{
    const float c = std::cos(TABLE_YAW), sn = std::sin(TABLE_YAW);
    return TABLE_C + Vector2f{c * u - sn * v, sn * u + c * v};
}

double r_of(const s::State& st, std::uint64_t key)
{
    for (const auto& [k, r] : st.r) if (k == key) return r;
    return -1.0;   // absent
}

bool normalised_finite(const s::State& st)
{
    double sum = 0.0;
    for (const auto& [k, r] : st.r) { if (not std::isfinite(r) or r < 0.0f) return false; sum += r; }
    return std::abs(sum - 1.0) < 1e-5;
}

s::Evidence ev(const Vector2f& c, float sc_var, std::optional<std::pair<float, float>> H)
{
    return {c, sc_var * Matrix2f::Identity(), H};
}

// Brute 2-D midpoint quadrature of N(c, S) over a candidate's footprint, in the candidate's own frame.
double brute_mass(const s::Candidate& k, const Vector2f& c, const Matrix2f& S, bool disc)
{
    const Eigen::Matrix2d Si = S.cast<double>().inverse();
    const double norm = 1.0 / (2.0 * std::numbers::pi * std::sqrt(S.cast<double>().determinant()));
    const double cy = std::cos(k.yaw), sy = std::sin(k.yaw);
    const double ax = k.half_extent.x(), ay = disc ? k.half_extent.x() : k.half_extent.y();
    const int nx = 1200, ny = 1200;
    double m = 0.0;
    for (int i = 0; i < nx; ++i)
        for (int j = 0; j < ny; ++j)
        {
            const double u = -ax + (i + 0.5) * 2.0 * ax / nx, v = -ay + (j + 0.5) * 2.0 * ay / ny;
            if (disc and u * u + v * v > ax * ax) continue;
            const Eigen::Vector2d p{k.centre.x() + cy * u - sy * v, k.centre.y() + sy * u + cy * v};
            const Eigen::Vector2d d = p - c.cast<double>();
            m += norm * std::exp(-0.5 * d.dot(Si * d));
        }
    return m * (2.0 * ax / nx) * (2.0 * ay / ny);
}

std::uint64_t argmax_key(const s::State& st)
{
    return std::ranges::max_element(st.r, {}, &std::pair<std::uint64_t, float>::second)->first;
}

// Independent posterior: r_k ∝ π̂_k L_k, written from the stated formulas, not from readout()/step().
std::vector<double> fresh_posterior(const std::vector<s::Candidate>& cs, const s::Evidence& e)
{
    double psum = 0.0;
    for (const auto& k : cs) psum += k.prior;
    std::vector<double> r;
    double sum = 0.0;
    for (const auto& k : cs) { r.push_back(k.prior / psum * fp_lik(k, e) * s::height_lik(k, CUP, e)); sum += r.back(); }
    for (auto& x : r) x /= sum;
    return r;
}

bool matches(const s::State& st, const std::vector<s::Candidate>& cs, const std::vector<double>& ind)
{
    for (std::size_t i = 0; i < cs.size(); ++i) if (std::abs(r_of(st, s::key_of(cs[i])) - ind[i]) > 1e-5) return false;
    return true;
}

// Brute 1-D quadrature of p(x) = ∫₀^∞ N(h; h̄, σ_h²)/Φ(h̄/σ_h) · N(x − h; 0, s²) dh, x = H̄ − μ_k, s² = σ_k² + σ_H².
double brute_height(double x, double s2, double hbar, double sh2)
{
    const double sh = std::sqrt(sh2), ss = std::sqrt(s2);
    const double hi = std::max(hbar + 14.0 * sh, x + 14.0 * ss), dh = hi / 400000.0;
    const double Z = 0.5 * std::erfc(-hbar / sh / std::numbers::sqrt2);
    double m = 0.0;
    for (int i = 0; i < 400000; ++i)
    {
        const double h = (i + 0.5) * dh;
        m += std::exp(-0.5 * (h - hbar) * (h - hbar) / sh2) / std::sqrt(2.0 * std::numbers::pi * sh2) / Z
             * std::exp(-0.5 * (x - h) * (x - h) / s2) / std::sqrt(2.0 * std::numbers::pi * s2);
    }
    return m * dh;
}

// The prediction-update recursion written out (closed form per step), counting steps until r_floor > 0.5.
int predicted_switch_steps(const std::vector<s::Candidate>& cs, const s::State& start, const s::Evidence& e, double dt, double lambda)
{
    const double p = 1.0 - std::exp(-lambda * dt);
    double psum = 0.0;
    for (const auto& k : cs) psum += k.prior;
    std::vector<double> r, L;
    for (const auto& k : cs)
    {
        r.push_back(r_of(start, s::key_of(k)));
        L.push_back(fp_lik(k, e) * s::height_lik(k, CUP, e));
    }
    for (int n = 1; n <= 10000; ++n)
    {
        double sum = 0.0;
        for (std::size_t i = 0; i < r.size(); ++i) { r[i] = ((1.0 - p) * r[i] + p * cs[i].prior / psum) * L[i]; sum += r[i]; }
        for (auto& x : r) x /= sum;
        if (r[0] > 0.5) return n;   // cs[0] is the floor
    }
    return -1;
}
}  // namespace

int main()
{
    const std::vector<s::Candidate> base{floor_c(), unmod_c(), table_c()};
    constexpr double DT = 0.1, LAMBDA = 0.05;

    // ── cup_on_table: centre at the table centre, top seen at 0.855 ⇒ the table after one step.
    {
        const auto e = ev(TABLE_C, 1e-4f, std::pair{0.855f, 1e-4f});
        const auto st = s::readout(base, CUP, e, ROOM_AREA);
        const auto ind = fresh_posterior(base, e);
        std::printf("cup_on_table: r_table %.6f (independent %.6f) r_floor %.3g r_unm %.4g\n", r_of(st, TABLE), ind[2], r_of(st, s::kFloorKey), r_of(st, s::kUnmodelledKey));
        CHECK(normalised_finite(st));
        CHECK(argmax_key(st) == TABLE);
        CHECK(r_of(st, TABLE) > 0.80);                        // the evidence raised the table above its prior
        CHECK(r_of(st, s::kFloorKey) < 1e-6);                 // a top at 0.855 is ~20 σ from a cup on the floor
        CHECK(matches(st, base, ind));                        // the readout is the stated posterior
        BRIEF(r_of(st, TABLE) > 0.99);
        CHECK(r_of(st, TABLE) > 0.99);   // the brief's bound, unchanged: holds once p(c | k) carries the 1/A_k vs 1/A_room factor
    }
    // ── cup_on_floor_open: 2 m from the table, top at 0.085 ⇒ the floor, base ~ 0.
    {
        const auto e = ev(table_point(2.0f, 0.0f) + Vector2f{0.0f, 1.0f}, 1e-4f, std::pair{0.085f, 1e-4f});
        const auto st = s::readout(base, CUP, e, ROOM_AREA);
        const auto b = s::moment_match(st, base);
        const auto ind = fresh_posterior(base, e);
        std::printf("cup_on_floor_open: r_floor %.6f (independent %.6f) r_unm %.4g b %.3g var %.3g\n", r_of(st, s::kFloorKey), ind[0], r_of(st, s::kUnmodelledKey), b.mean, b.var);
        CHECK(normalised_finite(st));
        CHECK(argmax_key(st) == s::kFloorKey);
        CHECK(r_of(st, s::kFloorKey) > 0.80);                 // from a prior of 0.05
        CHECK(r_of(st, TABLE) < 1e-6);                        // 2 m off the table with a 1 cm centre σ
        CHECK(matches(st, base, ind));
        CHECK(std::abs(b.mean - 0.8 * r_of(st, s::kUnmodelledKey)) < 1e-5);   // b̄ is exactly the unmodelled share × its top
        BRIEF(r_of(st, s::kFloorKey) > 0.99 and b.mean < 1e-3f);
        // NOTE (brief bounds r_floor > 0.99, b̄ < 1e-3): not reachable under the brief's priors. Floor and unmodelled share the
        // same 1/A_room, so the area factor does not separate them; the unmodelled π 0.15 keeps 3.3 %. See task-4-report.md.
    }
    // ── cup_on_floor_under_table: centre INSIDE the table footprint, top at 0.085 ⇒ still the floor (a footprint snap fails).
    {
        const auto e = ev(table_point(0.2f, 0.1f), 1e-4f, std::pair{0.085f, 1e-4f});
        const auto st = s::readout(base, CUP, e, ROOM_AREA);
        std::printf("cup_on_floor_under_table: r_floor %.6f r_table %.3g fp_table %.4f\n", r_of(st, s::kFloorKey), r_of(st, TABLE),
                    s::footprint_prob(table_c(), e.centre, e.centre_cov));
        CHECK(normalised_finite(st));
        CHECK(s::footprint_prob(table_c(), e.centre, e.centre_cov) > 0.999);   // the centre IS inside the table footprint
        CHECK(argmax_key(st) == s::kFloorKey);                                  // ... yet the floor wins
        CHECK(r_of(st, TABLE) < 1e-6);                                          // a snap would have put it on the table
        BRIEF(r_of(st, s::kFloorKey) > 0.99);
        CHECK(matches(st, base, fresh_posterior(base, e)));
        CHECK(std::abs(r_of(st, s::kFloorKey) - fresh_posterior(base, ev(table_point(2.0f, 0.0f) + Vector2f{0.0f, 1.0f}, 1e-4f, std::pair{0.085f, 1e-4f}))[0]) < 1e-5);   // = the open-floor case
    }
    // ── tray_on_table: a tray (top 0.77 ± 0.005, 0.4 × 0.3) on the table; the cup's top at 0.87.
    // The tray's prior is the same node prior as the table's (no candidate is favoured a priori).
    {
        auto cs = base;
        cs.push_back({s::Kind::node, TRAY, 0.77f, 0.005f * 0.005f, table_point(0.3f, 0.0f), TABLE_YAW, Vector2f{0.2f, 0.15f}, false, 0.80f});
        const auto e = ev(table_point(0.3f, 0.0f), 1e-4f, std::pair{0.87f, 0.005f * 0.005f});
        const auto st = s::readout(cs, CUP, e, ROOM_AREA);
        const auto b = s::moment_match(st, cs);
        const auto ind = fresh_posterior(cs, e);
        double b_ind = 0.0;
        for (std::size_t i = 0; i < cs.size(); ++i) b_ind += ind[i] * cs[i].top_mean;
        std::printf("tray_on_table: r_tray %.4f r_table %.4f r_unm %.4g  b %.4f (independent %.4f)  |b-0.77| %.4f\n",
                    r_of(st, TRAY), r_of(st, TABLE), r_of(st, s::kUnmodelledKey), b.mean, b_ind, std::abs(b.mean - 0.77f));
        CHECK(normalised_finite(st));
        CHECK(argmax_key(st) == TRAY);
        CHECK(std::abs(b.mean - b_ind) < 1e-5);                       // the step is the stated posterior
        CHECK(std::abs(b.mean - 0.77f) < std::abs(b.mean - 0.74f));    // closer to the tray than to the table
        BRIEF(std::abs(b.mean - 0.77f) < 0.01f);
        CHECK(std::abs(b.mean - 0.77f) < 0.01f);   // the brief's bound, unchanged. The HEIGHT cannot split the 3 cm gap (own-height σ
        // 3 cm); what decides is the Occam factor: a centre inside both is 12× likelier under the 0.12 m² tray than the 1.44 m² table.
    }
    // ── negative_own_height: a surface 0.65 m above the seen top (own height would be −0.65 m, ~50 σ) has a likelihood below
    // anything a double holds — stated in the log domain (finite, < −700), so the check does not lean on underflow and shows it
    // is a continuous value, not a gate. A surface just above the top but with a large σ still has positive likelihood.
    {
        const s::Candidate shelf{s::Kind::node, SHELF, 1.5f, 0.005f * 0.005f, TABLE_C, 0.0f, Vector2f{0.5f, 0.2f}, false, 0.8f};
        const s::Candidate vague{s::Kind::node, SHELF, 0.9f, 0.2f * 0.2f, TABLE_C, 0.0f, Vector2f{0.5f, 0.2f}, false, 0.8f};
        const auto e = ev(TABLE_C, 1e-4f, std::pair{0.855f, 1e-4f});
        const double ls = s::log_height_lik(shelf, CUP, e);
        std::printf("negative_own_height: log lik(shelf 1.5) %.1f  lik(vague 0.9 ± 0.2) %.3g\n", ls, s::height_lik(vague, CUP, e));
        CHECK(std::isfinite(ls) and ls < -700.0);
        CHECK(s::log_height_lik(shelf, CUP, ev(TABLE_C, 1e-4f, std::pair{1.40f, 1e-4f})) < s::log_height_lik(shelf, CUP, ev(TABLE_C, 1e-4f, std::pair{1.45f, 1e-4f})));   // monotone: closer ⇒ likelier
        CHECK(s::height_lik(vague, CUP, e) > 0.0);
    }
    // ── no_height_evidence: H nullopt ⇒ height term 1, r = prior × footprint, renormalised. Centre on the table's long edge
    // so the table's footprint is ~0.5 and the check is not trivially the prior.
    {
        const auto e = ev(table_point(0.0f, 0.4f), 0.05f * 0.05f, std::nullopt);
        const auto st = s::readout(base, CUP, e, ROOM_AREA);
        const double ft = s::footprint_prob(table_c(), e.centre, e.centre_cov);
        const double A_table = 1.8 * 0.8;
        const double z = 0.05 / ROOM_AREA + 0.15 / ROOM_AREA + 0.80 * ft / A_table;
        std::printf("no_height_evidence: fp_table %.4f r_table %.5f expect %.5f\n", ft, r_of(st, TABLE), 0.80 * ft / A_table / z);
        CHECK(s::height_lik(table_c(), CUP, e) == 1.0);
        CHECK(normalised_finite(st));
        CHECK(std::abs(r_of(st, TABLE) - 0.80 * ft / A_table / z) < 1e-6);
        CHECK(std::abs(r_of(st, s::kFloorKey) - 0.05 / ROOM_AREA / z) < 1e-6);
        CHECK(std::abs(r_of(st, s::kUnmodelledKey) - 0.15 / ROOM_AREA / z) < 1e-6);
        CHECK(std::abs(ft - 0.5) < 0.01);
    }
    // ── huge_centre_cov (Review Focus 3): Sc = 25·I ⇒ finite, normalised, the table's footprint = the brute Gaussian mass of its
    // rectangle. With xy saying nothing, p(c | table) = mass/A_table → the Gaussian density at the table (1/(2π·25) ≈ 0.0064)
    // falls below 1/A_room (0.05): the position alone moves mass AWAY from the table towards floor and unmodelled, smoothly.
    {
        const Vector2f c = table_point(0.3f, 0.2f);
        const auto e0 = ev(c, 25.0f, std::nullopt);
        const auto st0 = s::readout(base, CUP, e0, ROOM_AREA);
        std::printf("huge_centre_cov (no H): r_table %.4f (prior 0.80) r_unm %.4f r_floor %.4f\n", r_of(st0, TABLE), r_of(st0, s::kUnmodelledKey), r_of(st0, s::kFloorKey));
        CHECK(normalised_finite(st0));
        CHECK(r_of(st0, TABLE) < 0.80 and r_of(st0, s::kUnmodelledKey) > 0.15 and r_of(st0, s::kFloorKey) > 0.05);
        CHECK(matches(st0, base, fresh_posterior(base, e0)));
        const auto e = ev(c, 25.0f, std::pair{0.855f, 1e-4f});
        const auto st = s::readout(base, CUP, e, ROOM_AREA);
        const double fp = s::footprint_prob(table_c(), c, e.centre_cov), br = brute_mass(table_c(), c, e.centre_cov, false);
        std::printf("huge_centre_cov: fp %.6f brute %.6f  r_table %.4f r_unm %.4f r_floor %.3g\n", fp, br, r_of(st, TABLE), r_of(st, s::kUnmodelledKey), r_of(st, s::kFloorKey));
        CHECK(normalised_finite(st));
        CHECK(std::isfinite(fp) and std::abs(fp - br) < 1e-3);
        CHECK(matches(st, base, fresh_posterior(base, e)));
    }
    // ── round footprint: a disc (obj_shape round), checked against brute quadrature; a near-edge point with a tiny σ ≈ 1/2.
    {
        const s::Candidate disc{s::Kind::node, TABLE, 0.74f, 9e-4f, Vector2f{0.0f, 0.0f}, 0.0f, Vector2f{0.5f, 0.5f}, true, 0.8f};
        const Vector2f c{0.4f, 0.1f};
        const Matrix2f S = 0.2f * 0.2f * Matrix2f::Identity();
        const double fp = s::footprint_prob(disc, c, S), br = brute_mass(disc, c, S, true);
        const double edge = s::footprint_prob(disc, Vector2f{0.5f, 0.0f}, 1e-6f * Matrix2f::Identity());
        const double far = s::footprint_prob(disc, Vector2f{50.0f, 0.0f}, 1e-6f * Matrix2f::Identity());
        std::printf("round_footprint: fp %.6f brute %.6f  edge %.5f  far %.3g\n", fp, br, edge, far);
        CHECK(std::abs(fp - br) < 1e-3);
        CHECK(std::abs(edge - 0.5) < 1e-2);
        CHECK(std::isfinite(far) and far >= 0.0 and far < 1e-12);
    }
    // ── candidate_vanishes (Review Focus 2): the table held 0.99 and its node is gone ⇒ same update renormalises over the rest.
    {
        const s::State prev{{{TABLE, 0.99f}, {s::kFloorKey, 0.005f}, {s::kUnmodelledKey, 0.005f}}};
        const std::vector<s::Candidate> rest{floor_c(), unmod_c()};
        const auto st = s::step(prev, rest, CUP, ev(TABLE_C, 1e-4f, std::pair{0.855f, 1e-4f}), DT, LAMBDA, ROOM_AREA);
        const auto b = s::moment_match(st, rest);
        std::printf("candidate_vanishes: r_floor %.3g r_unm %.4f b %.4f var %.4f\n", r_of(st, s::kFloorKey), r_of(st, s::kUnmodelledKey), b.mean, b.var);
        CHECK(normalised_finite(st));
        CHECK(st.r.size() == 2 and r_of(st, TABLE) < 0.0);
        CHECK(std::isfinite(b.mean) and std::isfinite(b.var) and b.mean >= 0.0f and b.mean <= 0.8f + 1e-6f);
        CHECK(r_of(st, s::kUnmodelledKey) > r_of(st, s::kFloorKey));   // a top at 0.855 is not a cup on the floor
    }
    // ── hazard_switch_timing: steady on the table, then the cup is seen off it, on the floor, every 0.1 s at λ = 0.05/s.
    // (a) the brief's sharp evidence (σ_H 1 cm, Sc 1 cm); (b) weak evidence (σ_H 0.3 m, the centre 0.3 m outside the edge with
    // Sc 0.3 m) so that the hazard and the likelihood ratio set a multi-step switch. The step count must equal the recursion's ±1.
    {
        s::State st;
        for (int i = 0; i < 50; ++i) st = s::step(st, base, CUP, ev(TABLE_C, 1e-4f, std::pair{0.855f, 1e-4f}), DT, LAMBDA, ROOM_AREA);
        std::printf("hazard: steady r_table %.6f\n", r_of(st, TABLE));
        CHECK(r_of(st, TABLE) > 0.99);
        const std::vector<s::Evidence> switches{ev(table_point(2.0f, 0.0f) + Vector2f{0.0f, 1.0f}, 1e-4f, std::pair{0.085f, 1e-4f}),
                                                ev(table_point(0.0f, 0.7f), 0.09f, std::pair{0.085f, 0.09f})};
        for (std::size_t j = 0; j < switches.size(); ++j)
        {
            const int pred = predicted_switch_steps(base, st, switches[j], DT, LAMBDA);
            s::State x = st;
            int n = 0;
            while (r_of(x, s::kFloorKey) <= 0.5 and n < 10000) { x = s::step(x, base, CUP, switches[j], DT, LAMBDA, ROOM_AREA); ++n; CHECK(normalised_finite(x)); }
            std::printf("hazard_switch_timing (%c): steps %d predicted %d\n", j == 0 ? 'a' : 'b', n, pred);
            CHECK(pred > 0 and std::abs(n - pred) <= 1);
            if (j == 1) CHECK(pred > 1);   // the weak case really exercises the recursion
        }
    }
    // ── readout_is_idempotent (ruling 2): the beliefs are cumulative, so the support posterior is a readout. N calls on the same
    // belief return the IDENTICAL r, equal to the stated posterior; the tray case keeps its one-reading value (no drift to 1).
    {
        auto cs = base;
        cs.push_back({s::Kind::node, TRAY, 0.77f, 0.005f * 0.005f, table_point(0.3f, 0.0f), TABLE_YAW, Vector2f{0.2f, 0.15f}, false, 0.80f});
        const auto e = ev(table_point(0.3f, 0.0f), 1e-4f, std::pair{0.87f, 0.005f * 0.005f});
        const auto first = s::readout(cs, CUP, e, ROOM_AREA);
        bool identical = true;
        s::State last;
        for (int i = 0; i < 100; ++i) { last = s::readout(cs, CUP, e, ROOM_AREA); identical = identical and last.r == first.r; }
        std::printf("readout_is_idempotent: r_tray %.4f after 1 and %.4f after 100 calls, identical %d\n", r_of(first, TRAY), r_of(last, TRAY), int(identical));
        CHECK(normalised_finite(first));
        CHECK(identical);
        CHECK(matches(first, cs, fresh_posterior(cs, e)));
        CHECK(argmax_key(last) == TRAY);
        // The no-drift statement without a fitted bound: the value of ONE cumulative reading is preserved exactly, while the
        // (mis)use of step() on the same cumulative evidence would chain it towards the tray — the double count readout() removes.
        s::State chained;
        for (int i = 0; i < 100; ++i) chained = s::step(chained, cs, CUP, e, DT, LAMBDA, ROOM_AREA);
        std::printf("  step() misfed the same cumulative evidence 100x: r_tray %.4f (the double count)\n", r_of(chained, TRAY));
        CHECK(r_of(last, TRAY) == r_of(first, TRAY) and r_of(last, TABLE) == r_of(first, TABLE));
        CHECK(r_of(chained, TRAY) > r_of(last, TRAY));
        const auto gone = s::readout(std::span(base).first(2), CUP, ev(TABLE_C, 1e-4f, std::pair{0.855f, 1e-4f}), ROOM_AREA);   // table vanished
        CHECK(normalised_finite(gone) and gone.r.size() == 2 and r_of(gone, TABLE) < 0.0);
        CHECK(s::readout({}, CUP, e, ROOM_AREA).r.empty());
    }
    // ── height_lik_vs_quadrature (I2): the closed form against brute 1-D quadrature of its defining integral, on cases with
    // x < 0, asymmetric variances (broad surface σ_k vs tight class σ_h and the reverse), heavy truncation (h̄ ≈ σ_h).
    {
        struct Case { const char* name; float top, top_var, H, H_var, hbar, h_var; };
        const Case cases[] = {
            {"cup on table",          0.74f, 9e-4f,  0.855f, 1e-4f, 0.10f, 9e-4f},
            {"x < 0, broad surface",  0.74f, 0.04f,  0.70f,  1e-4f, 0.10f, 9e-4f},
            {"tight surface, broad H", 0.74f, 1e-6f, 0.80f,  1.6e-3f, 0.10f, 9e-4f},
            {"heavy truncation",      0.74f, 4e-4f,  0.76f,  1e-4f, 0.05f, 2.5e-3f},
            {"broad class, x < 0",    0.50f, 1e-4f,  0.45f,  4e-4f, 0.20f, 0.04f},
        };
        for (const auto& c : cases)
        {
            const s::Candidate k{s::Kind::node, TABLE, c.top, c.top_var, TABLE_C, 0.0f, Vector2f{0.5f, 0.5f}, false, 0.8f};
            const double lik = s::height_lik(k, s::ClassHeight{c.hbar, c.h_var}, ev(TABLE_C, 1e-4f, std::pair{c.H, c.H_var}));
            const double br = brute_height(double(c.H) - c.top, double(c.top_var) + c.H_var, c.hbar, c.h_var);
            std::printf("height_lik_vs_quadrature %-24s closed %.9g brute %.9g rel %.2g\n", c.name, lik, br, std::abs(lik - br) / br);
            CHECK(br > 0.0 and std::abs(lik - br) / br < 1e-6);
        }
    }
    // ── moment_match: r {0.5, 0.5}, μ {0, 0.75}, var {0, 9e-4}.
    {
        const std::vector<s::Candidate> cs{floor_c(), {s::Kind::node, TABLE, 0.75f, 9e-4f, TABLE_C, 0.0f, Vector2f{0.9f, 0.4f}, false, 0.8f}};
        const s::State st{{{s::kFloorKey, 0.5f}, {TABLE, 0.5f}}};
        const auto b = s::moment_match(st, cs);
        std::printf("moment_match: b %.6f var %.8f (expect 0.375, %.8f)\n", b.mean, b.var, 0.5 * 9e-4 + 0.140625);
        CHECK(std::abs(b.mean - 0.375f) < 1e-6f);
        CHECK(std::abs(b.var - (0.5f * 9e-4f + 0.140625f)) < 1e-6f);
    }

    // ── Task 8: the pure staging step the agent runs before every belief update (countable_support_stager.h).
    // stage_support = readout (over the cumulative beliefs, no recursion) → moment match → the proto span with its base set.
    {
        const auto e = ev(TABLE_C, 1e-4f, std::pair{0.855f, 1e-4f});
        s::State st;
        rc::countable::VerticalSpan proto{-1.0f, true, 0.0f, 0.0f};   // the rests_on birth span (base 0, var 0)
        const auto span = s::stage_support(st, base, CUP, e, ROOM_AREA, proto);
        const auto b = s::moment_match(s::readout(base, CUP, e, ROOM_AREA), base);
        std::printf("stage_support cup_on_table: base %.6f var %.9g (moment match %.6f %.9g) rests %d extent %.1f\n",
                    span.base_m, span.base_var, b.mean, b.var, int(span.rests), span.extent_m);
        CHECK(std::abs(span.base_m - 0.74f) < 1e-3f);           // the table's published top
        CHECK(std::abs(span.base_var - b.var) < 1e-6f);         // the moment-matched variance
        CHECK(span.rests and span.rests_on() and span.extent_m == proto.extent_m);   // the proto's kind is kept
        CHECK(r_of(st, TABLE) == r_of(s::readout(base, CUP, e, ROOM_AREA), TABLE));   // st holds the readout
        // Staging twice on the same beliefs is the same span (a readout, not a filter: nothing is carried between ticks).
        const auto again = s::stage_support(st, base, CUP, e, ROOM_AREA, span);
        CHECK(again.base_m == span.base_m and again.base_var == span.base_var);
        // Prior-only staging (no H data: before the first update) on the table's footprint still puts the base on the table.
        s::State st0;
        const auto pre = s::stage_support(st0, base, CUP, ev(TABLE_C, 1e-2f, std::nullopt), ROOM_AREA, proto);
        std::printf("stage_support prior-only on the table: base %.4f sd %.4f r_table %.4f\n", pre.base_m, std::sqrt(pre.base_var), r_of(st0, TABLE));
        CHECK(argmax_key(st0) == TABLE and pre.base_m > 0.5f);
        // No candidate at all (the caller always passes the floor; stated for the degenerate input): the floor base.
        s::State none;
        const auto z = s::stage_support(none, std::span<const s::Candidate>{}, CUP, e, ROOM_AREA, proto);
        CHECK(none.r.empty() and z.base_m == 0.0f and z.base_var == 0.0f);
    }
    // ── Task 8: the candidate set's fixed members and priors from the manifest block (the of1_cup fixture's numbers).
    {
        rc::manifest::SupportBlock sb;
        sb.on = {"table", "cabinet", "nightstand", "desk"};
        sb.floor_prior = 0.05f; sb.unmodelled_prior = 0.15f;
        sb.unmodelled_mean_m = 0.80f; sb.unmodelled_sd_m = 0.40f;
        sb.own_height_mean_m = 0.10f; sb.own_height_sd_m = 0.03f;
        sb.room_area_prior_m2 = 25.0f;
        const auto f = s::floor_candidate(sb), u = s::unmodelled_candidate(sb);
        CHECK(f.kind == s::Kind::floor and f.top_mean == 0.0f and f.top_var == 0.0f and f.prior == 0.05f);
        CHECK(u.kind == s::Kind::unmodelled and u.top_mean == 0.80f and std::abs(u.top_var - 0.16f) < 1e-7f and u.prior == 0.15f);
        // P(rests on SOME table) = 0.2 = (1 − 0.05 − 0.15)/4, shared by the tables present: two tables ⇒ 0.1 each.
        CHECK(std::abs(s::node_prior(sb, 1) - 0.2f) < 1e-7f);
        CHECK(std::abs(s::node_prior(sb, 2) - 0.1f) < 1e-7f);
        const auto ch = s::class_height(sb);
        CHECK(ch.mean == 0.10f and std::abs(ch.var - 0.0009f) < 1e-9f);
        // The room's area: the outline's (shoelace), else the manifest's documented prior, flagged as defaulted.
        const std::vector<Vector2f> room{{0, 0}, {5, 0}, {5, 4}, {0, 4}};
        const auto a = s::room_area(room, sb), d = s::room_area({}, sb);
        std::printf("room_area: outline %.3f (defaulted %d) none %.3f (defaulted %d)\n", a.m2, int(a.defaulted), d.m2, int(d.defaulted));
        CHECK(std::abs(a.m2 - 20.0) < 1e-6 and not a.defaulted);
        CHECK(std::abs(d.m2 - 25.0) < 1e-6 and d.defaulted);
    }

    std::printf(bad ? "support_mixture_test: %d FAILED\n" : "support_mixture_test: all passed\n", bad);
    return bad ? 1 : 0;
}
