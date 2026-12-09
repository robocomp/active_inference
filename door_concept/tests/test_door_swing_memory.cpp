// DS1 (2026-12-09): a door's leaf SWING must not flip on correlated live views, and memory must not double-count a face.
//
// tour1w_p2, door_21 (DOOR_0, opens INTO room_1 in the world):
//   · pass 2, room_1: 42 approach views of an ajar / near-shut leaf pooled the swing from the remembered +26.9 nats to −0.2
//     (door_concept.log :3326 "SWING FLIPPED … 42 viewpoints"), ~2.8 nats a viewpoint, each at its own aliasing bound ε_v. The
//     views are not independent: every one compares the two swings through ONE leaf-plane depth and ONE wall registration.
//   · that face (P(into room_1)=0.11) was archived; the ltsm recall read the NEAR face first (door_leaf_memory.h
//     recall_leaf_probs) and ignored the far face's correct 27.6-nat record of the same binary, and door_concept then ADDED the
//     recalled 2.1 nats to the 2.1 the restored place row had already given it (4.21: one statement counted twice).
//
// What is checked, each against a CONTROL that runs the pre-DS1 rule on the same input (the control must show the defect —
// "fails before" — and the model must not — "passes after"). Truths are never the prior:
//   (1) correlated ajar-leaf views (φ 25°, field 4 nats/frame for the wrong swing, 42 viewpoints, the views' shared geometry
//       σ_c² = 0.0132 m² — the common_var the pf2diag_01 replay logged on DOOR_0's first frames) do NOT overturn a strong
//       opposite memory (26.9 nats);
//   (2) … and they DO move a weak one (2 nats);
//   (3) a genuinely re-hung door (the opposite swing, wide open at 80°: the two swings' leaves ~1 m apart, ≫ σ_c) seen over many
//       views DOES flip a strong memory;
//   (4) a frame whose walls hide the leaf under BOTH swings carries no swing evidence (the DS1 (c) visibility);
//   (5) the two faces of one passage recall the SAME signed swing (the tour1 records: room_1 face 0.11, room_3 face 27.6 nats
//       out of room_3), and a passage written through one face is read identically through the other;
//   (6) a recall arriving after a restored row REPLACES the carried memory term (2.1 nats stays 2.1 + live views, not 4.21).
//
// Run (built by tests/CMakeLists.txt): from door_concept/, ./tests/build/test_door_swing_memory  (SWING_TRACE=1 per frame)
#include <cmath>
#include <cstdlib>
#include <format>
#include <numbers>
#include <optional>
#include <print>
#include <string>
#include <vector>

#include "door_belief.h"
#include "door_leaf_channel.h"
#include "door_leaf_memory.h"

static int g_fail = 0;
static void check(bool ok, const std::string& what)
{
    std::print("  [{}] {}\n", ok ? "PASS" : "FAIL", what);
    if (not ok) ++g_fail;
}

constexpr float PHI_MIN = 0.0f, PHI_MAX = 2.0944f;
constexpr int   NSTEP = 25;
using Curve = std::vector<std::pair<float, float>>;
static float grid(int k) { return PHI_MIN + (PHI_MAX - PHI_MIN) * float(k) / float(NSTEP - 1); }
static Curve peaked(float phi0, float offset, float sd = 0.10f)
{
    Curve c;
    for (int k = 0; k < NSTEP; ++k) { const float z = (grid(k) - phi0) / sd; c.emplace_back(grid(k), -0.5f * z * z - offset); }
    return c;
}
static rc::DoorBelief make_belief(float swing)
{
    rc::DoorBeliefParams p;
    p.wall_O = {-2, 0}; p.wall_u = {1, 0}; p.thickness = 0.05f; p.floor_z = 0;
    p.leaf = {0, rc::door::HingeSide::Far, swing};
    return rc::DoorBelief({2.0f, 1.0f, 2.1f}, p);   // the opening is x in [0, 1] on the wall y = 0; swing +1 opens toward +y
}
struct Door
{
    rc::door::LeafChannel ch;
    float hinge_llr = 12.0f, swing_llr = 0.0f, phi_est = 0.0f, phi_sigma = 0.05f;
};
// One frame from the field: all four hypotheses scored, `field_side` F nats above the other swing, the leaf at phi0.
static rc::door::LeafChannelInput frame(float believed, float field_side, float F, float phi0, const Eigen::Vector2f& sensor,
                                        float dt, double common_var, double visibility = 1.0)
{
    const float H = 12.0f;   // the hinge is not in question
    const float off_believed = believed == field_side ? 0.0f : F;
    rc::door::LeafChannelInput in;
    in.bb = peaked(phi0, off_believed); in.ob = peaked(phi0, off_believed + H);
    in.bs = peaked(phi0, F - off_believed); in.os = peaked(phi0, F - off_believed + H);
    in.have_sensor = true; in.sensor = sensor; in.dt = dt;
    in.phi_min = PHI_MIN; in.phi_max = PHI_MAX; in.nstep = NSTEP;
    in.view_rad = 0.03f;   // the sensor's arc below moves ~3.6° a step: each step a new viewpoint
    in.common_var = common_var;
    in.swing_visibility = visibility;
    return in;
}
// `views` viewpoints on an arc of radius 2 m about the opening on the +y side (the side swing +1 opens to), `frames` frames each.
// Returns the pooled log-odds of swing +1 (absolute) at the end; `n_views` the ledger's viewpoint count.
static double run(float memory_plus_llr, float field_side, float F, float phi0, double common_var, int views, int frames,
                  std::size_t& n_views, const char* tag)
{
    auto b = make_belief(memory_plus_llr >= 0.0f ? 1.0f : -1.0f);
    Door d;
    d.swing_llr = std::abs(memory_plus_llr);
    d.phi_est = phi0;
    bool first = true;
    for (int v = 0; v < views; ++v)
    {
        const double a = (15.0 + 150.0 * double(v) / double(views - 1)) * std::numbers::pi / 180.0;
        const Eigen::Vector2f s(0.5f + 2.0f * float(std::cos(a)), 2.0f * float(std::sin(a)));
        for (int f = 0; f < frames; ++f)
        {
            const auto in = frame(b.params().leaf.swing, field_side, F, phi0, s, first ? std::numeric_limits<float>::infinity() : 0.1f,
                                  common_var);
            first = false;
            const auto r = rc::door::leaf_channel_step(d.ch, b, d.hinge_llr, d.swing_llr, d.phi_est, d.phi_sigma, in);
            if (std::getenv("SWING_TRACE"))
                std::print("    {} v{:02} f{} swing {:+.0f} llr(+) {:+.2f} frame {:+.2f} sep2 {:.3f}\n", tag, v, f,
                           b.params().leaf.swing, d.ch.swing.llr(), r.frame_swing, r.frame_sep2);
        }
    }
    n_views = d.ch.views.views.size();
    return d.ch.swing.llr();
}

// The pre-DS1 recall: the near face first, the far face (complemented) only when the near has nothing.
static std::optional<rc::door::leafmem::LeafProbs> recall_near_first(const rc::door::leafmem::LeafAttrs& near_face,
                                                                     const rc::door::leafmem::LeafAttrs& far_face)
{
    namespace lm = rc::door::leafmem;
    const auto known = [](const lm::LeafAttrs& a) {
        return (a.first.has_value() or a.second.has_value()) and (a.first.value_or(0.5f) != 0.5f or a.second.value_or(0.5f) != 0.5f);
    };
    if (known(near_face)) return lm::LeafProbs{near_face.first.value_or(0.5f), near_face.second.value_or(0.5f)};
    if (known(far_face)) return lm::LeafProbs{lm::other_face_into_room(far_face.first.value_or(0.5f)),
                                              lm::other_face_hinge_plus(far_face.second.value_or(0.5f), true)};
    return std::nullopt;
}

int main()
{
    namespace lm = rc::door::leafmem;
    constexpr double kCommonVar = 0.0132;   // m²: leaf_depth_sd² + wall_depth_sd² on DOOR_0's first frames (pf2diag_01 replay)
    constexpr float kAjar = 0.436f;         // 25°
    constexpr float kOpen = 1.396f;         // 80°
    std::size_t nv = 0;

    std::print("(1) correlated ajar-leaf views against a STRONG memory (+26.9 nats, truth +1; field says -1 by 4 nats a frame)\n");
    {
        const double ctl = run(26.9f, -1.0f, 4.0f, kAjar, 0.0, 42, 2, nv, "ctl");
        check(nv == 42, std::format("42 viewpoints ({})", nv));
        check(ctl < 0.0, std::format("CONTROL (views independent, the pre-DS1 pool): overturned, llr(+) {:+.2f}", ctl));
        const double ds1 = run(26.9f, -1.0f, 4.0f, kAjar, kCommonVar, 42, 2, nv, "ds1");
        check(ds1 > 0.0, std::format("DS1 (shared geometry marginalised): the memory stands, llr(+) {:+.2f}", ds1));
        check(ds1 < 26.9, std::format("… and the views still count against it ({:+.2f} < 26.9)", ds1));
    }

    std::print("(2) the same views against a WEAK memory (+2 nats)\n");
    {
        const double ds1 = run(2.0f, -1.0f, 4.0f, kAjar, kCommonVar, 42, 2, nv, "weak");
        check(ds1 < 2.0 - 1.0, std::format("DS1: the weak memory is moved by more than a nat, llr(+) {:+.2f}", ds1));
    }

    std::print("(3) a genuinely RE-HUNG door: strong memory +26.9, the leaf now swings -1, seen wide open (80°) from many views\n");
    {
        const double ds1 = run(26.9f, -1.0f, 4.0f, kOpen, kCommonVar, 42, 2, nv, "rehung");
        check(ds1 < 0.0, std::format("DS1: the swing flips to -1, llr(+) {:+.2f}", ds1));
    }

    std::print("(4) a frame whose walls hide the leaf under both swings carries no swing evidence\n");
    {
        auto b = make_belief(1.0f);
        Door d; d.swing_llr = 5.0f; d.phi_est = kOpen;
        const auto in = frame(1.0f, -1.0f, 4.0f, kOpen, {3.0f, -1.0f}, std::numeric_limits<float>::infinity(), kCommonVar, 0.0);
        const auto r = rc::door::leaf_channel_step(d.ch, b, d.hinge_llr, d.swing_llr, d.phi_est, d.phi_sigma, in);
        check(r.frame_swing == 0.0 and std::abs(d.ch.swing.llr() - 5.0) < 1e-9,
              std::format("visibility 0: frame {:+.3f}, llr(+) {:+.3f} unchanged", r.frame_swing, d.ch.swing.llr()));
        // the visibility of the walls, from the geometry: a sensor behind the wall beside the opening sees neither leaf
        rc::door::Aperture ap; ap.wall_O = {-2, 0}; ap.wall_u = {1, 0}; ap.s = 2.0f; ap.w = 1.0f;
        const rc::door::LeafState lp{kOpen, rc::door::HingeSide::Far, +1.0f}, lmn{kOpen, rc::door::HingeSide::Far, -1.0f};
        const std::vector<std::array<Eigen::Vector2f, 2>> walls{{Eigen::Vector2f(-1.5f, -0.05f), Eigen::Vector2f(-1.5f, -3.0f)}};
        const Eigen::Vector2f hidden(-2.5f, -1.0f);   // -y side, behind a room wall at x = -1.5
        const double op = rc::door::leaf_wall_occlusion(ap, lp, hidden, walls), om = rc::door::leaf_wall_occlusion(ap, lmn, hidden, walls);
        check(op > 0.99 and om > 0.99, std::format("leaf_wall_occlusion: hidden under +1 ({:.2f}) and -1 ({:.2f})", op, om));
        const Eigen::Vector2f front(0.5f, 2.0f);       // +y side, in front of the opening
        check(rc::door::leaf_wall_occlusion(ap, lp, front, walls) < 0.01,
              "leaf_wall_occlusion: the leaf on the sensor's side is in plain view");
    }

    std::print("(5) the two faces of one passage recall ONE signed swing\n");
    {
        // tour1 records: room_1 face P(into room_1) = 0.11 (2.1 nats, written by correlated views); room_3 face P(into room_3) =
        // sigmoid(-27.63). Truth: into room_1.
        const lm::LeafAttrs r1{0.11f, 0.9f}, r3{lm::sigmoid(-27.63f), 0.1f};
        const auto old1 = recall_near_first(r1, r3), old3 = recall_near_first(r3, r1);
        check(old1 and old3 and std::abs(old1->first + old3->first - 1.0f) > 0.5f,
              std::format("CONTROL (near face first): room_1 recalls P(into)={:.2f}, room_3 P(into)={:.2f} — two swings", old1->first,
                          old3->first));
        const auto p1 = lm::recall_leaf_probs(r1, r3), p3 = lm::recall_leaf_probs(r3, r1);
        check(p1 and p3 and std::abs(p1->first + p3->first - 1.0f) < 1e-5f,
              std::format("DS1: room_1 recalls P(into)={:.3f}, room_3 P(into)={:.3f} — complements, one swing", p1->first, p3->first));
        check(p1 and p3 and std::abs(p1->second + p3->second - 1.0f) < 1e-5f, "DS1: and one hinge (flipped with the pi-rotated frame)");
        check(p1 and p1->first > 0.5f, std::format("DS1: the pooled swing is the truth here (into room_1, P={:.3f})", p1->first));
        // a passage written through one face (eviction: passage_peer_leaf) is read the same through either
        const auto peer = lm::passage_peer_leaf(r1);
        check(peer and peer->first and std::abs(*peer->first - 0.89f) < 1e-6f, "passage_peer_leaf: the other face takes the complement");
        const auto q1 = lm::recall_leaf_probs(r1, *peer), q3 = lm::recall_leaf_probs(*peer, r1);
        check(q1 and q3 and std::abs(q1->first - 0.11f) < 1e-5f and std::abs(q3->first - 0.89f) < 1e-5f,
              "a consistent passage recalls its latent exactly, signed per face (the pool of one statement is the statement)");
        check(not lm::passage_peer_leaf({0.5f, std::nullopt}), "nothing stated: nothing written to the peer");
    }

    std::print("(6) a recall after a restored row REPLACES the carried memory term\n");
    {
        // the restored place row gave swing -1 with 2.1 nats (absolute "+" log-odds -2.1); the recall states the same passage
        // (P(into)=0.11, logit -2.09); the face has 0.4 nats of its own live views since.
        const double carried = -2.1, own = 0.4;
        const auto mem = lm::swing_abs_from_memory(0.11f);
        const auto old = lm::fuse_recall(-1.0f, 2.1f - 0.4f, false, 0.0f, {0.11f, 0.5f}, true);   // pre-DS1: added
        check(std::abs(old.swing_llr - (2.1f - 0.4f + 2.09f)) < 0.02f,
              std::format("CONTROL (fuse_recall): the statement counted twice, |llr| {:.2f}", old.swing_llr));
        const double now = lm::supersede_memory_term(carried, own, mem);
        check(std::abs(now - (double(lm::logit(0.11f)) + own)) < 1e-6,
              std::format("DS1: the recall replaces the carried term, live views kept: {:+.2f} (= recall {:+.2f} + own {:+.2f})", now,
                          double(lm::logit(0.11f)), own));
        check(lm::supersede_memory_term(carried, own, std::nullopt) == carried + own, "an unknown (0.5) statement keeps the carried term");
        // the ledger itself: replace_prior keeps the per-viewpoint evidence and re-publishes consistently
        rc::door::StaticBinaryEvidence e;
        rc::door::ViewpointLedger L;
        L.advance({0.1, 0.2}, 0.03);
        e.sync(2.1f, -1.0f, L, &rc::door::ViewRecord::lam_swing);   // carried: -2.1 absolute
        e.add(+3.0, -1.0f, L, &rc::door::ViewRecord::lam_swing, 0.03, 0.03);   // a live frame
        const double live = e.sum_g;
        e.replace_prior(double(lm::logit(0.11f)), -1.0f);
        check(std::abs(e.llr() - (double(lm::logit(0.11f)) + live)) < 1e-9 and e.sum_g == live,
              std::format("StaticBinaryEvidence::replace_prior: prior replaced, Σg {:+.3f} kept", live));
    }

    std::print("{} FAILURE(S)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
