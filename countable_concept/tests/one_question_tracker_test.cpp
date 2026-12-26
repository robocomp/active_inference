// one_question_tracker_test — Task 2 (spec one-question-same-object §4.1): the optional explain-before-birth hook
// TrackerParams::one_object in the shared InstanceTracker, and the per-detection record (explained, p_one, assign_T, assign_k).
// Scenes are hand-written with hand-written expectations; the hook empty must leave the tracker bit for bit as it was.
//
// Run: ./one_question_tracker_test
#include "../../common/instance_tracker/instance_tracker.h"

#include <cmath>
#include <limits>
#include <cstdio>
#include <span>
#include <vector>

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

namespace {
rc::TrackView trk(std::uint64_t id, float x, float y, float sig = 0.03f, float z = 0.0f, bool cov = true)
{
    rc::TrackView t; t.id = id; t.xy = {x, y}; t.cov = Eigen::Matrix2f::Identity() * sig * sig; t.has_cov = cov; t.z = z;
    return t;
}
rc::DetectionView det(float x, float y, float z = 0.0f)
{
    rc::DetectionView d; d.xy = {x, y}; d.z = z; d.slice_index = 0; return d;
}
rc::TrackerParams base()
{
    rc::TrackerParams p; p.gate_mahalanobis = 1.0f; p.detection_noise_m = 0.05f; p.birth_frames = 3.0f; p.death_frames = 5;
    return p;
}
std::function<double(int, const rc::TrackView&, std::span<const rc::DetectionView>)> hook(double v)
{
    return [v](int, const rc::TrackView&, std::span<const rc::DetectionView>) { return v; };
}

void empty_hook_bit_for_bit()
{
    // 3 tracks, 4 dets; gate 9 (default): det0->t0, det1->t1 (gated), det2 4 m from t2 (gated out; born on the 2nd look), det3 far (candidate).
    rc::TrackerParams p; p.birth_frames = 2.0f; p.death_frames = 3; p.detection_noise_m = 0.05f;
    const std::vector<rc::TrackView> tr{trk(1, 0, 0), trk(2, 2, 0), trk(3, 4, 0)};
    const std::vector<rc::DetectionView> ds{det(0.02f, 0.0f), det(2.0f, 0.03f), det(8.0f, 0.0f), det(8.1f, 5.0f)};
    rc::InstanceTracker T; T.set_params(p);
    for (int cyc = 0; cyc < 3; ++cyc)
    {
        const rc::TrackerResult r = T.update(tr, ds);
        CHECK(r.assignment == (std::vector<int>{0, 1, -1, -1}));
        if (cyc == 1) CHECK(r.births == (std::vector<int>{2, 3})); else CHECK(r.births.empty());   // born on the 2nd look, then a fresh candidate
        if (cyc < 2) CHECK(r.deaths.empty()); else { CHECK(r.deaths == (std::vector<std::uint64_t>{3})); }
        CHECK(r.explained.size() == 4 and r.p_one.size() == 4 and r.assign_T.size() == 4 and r.assign_k.size() == 4);
        for (int d = 0; d < 4; ++d) { CHECK(r.explained[d] == 0); CHECK(std::isnan(r.p_one[d])); }
        CHECK(std::isfinite(r.assign_T[0]) and std::isfinite(r.assign_T[1]) and std::isnan(r.assign_T[2]) and std::isnan(r.assign_T[3]));
        CHECK(r.assign_k[0] == 2.0f and r.assign_k[1] == 2.0f and std::isnan(r.assign_k[2]));
    }
}

void explains_rejected()
{
    rc::TrackerParams p = base(); p.one_object = hook(0.9);
    rc::InstanceTracker T; T.set_params(p);
    const std::vector<rc::TrackView> tr{trk(1, 0, 0)};
    const std::vector<rc::DetectionView> ds{det(0.55f, 0.0f)};
    for (int cyc = 0; cyc < 6; ++cyc)
    {
        const rc::TrackerResult r = T.update(tr, ds);
        CHECK(r.assignment[0] == 0 and r.explained[0] == 1);
        CHECK(std::fabs(r.p_one[0] - 0.9f) < 1e-6f);
        CHECK(r.births.empty() and r.deaths.empty() and r.cand_of_det[0] == 0);
    }
}

void below_half_births()
{
    rc::TrackerParams p = base(); p.one_object = hook(0.4);
    rc::InstanceTracker T; T.set_params(p);
    const std::vector<rc::TrackView> tr{trk(1, 0, 0)};
    const std::vector<rc::DetectionView> ds{det(0.55f, 0.0f)};
    // far_from_tracks: 0.55 > birth_min_sep 0.25. birth_frames = 3 -> born on the third cycle.
    for (int cyc = 0; cyc < 3; ++cyc)
    {
        const rc::TrackerResult r = T.update(tr, ds);
        CHECK(r.assignment[0] == -1 and r.explained[0] == 0 and std::isnan(r.p_one[0]));
        if (cyc < 2) CHECK(r.births.empty()); else CHECK(r.births == (std::vector<int>{0}));
    }
}

void z_rejected_skipped()
{
    rc::TrackerParams p = base(); p.z_gate_m = 0.3f; p.one_object = hook(0.99);
    rc::InstanceTracker T; T.set_params(p);
    const std::vector<rc::TrackView> tr{trk(1, 0, 0, 0.03f, 0.0f)};
    const std::vector<rc::DetectionView> ds{det(0.05f, 0.0f, 1.0f)};
    const rc::TrackerResult r = T.update(tr, ds);
    CHECK(r.assignment[0] == -1 and r.explained[0] == 0 and std::isnan(r.p_one[0]));
}

void used_track_marks_only()
{
    rc::TrackerParams p = base(); p.gate_mahalanobis = 9.0f; p.multi_det_per_track = false; p.one_object = hook(0.9);
    rc::InstanceTracker T; T.set_params(p);
    const std::vector<rc::TrackView> tr{trk(1, 0, 0)};
    // det0 gate-assigned (centre on track); det1 is 0.55 m off (rejected) and the hook explains it, but the track is used.
    const std::vector<rc::DetectionView> ds{det(0.0f, 0.0f), det(0.55f, 0.0f)};
    for (int cyc = 0; cyc < 6; ++cyc)
    {
        const rc::TrackerResult r = T.update(tr, ds);
        CHECK(r.assignment[0] == 0 and r.assignment[1] == -1);
        CHECK(r.explained[0] == 0 and r.explained[1] == 1);
        CHECK(std::fabs(r.p_one[1] - 0.9f) < 1e-6f);
        CHECK(r.births.empty() and r.cand_of_det[1] == 0);
    }
}

void explained_track_not_charged_a_miss()
{
    rc::TrackerParams p = base(); p.death_frames = 2; p.one_object = hook(0.9);
    rc::InstanceTracker T; T.set_params(p);
    const std::vector<rc::TrackView> tr{trk(1, 0, 0)};
    const std::vector<rc::DetectionView> ds{det(0.55f, 0.0f)};
    for (int cyc = 0; cyc < 5; ++cyc) CHECK(T.update(tr, ds).deaths.empty());
}

void assign_T_k()
{
    rc::TrackerParams p = base(); p.gate_mahalanobis = 9.0f;
    rc::InstanceTracker T; T.set_params(p);
    const std::vector<rc::TrackView> tr{trk(1, 0, 0), trk(2, 3, 0, 0.03f, 0.0f, false)};
    const std::vector<rc::DetectionView> ds{det(0.04f, 0.0f), det(3.1f, 0.0f)};
    const rc::TrackerResult r = T.update(tr, ds);
    CHECK(r.assignment == (std::vector<int>{0, 1}));
    const rc::InstanceTracker::PairGate g = T.pair_gate(ds[0], tr[0]);
    CHECK(not g.shape_applied and std::isfinite(g.m2_centre));
    CHECK(r.assign_T[0] == g.m2_centre and r.assign_k[0] == 2.0f);
    CHECK(std::isnan(r.assign_T[1]) and std::isnan(r.assign_k[1]));
}

void best_of_nan_and_p()
{
    // (a) the hook is NaN for track 1 and 0.9 for track 2: track 2 explains the detection.
    rc::TrackerParams p = base();
    p.one_object = [](int, const rc::TrackView& t, std::span<const rc::DetectionView>)
    { return t.id == 1 ? std::numeric_limits<double>::quiet_NaN() : 0.9; };
    rc::InstanceTracker T; T.set_params(p);
    const std::vector<rc::TrackView> tr{trk(1, 0, 0), trk(2, 1.0f, 0)};
    const std::vector<rc::DetectionView> ds{det(0.5f, 0.0f)};
    const rc::TrackerResult r = T.update(tr, ds);
    CHECK(r.assignment[0] == 1 and r.explained[0] == 1);
    CHECK(std::fabs(r.p_one[0] - 0.9f) < 1e-6f);
}

void multi_det_per_track_assigns_second()
{
    // (b) the production setting: multi_det_per_track = true, the track already gate-assigned: the second detection joins it.
    rc::TrackerParams p = base(); p.gate_mahalanobis = 9.0f; p.multi_det_per_track = true; p.one_object = hook(0.9);
    rc::InstanceTracker T; T.set_params(p);
    const std::vector<rc::TrackView> tr{trk(1, 0, 0)};
    const std::vector<rc::DetectionView> ds{det(0.0f, 0.0f), det(0.55f, 0.0f)};
    const rc::TrackerResult r = T.update(tr, ds);
    CHECK(r.assignment[0] == 0 and r.explained[0] == 0);
    CHECK(r.assignment[1] == 0 and r.explained[1] == 1);
    CHECK(std::fabs(r.p_one[1] - 0.9f) < 1e-6f);
    CHECK(r.births.empty() and r.cand_of_det[1] == 0);
}

void assign_T_k_for_explained()
{
    // (c) a detection assigned by the hook carries its pair's T and k (centre only: no shape).
    rc::TrackerParams p = base(); p.one_object = hook(0.9);
    rc::InstanceTracker T; T.set_params(p);
    const std::vector<rc::TrackView> tr{trk(1, 0, 0)};
    const std::vector<rc::DetectionView> ds{det(0.55f, 0.0f)};
    const rc::TrackerResult r = T.update(tr, ds);
    const rc::InstanceTracker::PairGate g = T.pair_gate(ds[0], tr[0]);
    CHECK(r.assignment[0] == 0 and r.explained[0] == 1);
    CHECK(not g.shape_applied and std::isfinite(g.m2_centre));
    CHECK(r.assign_T[0] == g.m2_centre and r.assign_k[0] == 2.0f);
}

void assign_T_k_with_shape()
{
    // (d) the shape branch adds shape_t and shape_k: a believed solid and a detection with points, gate-assigned.
    rc::TrackerParams p = base(); p.gate_mahalanobis = 9.0f; p.shape_gate = true; p.shape_edge_var = 0.02f * 0.02f;
    rc::InstanceTracker T; T.set_params(p);
    rc::TrackView t = trk(1, 0, 0, 0.05f);
    rc::assoc::ShapeEnvelope env;
    env.parts.push_back({Eigen::Vector2f(0.0f, 0.0f), 0.0f, 0.3f, 0.3f, 0.0f, 1.0f});
    env.var_side = 0.01f; env.var_top = 0.01f; env.var_bot = 0.0f;
    t.shape = env;
    std::vector<Eigen::Vector3f> pts;
    for (int i = 0; i < 20; ++i) pts.emplace_back(0.09f * float(i % 5), 0.05f * float(i / 5), 0.5f);
    rc::DetectionView d = det(0.1f, 0.1f);
    d.pts = &pts;
    const std::vector<rc::TrackView> tr{t};
    const std::vector<rc::DetectionView> ds{d};
    const rc::TrackerResult r = T.update(tr, ds);
    const rc::InstanceTracker::PairGate g = T.pair_gate(ds[0], tr[0]);
    CHECK(r.assignment[0] == 0);
    CHECK(g.shape_applied);
    CHECK(r.assign_T[0] == g.m2_centre + g.shape_t);
    CHECK(r.assign_k[0] == 2.0f + g.shape_k);
}
}  // namespace

int main()
{
    empty_hook_bit_for_bit(); explains_rejected(); below_half_births(); z_rejected_skipped(); used_track_marks_only();
    explained_track_not_charged_a_miss(); assign_T_k(); best_of_nan_and_p(); multi_det_per_track_assigns_second();
    assign_T_k_for_explained(); assign_T_k_with_shape();
    std::printf(bad ? "FAILED %d\n" : "one_question_tracker_test: all passed\n", bad);
    return bad ? 1 : 0;
}
