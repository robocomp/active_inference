// one_question_tracker_test — Task 2 (spec one-question-same-object §4.1): the optional explain-before-birth hook
// TrackerParams::one_object in the shared InstanceTracker, and the per-detection record (explained, p_one, assign_T, assign_k).
// Scenes are hand-written with hand-written expectations; the hook empty must leave the tracker bit for bit as it was.
//
// Run: ./one_question_tracker_test
#include "../../common/instance_tracker/instance_tracker.h"

#include <cmath>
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
    // 3 tracks, 4 dets; gate 9 (default): det0->t0, det1->t1 (gated), det2 near t2 but 5 m off the gate, det3 far (candidate).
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
}  // namespace

int main()
{
    empty_hook_bit_for_bit(); explains_rejected(); below_half_births(); z_rejected_skipped(); used_track_marks_only();
    explained_track_not_charged_a_miss(); assign_T_k();
    std::printf(bad ? "FAILED %d\n" : "one_question_tracker_test: all passed\n", bad);
    return bad ? 1 : 0;
}
