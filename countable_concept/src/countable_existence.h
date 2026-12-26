/*
 * countable_existence.h — the existence update and the node-deletion decision of countable_concept (EX1, 2026-12-10).
 *
 * ONE model (countable_existence_model.h): a node is a Bernoulli whose log-odds is predicted by the class's permanence hazard and
 * updated, on every NEW mask frame, by the tracker's association outcome under the MEASURED detector (P_D by visibility × range,
 * averaged over the node's pose belief, line of sight through the room's walls and the known furniture) and the class's measured
 * clutter. A node is deleted when its OCCUPANCY data stop favouring it, P(occupied)·in-room < ½ (owner 12-19 option 2, "L < 0", read
 * 12-20 as the occupancy log-odds: the class factor removes on its own evidence, apply_class_factor). Consumers still read the
 * product p (the controller's OX1).
 * No clamp, no tanh, no debounce, no LiDAR/contour existence channel — see the model header for why each went.
 * Plain class (no Q_OBJECT); runs on the main thread.
 */

#pragma once

#include "../../common/exclusion/exclusion.h"           // rc::exclusion:: (SHARED no-two-objects rule)

#include <cstdint>
#include <functional>
#include <vector>
#include <memory>
#include <map>
#include <array>
#include <optional>

#include <dsr/api/dsr_api.h>

#include "countable_config.h"      // rc::CountableConfig
#include "countable_elapsed.h"     // rc::EvidenceSpan (ET1)
#include "countable_pmb.h"         // the PMB observation geometry the existence model shares
#include "countable_existence_step.h"   // pass 2 (ex::step) and the tape's FrameRecord
#include "../../common/capture_clock/mask_detection_table.h"   // rc::capture::DetectionTable

namespace rc {

class CountableFitter;
struct CountableInstance;   // one tracked node (referenced by the on_remove sink below)
struct EvidenceGlobals;        // dashboard/evidence_monitor.h — removal counters

class CountableExistence
{
public:
    // The other concepts' standing claims on room space, refreshed by the caller once per cycle (one graph walk shared with the
    // birth path). They block the camera's line of sight (occlusion HOLDS), like this class's own nodes.
    void set_foreign_claims(const std::vector<rc::exclusion::Claim>* c) { claims_ = c; }
    void set_scene_time(const rc::capture::SceneTime& s) { scene_ = s; }
    // The ZED this frame in the room frame (position, optical-axis heading, horizontal FOV); nullopt ⇒ no camera pose ⇒ no look.
    void set_camera_view(const std::optional<rc::countable::pmb::View>& v) { view_ = v; }

    CountableExistence(std::shared_ptr<DSR::DSRGraph> graph, const CountableConfig& cfg);

    // Step 3a: the view cell (bearing sector × range bin, existence::view_cell) the current camera sees room point x from; nullopt
    // without a camera pose or a detection table.
    std::optional<int> view_cell_at(const Eigen::Vector2f& x);

    // One NEW mask frame (fresh_masks, its raw capture stamp): every fitted node takes one look (predict + update) and the nodes whose
    // published P(exists) has underflowed are deleted (forgotten in the fitter, deleted from the graph; counters into ev_g). No-op
    // without a fresh mask frame: the mask detector is the existence model's only sensor.
    void update_and_remove(CountableFitter& fitter, bool fresh_masks, std::uint64_t mask_stamp_ms, EvidenceGlobals& ev_g,
                           // on_remove (optional) fires for each doomed instance BEFORE teardown, so the caller can
                           // record the death while the existence state that justified it is still readable. Shadow-mode
                           // phantom log (CONCEPT_AGENT_LIFECYCLE.md §4.2) — a SINK, never a veto: it cannot alter removal.
                           const std::function<void(std::uint64_t, const CountableInstance&)>& on_remove = {});

    double hazard_per_s() const { return hazard_; }
    // Fable step 1 instrument: every evaluated mask frame's existence step (inputs, state before/after, removals) to the tracker tape.
    void set_record_sink(std::function<void(const rc::countable::existence::FrameRecord&)> f) { on_record_ = std::move(f); }

    // ── what the LOOK GAIN prices (EG1 with the SAME P_D and p_f the update uses, EX1 follow-up) ─────────────────────────────
    // P_D of a look at `inst` from a camera at `cam` looking along `heading`: the table over its pose belief, line of sight through
    // the walls and the last update's known furniture (its own footprint excluded), times the view cell's posterior detectability
    // (cell_p_detect). The masks of other classes a hypothetical look would see are unknown: unoccluded = 1. 0 without a table.
    float look_p_detect(const CountableInstance& inst, std::uint64_t id, const std::vector<Eigen::Vector2f>& poly,
                        const Eigen::Vector2f& cam, float heading);
    // p_f for the look gain: the node's last look's, or before its first look the same formula with the clutter spread over the
    // whole room (the most a view can cover: the view area of a look not yet taken is unknown).
    float look_p_false(const CountableInstance& inst, const std::vector<Eigen::Vector2f>& poly);

private:
    const std::vector<rc::exclusion::Claim>* claims_ = nullptr;
    std::optional<rc::countable::pmb::View> view_;
    std::optional<rc::capture::DetectionTable> table_;   // measured, or the generic Jeffreys prior (loaded once)
    bool table_failed_ = false;
    rc::countable::pmb::Rates rates_;
    rc::countable::pmb::UndetectedGrid view_grid_;        // geometry only: the room area in view (κ's support)
    double hazard_ = 0.0;                                 // [1/s] from the manifest's permanence
    // Fable step 1(c) (2026-12-20): the view cells' detectability posterior is the CLASS's, pooled over its instances. Learned per
    // instance from its own misses, "absent" and "blind from here" were not separately identifiable for one node, and the blind
    // explanation absorbed the evidence that should remove a phantom (bed_30 on the radiator). Across instances a real class rate
    // emerges; a phantom's misses are outvoted by the hits of the real ones seen from the same cell.
    rc::countable::existence::ClassCells class_cells_;
    std::function<void(const rc::countable::existence::FrameRecord&)> on_record_;
    float  short_side_ = 0.0f;                            // the class prior's short side (m)
    std::vector<rc::countable::pmb::Occluder> occluders_; // the last update's known furniture (look_p_detect's line of sight)
    std::vector<std::uint64_t> occluder_owner_;           // ... and each one's node id (0 = a foreign claim)
    bool ensure_table();                                  // load the table once (measured, else the generic prior); false = none

    std::shared_ptr<DSR::DSRGraph> G_;
    const CountableConfig&             cfg_;
    rc::capture::SceneTime             scene_;   // ET1: the worker's scene time (the producer's sim rate), set each evaluation
};

}  // namespace rc
