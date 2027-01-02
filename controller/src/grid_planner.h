/*
 * grid_planner.h — A* over an occupancy grid with EXACT robot-footprint collision.
 *
 * Replaces the visibility-graph planner (room_path_planner). The visibility graph is the right tool for a
 * world that is a handful of polygons, which is what a fully-modelled world looks like — but the residual is a
 * FIELD, and every attempt to squeeze it through a polygon interface has been lossy in a different way:
 *   - traced outlines dropped interior holes → free space enclosed by residual was published SOLID, which put
 *     obstacle polygons into rooms the robot had never observed
 *   - a diagonal pinch fell back to the component's CONVEX HULL → half a room went solid (15× its true area)
 *   - an exact rectangular cover fixed both and produced 154–461 polygons, and the visibility graph is
 *     O(V²·E) in obstacle vertices: ~1.2e8 segment tests at 154, ~3.1e9 at 461. It stopped returning, so the
 *     robot reported itself stuck standing in open floor.
 * The grid does not have a lossy conversion because there is no conversion.
 *
 * COLLISION IS THE ROBOT'S ACTUAL SHAPE, NOT AN INFLATED OBSTACLE.
 * C-space inflation buys a cheap point test by pretending the robot is a disc, and the price is that every
 * stage has to guess a radius. Six such guesses had accumulated across three agents (see robot_footprint.h),
 * summing to ~0.95 m of demanded gap for a robot that physically passes 0.461 m — and cancelling exactly often
 * enough to report the robot as being inside its own exclusion disc. Here there is ONE predicate,
 * `footprint(pose) ∩ occupied == ∅`, evaluated against the authored polygon. It cannot stack, because there is
 * only one of it, and any standoff beyond it is a single explicit safety_margin_m rather than six hidden ones.
 *
 * HEADING IS PART OF THE STATE. A rigid footprint is not rotation-invariant — a rectangle fits through a gap
 * sideways that it cannot enter head-on — and collapsing that to a disc is precisely what was denying the robot
 * passages it fits. So A* searches (x, y, heading) over 8 headings, with the heading of a move set by its
 * direction of travel, which is also how the controller actually drives: turn toward the next waypoint, then
 * translate. Footprint cell offsets are precomputed once per heading, so a collision test is a few dozen array
 * lookups.
 *
 * DSR-free, pure Eigen/STL → unit-testable in isolation (self_test()).
 */

#pragma once

#include <cstdint>
#include <functional>
#include <iosfwd>
#include <optional>
#include <string>
#include <vector>
#include <Eigen/Dense>

#include "../../common/robot_footprint/robot_footprint.h"
#include "../../common/standpoint/standpoint_oracle.h"   // rc::OccupiedCells, the raster + fit kernel (K3)

namespace rc
{

// rc::OccupiedCells (residual's cells as the planner takes them) lives in the shared standpoint oracle since K3 (2026-11-26),
// with the rasterisation and the body-fit kernel this class uses: common/standpoint/standpoint_oracle.h.

class GridPlanner
{
public:
    struct Params
    {
        // Planning resolution. Independent of residual's 0.05 m evidence grid: the planner does not need
        // centimetre fidelity, and cell count drives both memory and search time quadratically.
        float cell_size_m = 0.10f;
        // The ONE standoff. Everything the old pipeline expressed as six separate inflations is this number,
        // and it is a stated preference rather than a geometric fact — so it can be tuned for comfort without
        // ever being able to make a reachable goal unreachable, which is what the old stack could do.
        float safety_margin_m = 0.05f;
        // A start already in collision must not brick the planner. Perception transients happen (an obstacle
        // grows over the robot, localisation jumps), and refusing to plan leaves the robot permanently stuck
        // with no way out. Collision is ignored for the start cell ONLY, so the search can walk out of it.
        bool allow_start_in_collision = true;
        int  max_expansions = 400000;   // runaway guard; the apartment needs a small fraction of this

        // ── CLEARANCE PREFERENCE IN THE SEARCH ITSELF ────────────────────────────────────────────
        // The step cost used to be distance + a small turn penalty, i.e. pure shortest path, with
        // `cell_free` (footprint + safety_margin_m) as the ONLY thing keeping it off the furniture. So
        // A* returned the shortest admissible path, which hugs every corner and wall it legally can,
        // and the route optimiser downstream then spent its clearance term trying to undo that — while
        // RouteSpline's feasibility pass pulled any sample it could not fix back TOWARD the same
        // hugging polyline. Reported live as "it moves too close to furniture and thin walls" with the
        // safety slider already at maximum: the slider reweights the optimiser, which is the wrong end.
        //
        // A step through a tight cell now costs more:  step * (1 + w * max(0, d_pref - d)/d_pref)
        // ★A PREFERENCE, NOT A CONSTRAINT — and deliberately so. It never makes a passable gap
        // unplannable (that is `safety_margin_m`'s job, and inflating it is how a stack ends up
        // demanding 0.95 m of gap for a robot that fits through 0.461 m); it only makes the roomy route
        // cheaper when one exists. A corridor with no alternative still gets planned, at a higher cost
        // that nothing competes with.
        // ★The field is the planner's own exact EDT, already built for `distance_at`, so this costs one
        // array lookup per expansion and no new state.
        // 0 restores pure shortest path.
        float clearance_weight = 1.5f;
        // Distance (m, from the robot's CENTRE) beyond which a cell is "roomy" and costs nothing extra.
        // Below it the penalty ramps linearly to `clearance_weight` at d = 0.
        float clearance_pref_m = 0.9f;

        // ── RESIDUAL BELIEF AS A COST, NOT A WALL (2026-10-19) ───────────────────────────────────
        // A soft residual cell (OccupiedCells::risk_nats finite) does not block; a step whose body
        // covers soft cells of total risk R nats costs  step * (1 + tight + residual_risk_weight * R).
        // R = −log Pr(every covered cell is mostly free), so this is the path's surprisal, priced in
        // metres: at 1.0 a metre driven across one nat of doubt costs like a second metre of floor.
        // ★A WEIGHT, NOT A THRESHOLD: it decides how far the robot detours around doubt, never whether
        // a route EXISTS — connectivity is decided by hard occupancy alone. A confirmed residual cell
        // (~27 nats at residual's concentration cap) makes a crossing cost hundreds of metres, so it
        // is never taken while any detour exists; a one-hit curtain (~1 nat) is a toll.
        // 0 ⇒ soft cells are free floor (do not: that discards the belief). Planner.ResidualRiskWeight.
        float residual_risk_weight = 1.0f;
    };

    Params params;
    // ★DEFAULT ONLY. The body the robot actually has is installed by the session from the mesh the graph
    // names (see controller_robot_body.h); this default exists so a planner constructed before that read
    // still has a shape, and so the offline tools keep a body without a graph.
    RobotFootprint footprint = RobotFootprint::shadow();

    // Install a different body. ★MUST invalidate offsets_: the per-heading rasterisation IS the footprint,
    // and rebuild_offsets() caches on (cell size, margin) alone — so a changed POLYGON with an unchanged
    // cell size would keep rasterising the old robot, silently, for the life of the process.
    void set_footprint(RobotFootprint fp)
    {
        footprint = std::move(fp);
        offsets_.clear();
        offsets_legacy_.clear();
        offsets_margin_ = -1.f;
        dist_valid_ = false;
        free_memo_.clear();
        rebuild_offsets();
    }

    // Rasterise the world the controller already holds. `room_polygon` bounds free space — anything OUTSIDE it
    // is occupied, which is how walls enter without needing a separate representation. `obstacles` are filled
    // polygons in room coordinates (residual hulls, concept-object boxes: whatever the controller is avoiding).
    // Obstacles are rasterised at their TRUE extent — no inflation. The robot's shape is applied at query time.
    // ── THE OCCUPANCY THE PLANNER AVOIDS ─────────────────────────────────────────────────────────
    // `obstacles` are polygons the world is genuinely made of — object footprints, temporary
    // blockers. `cells` is residual_concept's occupancy grid, marked DIRECTLY.
    // ★★★WHY DIRECTLY, AND NOT AS POLYGONS (2026-08-20). residual used to publish its grid as an
    // exact rectangular cover of each connected component, C-space inflated by 0.25 m, which this
    // class then rasterised back into a grid — grid → components → inflate → rect cover → decode →
    // grid. Every stage can add or lose area, and the inflation was counted TWICE: 0.25 m from
    // residual plus the robot's own half-extent applied here at query time, so a single 5 cm cell of
    // residual became a no-go zone close to a metre across. The grid is what residual actually knows;
    // a polygon cover of it is a lossy re-encoding of the same thing, and the round trip existed only
    // because this class had no way to accept cells.
    // ★The robot's shape is applied ONCE, here, at query time — which is what makes double inflation
    // impossible to reintroduce by accident.
    // ── OX1 (2026-12-09): `objects` — modelled objects WEIGHTED BY THEIR EXISTENCE BELIEF (rc::ObjectObstacle,
    // standpoint_oracle.h; docs/superpowers/specs/2026-12-09-ox1-existence-weighted-obstacles.md). A certain or unstated one is
    // the hard polygon it always was (bit-identical occupancy); any other is a soft toll of −log(1 − p) charged ONCE per object
    // the body covers, through the same soft layer as residual's cells (residual_risk_weight, state_risk, fit_nats_*,
    // body_risk_at), plus its live hits hard for this cycle. Never part of world_hash() except through those live hits.
    void set_world(const std::vector<Eigen::Vector2f>& room_polygon,
                   const std::vector<std::vector<Eigen::Vector2f>>& obstacles,
                   const OccupiedCells& cells = OccupiedCells{},
                   std::span<const ObjectObstacle> objects = {});

    // ── PASSAGES (2026-10-11, door crossing) ──────────────────────────────────────────────────────────
    // Regions OUTSIDE the room polygon that are free all the same: the corridor through a doorway the robot has
    // been offered to cross (controller_door_passage.h). A cell is free if it is inside the room OR inside a
    // passage; the grid's extent grows to include them. Set before set_world; empty = the room alone (default).
    void set_passages(std::vector<std::vector<Eigen::Vector2f>> passages) { passages_ = std::move(passages); }
    [[nodiscard]] const std::vector<std::vector<Eigen::Vector2f>>& passages() const { return passages_; }
    /// Inside the room polygon given, or inside a passage.
    [[nodiscard]] bool inside_room_or_passage(const std::vector<Eigen::Vector2f>& room_polygon,
                                              const Eigen::Vector2f& p) const;

    // Shortest footprint-feasible path from start to goal, in room coordinates. Returns nullopt with
    // last_failure() set. The returned path is simplified to its turning points (a dense cell chain is useless
    // to a trajectory controller and makes the MPPI's carrot jitter).
    std::optional<std::vector<Eigen::Vector2f>> plan(const Eigen::Vector2f& start_room,
                                                     const Eigen::Vector2f& goal_room);

    // Why the last plan() failed. Distinguishing the cases matters: a goal in collision, a start in collision
    // and a genuinely disconnected free space are three different faults with three different fixes, and
    // reporting them all as "no path" is what sent one debugging round chasing a performance red herring.
    const std::string& last_failure() const { return last_failure_; }

    // ── WHAT `theta` MEANS EVERYWHERE IN THIS CLASS ───────────────────────────────────────────────
    // A room YAW: the direction the robot FACES, forward = +x at 0, counter-clockwise. That is what
    // every caller already passes (an affordance's target.yaw_rad, a robot pose's theta + pi/2) and what
    // plan()'s move table means. It is NOT RobotFootprint's own theta — that class's forward axis is +y,
    // so the two differ by a quarter turn, and rebuild_offsets() is the single place the conversion is
    // applied. Getting it wrong is silent (the hull is nearly symmetric), so it is pinned by self_test.
    // Is this pose footprint-feasible? Exposed so the caller can test a target BEFORE committing to it —
    // one predicate shared by planning and target repair, so the two can no longer disagree.
    bool pose_free(const Eigen::Vector2f& pos_room, float theta) const;

    // Is there a rasterised world at all yet? ★pose_free() answers FALSE for every pose before
    // set_world() has run — world_to_cell fails on a zero-sized grid — so a caller that turns "not
    // feasible" into a report to another agent would report an infeasible standpoint for the first
    // cycles of every run, when the only true statement is "I do not know yet". Ask this first.
    bool has_world() const { return w_ > 0 and h_ > 0; }

    // Identity of the rasterised world (see set_world). Two calls returning the same value describe
    // the same occupancy, so an answer derived from the grid can be cached against it instead of
    // against a clock — a timer would either re-ask a question the world has not changed the answer
    // to, or trust an answer after the world moved. This can do neither.
    // ★HARD OCCUPANCY ONLY. A soft residual cell changes what a route COSTS, never whether one exists
    // or whether the body fits, so it is deliberately not part of the identity: every verdict cached
    // against this hash ("no route", "infeasible") is a function of hard occupancy alone. Hashing the
    // belief too would only add churn — the published field is an EMA that moves every cycle.
    std::size_t world_hash() const { return world_hash_; }

    // ── THE SOFT LAYER, FOR DIAGNOSTICS ─────────────────────────────────────────────────────────
    // Planner cells carrying residual risk (finite, > 0), and how many residual cells set_world was
    // handed as soft vs hard. last_route_risk_nats(): the WORST single-pose risk (nats under the
    // footprint) along the last successful plan() — 0 when the route touches no soft residual.
    long  soft_cells() const;
    int   residual_soft_in() const { return residual_soft_in_; }
    int   residual_hard_in() const { return residual_hard_in_; }
    float last_route_risk_nats() const { return last_route_risk_nats_; }
    float last_route_cost_m() const { return last_route_cost_m_; }   // the A* cost of that route (metres-equivalent)
    float risk_at(const Eigen::Vector2f& pos_room) const;
    // ── Task 8: WHAT THE LOCAL POLICY'S COST-TO-GO NEEDS FROM THE PLANNER ──────────────────────────────────
    // body_risk_at: the soft residual risk (nats) the BODY covers centred at p — the A*'s own state_risk, minimised over
    // the 8 heading buckets (the field is heading-free, so it takes the cheapest way the body can stand there, as its
    // free test takes the inscribed disc). ★ UNIT CONVERSION for rc::policy::CostToGo (extra_cost_m is a DENSITY,
    // metres-equivalent per metre): the A* charges a step of length L as L·(1 + tight + residual_risk_weight·R), so the
    // density is residual_risk_weight·R with R = body_risk_at — NOT risk_at (one cell's nats), and NOT divided by the cell
    // size: the planner already prices risk per metre travelled. 0 with no soft layer.
    float body_risk_at(const Eigen::Vector2f& pos_room, bool include_exclusive = true) const;
    // ── Task 3c: -log P(the body fits at p), from the same belief (standpoint_fit.h) ──────────────────────────────────
    // fit_nats_some_heading: the body standing at ONE heading (the cheapest): min over the hard-free headings of the soft
    //   nats it covers; +inf when no heading is hard-free (a wall, an object polygon, a corroborated residual cell).
    // fit_nats_turning: the body turning in place through EVERY heading (a terminal facing turn): +inf unless free at all
    //   eight, else the soft nats of the UNION of the eight footprints — each cell counted once, since a turn covers it once.
    // persistent_only (fix round 1): count as hard only causes that do not come and go — walls, object polygons, residual
    //   cells with no belief — and NOT cells hard only from a live return this cycle (OccupiedCells::live_hard).
    float fit_nats_some_heading(const Eigen::Vector2f& pos_room, bool persistent_only = false) const;
    float fit_nats_turning(const Eigen::Vector2f& pos_room, bool persistent_only = false) const;
    Eigen::Vector2f grid_origin() const { return cell_to_world(0, 0); }   // centre of cell (0, 0), room frame
    float cell_size() const { return cell_; }
    bool room_mask_usable() const { return room_mask_usable_; }   // false = the room polygon was discarded (degraded mode)
    // planner_attrib.h: the raster's lattice (lower-left corner of cell (0,0)) and one cell's hard flag
    float lattice_xmin() const { return xmin_; }
    float lattice_ymin() const { return ymin_; }
    bool occupied_cell(int ix, int iy) const { return ix >= 0 and iy >= 0 and ix < w_ and iy < h_ and occ_[idx(ix, iy)] != 0; }

    // ── MIGRATION MONITOR (temporary; delete once the yaw correction is trusted) ───────────────────
    // The same question answered with the body oriented as it WAS before the correction — turned 90 deg
    // from its direction of travel. A change of this kind is easy to argue about and hard to see, so it
    // is instrumented instead: these two say what it actually did to the world the robot is in.
    bool pose_free_legacy(const Eigen::Vector2f& pos_room, float theta) const;
    // Free (cell, heading) states under each rasterisation.
    // ★THE TOTALS ARE EQUAL BY CONSTRUCTION, AND THAT IS THE POINT. With 8 headings a quarter turn is
    // exactly two buckets, so the corrected offsets at heading h ARE the legacy offsets at heading h-2:
    // summed over all headings the two rasterisations cover the identical set of body placements. The
    // correction therefore cannot change HOW MUCH space is free — only WHICH HEADING is free WHERE. A
    // gap running east-west stops admitting east-west travel and starts admitting north-south.
    // So read `lost` (== `gained`), not the totals: it is how much of the free C-space changed hands,
    // and it is the only number here that can be zero if the correction failed to land.
    struct OrientationCensus { long states = 0, free_now = 0, free_legacy = 0, lost = 0, gained = 0; };
    OrientationCensus orientation_census() const;

    // Nearest footprint-feasible pose to `pos_room`, searched outward. Replaces repair_target's ring search,
    // and because it uses the SAME predicate the planner does, a repaired target is feasible by construction.
    std::optional<Eigen::Vector2f> nearest_free(const Eigen::Vector2f& pos_room, float theta,
                                                float max_radius_m = 3.0f) const;

    // Same expanding-ring search, ANDed with an extra predicate the caller supplies. It exists because the
    // grid is not the only evidence there is: the occupancy it rasterises comes from beliefs that DECAY, so a
    // cell an object still occupies reads free once the belief that put it there has faded — and re-asking the
    // grid, however often, keeps returning the same wrong answer. The caller passes the evidence the grid does
    // not carry (live LiDAR at the final approach), and the search remains ONE search, so a pose it returns is
    // admissible under both questions by construction rather than by two stages agreeing.
    // `admissible` is called on candidate CENTRES only; it is never asked about the footprint's cells, so it
    // must itself account for the body's extent.
    std::optional<Eigen::Vector2f> nearest_free_where(const Eigen::Vector2f& pos_room, float theta,
                                                      const std::function<bool(const Eigen::Vector2f&)>& admissible,
                                                      float max_radius_m = 3.0f) const;

    // Nearest pose to `goal_room` that is ACTUALLY REACHABLE from `start_room`, under exactly the move
    // model plan() uses. This is the missing half of nearest_free: that one tests whether the footprint
    // FITS, which is a purely LOCAL question, so it happily returns a pose sealed inside a pocket the
    // robot can never enter. Repair then produced the same infeasible-to-route target every cycle, the
    // planner correctly reported "no route", and the robot held forever — with the repair line and the
    // hold line both repeating, which is exactly what a disconnected free space looks like from outside.
    // One flood fill over the (cell, heading) graph; every state it reaches is routable by construction.
    // Returns nullopt only if the robot cannot leave its own cell.
    std::optional<Eigen::Vector2f> nearest_reachable(const Eigen::Vector2f& start_room,
                                                     const Eigen::Vector2f& goal_room);

    // ── FINAL-APPROACH DIAGNOSTICS ────────────────────────────────────────────────────────────────
    // How much slack the FOOTPRINT has at this pose: the smallest distance-to-obstacle over the cells
    // the body actually covers, in metres. 0 means a body cell is on an obstacle. This is the continuous
    // form of pose_free, which only ever answers yes/no and so cannot say "feasible, but barely".
    float pose_clearance(const Eigen::Vector2f& pos_room, float theta) const;

    // Can the robot TURN IN PLACE here, from `theta_from` to `theta_to` the short way round? Returns the
    // tightest clearance over the swept headings, and whether every one of them is footprint-feasible.
    // ★This is the question nothing in the arrival path has ever asked. A standpoint is verified feasible
    // at ONE heading — the facing yaw for the repair, the travel heading for the plan — but the terminal
    // rotation sweeps everything in between, and the body is 0.65 m wide against a 0.46 m inscribed
    // width. Feasible at both ends does not imply feasible in the middle.
    struct RotationSweep { float min_clearance_m = 0.f; bool feasible = false; float worst_heading_rad = 0.f; };
    RotationSweep rotation_sweep(const Eigen::Vector2f& pos_room, float theta_from, float theta_to) const;

    // Nearest pose to `pos_room` the robot can TURN AROUND IN — footprint-feasible at EVERY heading —
    // and, among equally distant candidates, the one with the most room to spare.
    // WHY THIS AND NOT nearest_free: a standpoint is only ever verified at ONE heading, but with
    // GoalFacingYawEnabled the robot performs a terminal rotation in place there, sweeping every
    // heading between its arrival and the facing yaw — with NO obstacle check while it does. The
    // arrival heading is not known when the target is repaired, so the guarantee has to be
    // heading-independent: "you can turn to anything from here".
    // Clearance is a PREFERENCE, not a cutoff — the ring search already bounds the distance, so among
    // the candidates it admits we take the roomiest rather than the first. No threshold to pick.
    std::optional<Eigen::Vector2f> nearest_rotatable(const Eigen::Vector2f& pos_room,
                                                     float max_radius_m = 3.0f) const;

    // Can the robot turn all the way round HERE? The predicate nearest_rotatable searches on, exposed
    // so a caller re-checking a standpoint later asks the identical question — the heading count is not
    // something two files should each know.
    bool can_turn_here(const Eigen::Vector2f& pos_room) const;

    // ── WHY NOT, WHEN IT SAYS NO ────────────────────────────────────────────────────────────────
    // can_turn_here returns a bare bool, and the one place it is consulted turns that into a refusal
    // the other agent must believe and act on. A refusal with no reason is the failure this codebase
    // keeps paying for: from outside, "a wall is in the way" and "one stray cell 15 cm from the body
    // centre" are the same word, and they call for opposite responses. This reports the shape of the
    // obstruction — how many of the eight headings it blocks, and the nearest offending cell — so the
    // two can be told apart from a log.
    struct TurnBlock
    {
        bool  blocked = false;
        int   headings_blocked = 0;          ///< of kHeadings; 8 = boxed in, 1 = a notch
        int   cells_blocked = 0;             ///< distinct occupied cells found under any heading
        bool  off_map = false;               ///< the footprint left the grid rather than hit anything
        Eigen::Vector2f nearest_cell = Eigen::Vector2f::Zero();   ///< world position of the closest one
        float nearest_m = 0.f;               ///< its distance from pos_room
        float nearest_bearing_deg = 0.f;     ///< and its bearing, room frame
    };
    [[nodiscard]] TurnBlock why_cannot_turn(const Eigen::Vector2f& pos_room) const;

    // The same report for the ARC the body will actually turn through, in EXACT GEOMETRY (not the 8 bucket rasterisation): the
    // bare footprint polygon, rotating about the robot's position from yaw_from to yaw_to the SHORT way (the direction
    // step_orient / the Heading goal drive), must not intersect an obstacle AT ITS TRUE EXTENT: a residual cell is its own
    // (e.g. 0.05 m) square, not the enclosing planner lattice cell(s); room-mask / polygon obstacles are lattice cells.
    // The body is the planner's own `footprint` object (the shadow hull), never a separate constant. A cell the body already overlaps at
    // the start yaw is forgiven only while the overlap area does not grow. No margin. Yaws are room-frame FORWARD headings.
    // Sample spacing: the footprint's farthest vertex moves half a grid cell per step. `headings_blocked` = distinct heading
    // buckets where a blocking sample fell.
    float body_cell_overlap_m2(const Eigen::Vector2f& pos_room, float yaw, int ix, int iy) const;
    // overlap of the bare hull at (pos, yaw) with an axis-aligned square (centre, half-size), m2
    float body_square_overlap_m2(const Eigen::Vector2f& pos_room, float yaw, const Eigen::Vector2f& centre, float half) const;
    // the same for the cell containing a world point (0 off the map)
    float body_cell_overlap_m2(const Eigen::Vector2f& pos_room, float yaw, const Eigen::Vector2f& cell_point) const
    { int ix, iy; return world_to_cell(cell_point, ix, iy) ? body_cell_overlap_m2(pos_room, yaw, ix, iy) : 0.f; }
    [[nodiscard]] TurnBlock why_cannot_sweep(const Eigen::Vector2f& pos_room, float yaw_from, float yaw_to) const;

    // ── DISTANCE FIELD ────────────────────────────────────────────────────────────────────────────
    // Metres from `p` to the nearest occupied cell (outside-the-room counts as occupied, so walls are
    // included). Zero inside an obstacle. Returns a large positive value if there is no world yet, so a
    // caller that forgot to set_world gets "wide open" rather than a spurious obstacle.
    //
    // EXACT, not chamfer. The planner's own collision test needs no distance at all, so this exists for
    // callers that OPTIMISE against clearance — and an optimiser follows the gradient of whatever field
    // it is handed, so a chamfer's ~8% direction-dependent error would be baked into the shape of the
    // result, not merely mis-score it. Felzenszwalb's two-pass squared-distance transform is O(cells)
    // and exact, so there is no reason to approximate.
    //
    // Built LAZILY and cached: set_world runs every control cycle, while the field is wanted only when a
    // route is built or repaired. Nothing pays for it until something asks.
    float distance_at(const Eigen::Vector2f& pos_room) const;
    // ∇distance (metres per metre), by central differences over `fd_cells` cells. The field is C0 across
    // cell boundaries, so a step of about one cell is deliberate: it is what keeps a gradient-based
    // caller from chattering on the facets of the interpolant.
    Eigen::Vector2f distance_gradient_at(const Eigen::Vector2f& pos_room, float fd_cells = 1.0f) const;
    bool  has_distance_field() const { return w_ > 0 and h_ > 0; }

    int   width()  const { return w_; }
    int   height() const { return h_; }
    long  occupied_cells() const;

    // ── SNAPSHOT ──────────────────────────────────────────────────────────────────────────────────
    // Serialise/restore the rasterised world, so a route can be rebuilt OFFLINE against exactly the
    // world the robot had. The RASTER is written rather than the source polygons on purpose: the
    // polygons would have to be re-rasterised offline, and any difference between the two rasters —
    // a padding rule, a cell-centre test, the room-mask fallback — would show up as a difference in
    // the ROUTE and be read as an effect of whatever was being studied. There is nothing to re-derive
    // here, so there is nothing to disagree about.
    void write_grid(std::ostream& os) const;
    bool read_grid(std::istream& is);   // false on a malformed stream; the planner is left empty

    static bool self_test();

private:
    static constexpr int kHeadings = 8;
    // the shared body of why_cannot_turn / why_cannot_sweep: which of `headings` are blocked at pos_room, and by what
    TurnBlock turn_block_over(const Eigen::Vector2f& pos_room, const std::vector<int>& headings) const;

    bool  in_bounds(int ix, int iy) const { return ix >= 0 and ix < w_ and iy >= 0 and iy < h_; }
    int   idx(int ix, int iy) const { return iy * w_ + ix; }
    bool  world_to_cell(const Eigen::Vector2f& p, int& ix, int& iy) const;
    Eigen::Vector2f cell_to_world(int ix, int iy) const;
    // Footprint at heading bucket `h` centred on cell (ix,iy) overlaps no occupied cell and stays in bounds.
    bool  cell_free(int ix, int iy, int h) const;
    bool  cell_free_legacy(int ix, int iy, int h) const;   // migration monitor — see rebuild_offsets()
    // The footprint at `offsets[h]` centred on (ix,iy) overlaps nothing occupied and stays in bounds.
    // Shared by cell_free and its legacy twin so the body exists once — the twin is scheduled for
    // deletion, and one substituted array is not a reason to copy a loop.
    bool  cell_free_in(const std::vector<std::vector<Eigen::Vector2i>>& offsets, int ix, int iy, int h) const;
    // Room YAW -> heading bucket. ONE place: the fmod/lround quantisation was written out three times,
    // and the whole class exists on the premise that a convention lives in a single spot.
    int   heading_bucket(float yaw) const;
    bool  cell_free_at(const Eigen::Vector2f& pos_room, int heading_index) const;
    void  rebuild_offsets();
    void  build_distance_field() const;   // lazy; fills dist_ with metres, sets dist_valid_
    // Total soft risk (nats) under the footprint at heading `h` centred on (ix,iy). Same offsets as
    // cell_free, so "what the body covers" is one definition. 0 when there is no soft layer.
    float state_risk(int ix, int iy, int h, bool include_exclusive = true) const;

    std::vector<std::uint8_t> occ_;
    // ★ TRUE EXTENT FOR THE TURN SWEEP (why_cannot_sweep): the lattice stores a 0.05 m residual cell as the enclosing planner cells
    //   (0.10 m live), which is right for routing and wrong for "does the hull touch it". So the sweep keeps the cells' SOURCE
    //   squares (hard residual cells: centre + half-size) and, for everything ELSE that occupies the lattice (room mask, obstacle
    //   polygons), the occupancy raster as it stood BEFORE the residual stamp. Routing keeps using occ_ unchanged.
    using SourceSquare = rc::standpoint::SourceSquare;
    std::vector<SourceSquare> src_squares_;
    std::vector<std::uint8_t> occ_nocells_;
    std::vector<std::uint8_t> live_only_;   // Task 3c: cells occ_ marks ONLY because of a live-hard residual cell (or empty)
    bool cell_free_persistent(int ix, int iy, int h) const;
    // K3: the shared oracle's view of this planner's raster (no copy): the fit kernel runs on it.
    rc::standpoint::RasterView raster_view() const
    { return {xmin_, ymin_, cell_, w_, h_, occ_, live_only_, risk_, obj_nats_, obj_mask_, unc_p_, unc_q_, unc_support_, excl_w_, excl_mask_, excl_groups_}; }
    // Soft residual risk per planner cell, nats (0 = none). Empty when nothing soft was supplied, which
    // is how plan() skips the footprint sum entirely in the common case.
    std::vector<float> risk_;
    std::vector<float>         obj_nats_;   // OX1: per soft object −log(1 − p) (rc::standpoint::Raster::obj_nats)
    std::vector<std::uint64_t> obj_mask_;   // OX1: their footprint bit planes
    std::vector<float>         unc_p_;      // CS1: P(exists) of each pose-uncertain soft object
    std::vector<float>         unc_q_;      // CS1: its soft footprint (convolved with the pose Gaussian), cell-major
    std::vector<std::uint64_t> unc_support_;   // CS1: where each is non-zero (kernel culling)
    std::vector<double>                             excl_w_;       // mutually exclusive soft-object weights
    std::vector<std::uint64_t>                      excl_mask_;    // their footprint bit planes
    std::vector<rc::standpoint::ExclusiveGroupMeta> excl_groups_;  // per exclusive group [begin, end, total]
    int   residual_soft_in_ = 0, residual_hard_in_ = 0;
    float last_route_risk_nats_ = 0.f;
    float last_route_cost_m_ = 0.f;
    // Cached distance field, in metres, one entry per cell. Mutable because it is a memoised view of occ_:
    // asking for a distance does not change the planner's world, it only realises part of it.
    mutable std::vector<float> dist_;
    mutable std::vector<float> dist2_cells_;   // the same EDT in squared cells (exact integers), for cell_free's shortcut
    mutable bool dist_valid_ = false;
    // Memo of cell_free per (cell, heading): 0 not yet asked, 1 free, 2 blocked. A pure cache of occ_ x offsets_, cleared
    // wherever either changes (set_world past its skip, read_grid, set_footprint, rebuild_offsets). A* asks the same
    // (cell, heading) from every neighbour and every re-plan in the same world; each answer walks the whole footprint
    // (~80 cells). Measured (controller/tests mock, a detour that searches the whole apartment): plan() 66-120 ms.
    // Not thread-safe, like dist_: one planner per thread.
    mutable std::vector<std::uint8_t> free_memo_;
    float xmin_ = 0, ymin_ = 0, cell_ = 0.1f;
    int   w_ = 0, h_ = 0;
    std::size_t world_hash_ = 0;
    std::size_t world_key_ = 0;   // hash of set_world's inputs; equal => the rasterisation is skipped
    // Precomputed footprint coverage per heading bucket — the reason exact collision is affordable here.
    std::vector<std::vector<Eigen::Vector2i>> offsets_;
    // The SAME coverage as it was rasterised before the yaw correction, i.e. with the body turned 90 deg
    // from its direction of travel. Exists only so the correction can be MEASURED against the live world
    // (orientation_census / pose_free_legacy) instead of asserted. Delete with them.
    std::vector<std::vector<Eigen::Vector2i>> offsets_legacy_;
    float offsets_cell_ = 0.f, offsets_margin_ = -1.f;
    int   offsets_reach2_cells_ = 0; // farthest footprint cell centre over all headings, SQUARED CELLS (rebuild_offsets)
    int   offsets_reach_cells_ = 0;  // widest per-axis footprint offset over all headings, cells
    std::vector<std::vector<Eigen::Vector2f>> passages_;   // set_passages
    bool room_mask_usable_ = true;  // false ⇒ the room polygon was discarded (see set_world)
    int last_obstacle_count_ = 0;   // polygons in the last set_world — for the failure report
    std::string last_failure_;
};

}  // namespace rc
