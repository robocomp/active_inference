#pragma once
#include <source_location>

#include <Eigen/Dense>

#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <utility>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "../affordance_protocol/affordance_protocol.h"   // rc::affordance::Outcome
#include "affordance_room_scope.h"                         // rc::affordance::ExcludedCandidate

namespace DSR
{
class DSRGraph;
class Node;
}

namespace rc
{

class AffordanceManager
{
public:
    struct Target
    {
        std::uint64_t node_id = 0;
        std::string node_name;
        Eigen::Vector2f room_pos = Eigen::Vector2f::Zero();
        float yaw_rad = 0.f;
        float epistemic_gain = 0.f;
        bool epistemic_pending = false;
        std::uint64_t parent_node_id = 0;
        std::string parent_node_name;
        std::string parent_node_type;
        float shape_width_m = 0.f;
        float shape_depth_m = 0.f;
        bool has_shape = false;
        // What the producer asked for, read from the node's own contract. The selector needs it because
        // two of its rules ask "is this the same request as the last one" and "is this a background
        // errand" -- and both questions have different answers for a Reach and an Orient. Defaults to
        // Reach, which is what a node with no contract has always been treated as.
        rc::affordance::Policy policy = rc::affordance::Policy::Reach;
        // ★WHICH PROPOSAL THIS IS, on a node that is reused. epistemic_target_epoch bumps whenever the
        // producer changes the CONTENT (pose or bearing) and not when it merely re-arms — so it is the
        // one field that distinguishes step 4 of a pivot from step 3 on the single node they share.
        // Consumers that key per-affordance state on the node id or name alone reset that state once
        // per NODE, which for a twelve-step sequence means once in twelve.
        int epoch = 0;
    };

    // One evaluated affordance per select_target() call (for the controller's EFE plot/log).
    struct Candidate
    {
        std::string node_name;
        std::string parent_type;
        float gain = 0.f;        // epistemic value ΔH (nats)
        float efe_score = 0.f;   // selection objective gain − λ·dist (+hysteresis); higher = selected
        bool  eligible = false;  // Offered or Executing (i.e. actually competing)
        std::string state;       // protocol state: Offered / Executing / Completed / … (diagnostic)
        std::vector<std::pair<std::string, float>> terms{};   // each named cost term's value here (nats), set_cost_term
    };
    const std::vector<Candidate> &last_candidates() const { return last_candidates_; }
    // ★WHY THE LAST SELECTION CHOSE NOTHING. Set on every select_target(); "" when one was chosen.
    // Exists because a frozen robot with valid offers on the wire is indistinguishable, from outside,
    // from a broken selector — and reading it out of stdout is not a diagnosis, it is a guess.
    [[nodiscard]] const std::string &last_reject_reason() const { return last_reject_reason_; }

    explicit AffordanceManager(std::string managed_node_name = {});

    void reset();

    void monitor_execution(const std::shared_ptr<DSR::DSRGraph> &graph);
    bool consume_completion_event();
    bool is_executing(const std::shared_ptr<DSR::DSRGraph> &graph);
    bool publish_target(const std::shared_ptr<DSR::DSRGraph> &graph,
                        std::uint64_t parent_id,
                        float tx,
                        float ty,
                        float yaw,
                        float gain,
                        const std::function<void()> &on_node_inserted = {},
                        const std::function<void()> &on_edge_inserted = {});
    /// Rewrite ONLY the advertised gain of a standing offer. No epoch bump, no re-arm, no edge work.
    ///
    /// ★A STANDING OFFER'S PRICE GOES STALE, AND THE SELECTOR CHOOSES ON IT. The gain is computed when
    /// the producer publishes, but a producer holding "one live offer at a time" does not publish
    /// again while its offer stands -- so the number on the wire is frozen while the posterior it
    /// describes keeps sharpening underneath it. Measured 2026-08-24: afford_calib advertised 4.1745
    /// nats for minutes while its producer's own marginal gain had fallen to 0.356, a 12x
    /// over-valuation, and the selector was choosing against it.
    /// ★Deliberately NOT a republish. publish_target already records why: the epoch bumps on a CONTENT
    /// change and only on a content change, because "a value that changes for PROTOCOL reasons (a
    /// re-arm, a gain refresh) is not a new proposal". This is that gain refresh, made possible.
    bool refresh_gain(const std::shared_ptr<DSR::DSRGraph> &graph, float gain);

    bool release_execution_claim(const std::shared_ptr<DSR::DSRGraph> &graph);
    /// Release our claim on the affordance called `name`, held now or dropped by clear_current(), and no other. False when
    /// we have no claim on it.
    bool release_claim_named(const std::shared_ptr<DSR::DSRGraph> &graph, const std::string &name);

    // ══ THE EXECUTION CLAIM CARRIES WHAT IS BEING EXECUTED ═══════════════════════════════════════
    // ★★★THE PROTOCOL WAS INCOMPLETE AND THE PAIR DEADLOCKED ON IT (2026-08-23). Content flowed one
    // way — producer writes epistemic_target_x_m/_y_m/_yaw_rad — and what came back was `active`, a
    // BOOLEAN. So the consumer could say THAT it was executing and never WHAT. The moment the producer
    // was free to rewrite the proposal after acceptance, "accepted" identified nothing, and both agents
    // held a variable called "the target" whose values differed with NO TERM IN EITHER STATE that could
    // reveal it. Measured, both logs on one wall clock:
    //     room:       afford_room EXECUTING (controller-claimed) — target (2.25,-1.75) d=4.92m
    //                 best=4.86m no_progress=8.9s/25s
    //     controller: 'afford_room' republished its standpoint at (-1.25,-0.75), 2.55 m from the one
    //                 this approach committed to (-0.75,1.75) — DEFERRED
    // Both correct, both blind. Room's only instrument was "distance to MY latest is not shrinking",
    // which is equally consistent with a wedged robot, a dead planner, a stale localiser, or a consumer
    // doing exactly what it was told. It picked the wrong one and it had no way not to.
    //
    // ── WHY THIS IS AN EDGE AND NOT ATTRIBUTES ON THE AFFORDANCE NODE ────────────────────────────
    // ★★★BECAUSE `update_node` IS A WHOLE-NODE REPLACE, ON BOTH SYNC ENGINES. Verified in cortex:
    //   LWW  (core/types/lww_io.h): every attribute in `before` and not in `after` is published as
    //        `.deleted = true` — to every peer, not just locally.
    //   CRDT (api/dsr_crdt_sync_engine.cpp): `!node.attrs.contains(k)` ⇒ `reset()` the register,
    //        publish the reset, erase.
    // So a read-modify-write of a SHARED node races: get_node at t, peer writes at t+e, you write your
    // stale copy back at t+2e, and you either revert the peer's value (your timestamp is newer) or —
    // if the attribute was new — DESTROY IT GRAPH-WIDE. One writer per ATTRIBUTE is therefore NOT
    // sufficient on this engine; it takes one writer per NODE.
    // ★So the consumer's half of the protocol lives on an edge the CONSUMER OWNS:
    //       <our agent node> --[executing]--> <affordance node>
    // The producer writes only its node; the consumer writes only its edge. Safe by construction rather
    // than by timing, which is the only kind of safe worth having here.
    // ★AND IT SELF-CLEANS ON A CRASH, for free: cortex deletes an agent's node when its DDS participant
    // drops (dsr_api.cpp, participant `removed`/`dropped`), and delete_node erases the related edges. A
    // consumer that dies cannot leave a claim standing — which the `active` bool could and did.
    //
    // ── THE INVARIANTS. This is what makes the protocol COMPLETE ─────────────────────────────────
    //   1. edge exists  ⇒  its four attributes describe the pose actually being driven to.
    //   2. the producer measures progress against executing_target_*, NEVER against its own latest
    //      publication. (This alone retires the false no_progress above.)
    //   3. the consumer writes the edge BEFORE it starts driving, and updates it on EVERY change of
    //      what it drives to — INCLUDING its own repairs, which today the producer never learns about.
    //   4. executing_epoch < epistemic_target_epoch  ⇒  the consumer is on a stale proposal, and this
    //      is DETECTABLE BY BOTH SIDES. That is the term the old protocol lacked.
    //   5. no edge ⇒ nobody is driving; the producer may re-decide freely.
    // Each decision has an owner: the PRODUCER owns preemption (on 4 it either waits — now measuring
    // correctly — or withdraws), the CONSUMER owns switching (it may adopt a newer epoch at an approach
    // boundary, never silently). Two clocks running blind is what we are replacing.
    //
    // ── DEGRADATION DURING THE ROLLOUT, WHICH IS NOT OPTIONAL ────────────────────────────────────
    // The cortex header lands before the last agent is rebuilt, so for a while some peers write none of
    // this. Every reader below returns std::nullopt on a missing attribute and EVERY CALLER MUST FALL
    // BACK TO THE OLD BEHAVIOUR on nullopt. A protocol that half-breaks in the rebuild window is worse
    // than the one it replaces.
    struct ExecutingClaim
    {
        int   epoch = 0;          // the producer proposal this consumer accepted
        float x = 0.f, y = 0.f;   // the pose it is ACTUALLY driving to, after its own repairs
        float yaw = 0.f;
        std::uint64_t agent_node_id = 0;   // who is claiming it
    };

    // CONSUMER SIDE. Writes/updates the edge in ONE insert_or_assign_edge, so the four attributes can
    // never be seen apart. Call it with the FINAL pose — after every repair — on every cycle the target
    // decision is made; it is idempotent and only publishes when something actually changed.
    bool publish_executing(const std::shared_ptr<DSR::DSRGraph> &graph, std::uint64_t affordance_id,
                           int epoch, float x, float y, float yaw);
    // ── CLAIM OBSERVER: the consumer's claim history, for the episodic journal (common/episodic/em_journal.h) ──
    // A poller cannot see claims reliably: a selector switch deletes the `executing` edge with no outcome at all and
    // producers clear `aff_outcome` within a cycle. So the consumer, which KNOWS, reports each claim as it happens:
    //   Start  note_claim (publish_executing calls it), only when the claimed (affordance, epoch) changes — never on
    //          a pose-only update;
    //   End    "preempted" when the claim moves to another affordance/epoch or release_execution_claim drops it,
    //          or to_string(outcome) from mark_reached. At most one claim is open; an End always matches the Start
    //          before it. A pre-rollout producer (epoch 0: no `executing` edge is published for it) is still a claim
    //          the robot drives: the consumer calls note_claim with epoch 0, so the journal sees it (2026-10-18 — before
    //          that, every afford_room drive, a whole day of them, was missing from episodic memory).
    struct ClaimEvent
    {
        enum class Kind { Start, End } kind = Kind::Start;
        std::string affordance;   // the affordance node's name
        std::string producer;     // the agent node that CREATED it (from the creator bits of its id); "" = unknown
        std::string target;       // its parent node's name (the object / room / door it is about)
        std::string target_type;  // that parent's type
        std::string outcome;      // End: "preempted" or an aff_outcome word
        float gain = 0.f;         // Start: the quoted epistemic_gain; NaN = the node advertises none
        int epoch = 0;
        std::string kind_label;   // the node's aff_kind; "epistemic" when absent (the look-at-it offer, cortex)
        std::string contract;     // compact JSON {"policy","on_fail","timeout_ms"} of the resolved contract
    };
    void set_claim_observer(std::function<void(const ClaimEvent &)> observer) { claim_observer_ = std::move(observer); }
    // CONSUMER SIDE. Report a claim to the observer without publishing anything: ends the open claim as "preempted" if
    // (affordance, epoch) changed, then starts this one. publish_executing calls it; call it directly for a claim with
    // no producer epoch (epoch 0), which gets no `executing` edge. Idempotent, so it can run on every cycle.
    void note_claim(const std::shared_ptr<DSR::DSRGraph> &graph, std::uint64_t affordance_id, int epoch);

    // CONSUMER SIDE. Withdraw the claim. Called wherever the approach concludes.
    bool clear_executing(const std::shared_ptr<DSR::DSRGraph> &graph, std::uint64_t affordance_id);
    // CONSUMER SIDE. The epoch the producer is currently offering. nullopt = pre-rollout peer.
    [[nodiscard]] static std::optional<int> producer_epoch(const std::shared_ptr<DSR::DSRGraph> &graph,
                                                           std::uint64_t affordance_id);
    // PRODUCER SIDE. What the consumer says it is doing. nullopt = nobody claims it, or a pre-rollout
    // consumer — and those two are NOT the same, so the caller is told which by `claimed`.
    [[nodiscard]] static std::optional<ExecutingClaim> read_executing(
        const std::shared_ptr<DSR::DSRGraph> &graph, std::uint64_t affordance_id, bool *claimed = nullptr);
    // Our own agent node, found the way cortex itself finds an agent node: by type "agent" and the
    // agent_id attribute. NOT by name — the node is named "<agent_name> <id>" and reconstructing that
    // string is a second source of truth that can drift.
    [[nodiscard]] static std::optional<std::uint64_t> own_agent_node_id(
        const std::shared_ptr<DSR::DSRGraph> &graph);

    // ── TAKE AN AFFORDANCE OUT OF CONTENTION FOR A WHILE ─────────────────────────────────────────
    // The CONSUMER could not physically get there — repeated wedges, no footprint-feasible standpoint,
    // a goal the repair keeps landing on top of the object itself. That is NOT a completion (nothing was
    // observed) and NOT a defect in the producer's belief (the gain may be entirely real); it is a
    // statement about the APPROACH. Rejecting beats struggling: with other affordances on offer, grinding
    // at an unreachable one buys nothing and costs the robot.
    // Counted in selection ROUNDS rather than milliseconds so this stays clock-free — and it expires on
    // its own, because the world moves: an obstacle clears, the producer proposes a different viewpoint,
    // and the affordance deserves another chance without anyone having to remember to un-suppress it.
    // graph may be null (the suppression still applies locally); when present the refusal is RECORDED
    // on the node as epistemic_refused, which is a statement about the APPROACH — not a completion,
    // and not a claim that anything was observed.
    void suppress_target(const std::shared_ptr<DSR::DSRGraph> &graph, std::uint64_t node_id, int rounds);
    /// Restrict selection to the affordance node with this NAME (empty = no restriction, the default). Used by a
    /// consumer that sequences affordances itself (controller door passage): until that node is Offered,
    /// select_target returns nothing.
    /// `option` (2026-10-18) picks one of the options a PARAMETERISED node lists (aff_option_names, e.g. an object's
    /// `approach` sides): the target is that option's pose, the claim names it (executing_option), and an option the
    /// node does not list is not on offer. Empty = the node's own target, its default.
    void set_required_name(std::string name, std::string option = {})
    {
        required_name_   = std::move(name);
        required_option_ = std::move(option);
    }
    [[nodiscard]] const std::string &required_name() const { return required_name_; }
    [[nodiscard]] const std::string &required_option() const { return required_option_; }
    /// The pose (x, y, yaw) a parameterised node lists for `option` (aff_option_names / _x_m / _y_m / _yaw_rad);
    /// nullopt when it does not list it, or the lists are malformed.
    static std::optional<Eigen::Vector3f> option_pose(const std::shared_ptr<DSR::DSRGraph> &graph, const DSR::Node &node,
                                                      std::string_view option);
    /// Confine selection to affordances whose TARGET hangs (via the `parent` chain) under the room node with this NAME
    /// ("" = no restriction, the default). Set by the controller from a mission's `explore room_X` order; an affordance
    /// whose chain does not reach a room is not eligible. Rule + why: affordance_room_scope.h.
    void set_room_scope(std::string room) { room_scope_ = std::move(room); }
    [[nodiscard]] const std::string &room_scope() const { return room_scope_; }
    /// What the scope left out of the last select_target(), with where each one resolved to.
    [[nodiscard]] const std::vector<rc::affordance::ExcludedCandidate> &last_room_excluded() const { return last_room_excluded_; }

    // ── A VERDICT READ OFF THE MAP, REMEMBERED AGAINST THE MAP ───────────────────────────────────
    // "The body does not fit in that cell" and "there is no route to it and nowhere closer" are
    // decided from the planner grid in a few milliseconds and cost the robot no motion at all. So the
    // pair can complete standpoints at loop rate while the base never moves: measured live
    // 2026-08-19, 21648 `unreachable` reports in 30 minutes — about twelve every second — and in
    // simulation with ten producers, 922 completions for 108 observations.
    // ★THE CACHE IS NOT A RATE LIMIT. Two rate limits were tried in protocol_multi_bench first: a
    // per-producer backoff (insufficient — with ten agents the consumer just turns to the next one's
    // offer, so a per-agent limit cannot bound a global resource) and a global quiet period on the
    // consumer (bounded the churn and starved the useful work with it, 120 observations down to 42).
    // What works has no duration in it: the verdict is a function of (cell, robot pose, map), so it
    // is remembered against exactly those three and cannot outlive any of them. Each cell yields at
    // most one such verdict per pose per map, and a new one requires the robot to drive — which costs
    // physical time by construction, so no zero-cost cycle remains for a livelock to live in.
    // ★FAILS OPEN: with no robot pose or no rasterised map, nothing is suppressed.
    // The owner of the planner grid stamps its identity here once per cycle; selection then consults
    // the cache against it without every caller having to carry the hash around.
    void set_map_identity(std::size_t h) { map_identity_ = h; }
    void note_map_verdict(const Eigen::Vector2f &cell, const Eigen::Vector2f &robot);
    [[nodiscard]] bool has_map_verdict(const Eigen::Vector2f &cell,
                                       const std::optional<Eigen::Vector2f> &robot) const;

    // Grounded EFE selection weights: G = λ_cost·nav_dist − epistemic_gain (nats). switch_margin is
    // the commitment hysteresis (a held affordance must be beaten by this many nats to be dropped).
    void set_selection_params(float lambda_cost, float switch_margin);

    // ── ROOM-vs-OBJECT ARBITRATION ────────────────────────────────────────────────────────────────
    // Scale applied to a ROOM affordance's epistemic gain WHILE at least one non-room affordance is
    // also in the running. Both gains are quoted in nats and the selector treats them as one currency,
    // but they are not equally spendable: re-localising is a standing background need that recovers on
    // its own and can be paid at any time, while an object's look is opportunistic — the robot is near
    // it NOW, and the chance is gone once it drives away. A room affordance that wins every contest
    // starves the objects permanently, which is what this expresses a preference against.
    // ★A PREFERENCE, NOT A GATE. The room can still win on a large enough gain, which is exactly what
    // should happen when the pose belief has genuinely degraded. 1.0 = no preference (old behaviour);
    // it is inert whenever no object affordance is competing, so a lost robot in an empty room is
    // unaffected. The principled fix is in whichever producer is overstating its ΔH — this is the
    // arbitration knob, not a correction to either belief.
    void set_room_gain_scale(float scale);

    // robot_pos (room frame) feeds the nav-cost term. Pass std::nullopt (the default) to ignore
    // distance entirely — selection then uses epistemic_gain + hysteresis only. Do NOT pass a
    // Zero vector to mean "unknown": that would score every affordance by its distance from the
    // room origin (0,0), a real coordinate bias, not a disabled nav-cost.
    std::optional<Target> select_target(const std::shared_ptr<DSR::DSRGraph> &graph,
                                        std::optional<Eigen::Vector2f> robot_pos = std::nullopt);
    // ★NAMED COST TERMS (2026-12-08, place preferences; the battery design's energy price uses the same hook). Each term
    //   returns the expected cost in NATS (≥ 0) of the outcome an affordance leads to; select_target subtracts the sum
    //   from its score: G = λ·dist − gain + Σ terms. Evaluated once per affordance per call; the values ride on
    //   last_candidates() so the log, the EFE plot and explanations can name them. No term registered ⇒ the score is
    //   bit-identical to before (other consumers' pins depend on it — affordance_protocol_test no_terms_unchanged).
    using CostTerm = std::function<float(DSR::DSRGraph &, const DSR::Node &affordance, const Target &)>;
    void set_cost_term(std::string name, CostTerm f) { cost_terms_[std::move(name)] = std::move(f); }
    void clear_cost_term(const std::string &name) { cost_terms_.erase(name); }
    // ★ THE OUTCOME IS REQUIRED, NOT DEFAULTED. A default would let every existing call site keep
    // compiling while silently claiming "satisfied", which is exactly the conflation this parameter
    // exists to end — and it would be invisible, because the wrong value looks like a successful look.
    // Making it explicit forces each terminal path to say what actually happened.
    // ★WHO COMPLETED IT. mark_reached is the ONLY writer that clears epistemic_pending, so every
    // completion — including the phantom ones logged with the robot 3.11 m from the cell — passes
    // through here. source_location names the caller in one run instead of reading every call site.
    void mark_reached(const std::shared_ptr<DSR::DSRGraph> &graph, rc::affordance::Outcome outcome,
                      std::source_location loc = std::source_location::current());
    // ★ Task 3e (3) — A HAND-BACK COMPLETES THE NODE IT NAMES (rtD1h leg 5). A consumer decides a verdict in one cycle and may
    // report it in a later one; by then the CURRENT claim can be another affordance (the door passage moved to `approach`, the
    // selector claimed it), and mark_reached stamped the cross's Unreachable on the approach while the cross stayed Executing
    // with nobody driving it. complete_claim(node_id) completes THAT node: through mark_reached when it is still current;
    // otherwise only if it is still OUR claim (Executing — the consumer abandoned it but never released it): outcome on, flags
    // off, our executing edge dropped, the current claim untouched. false = nothing of ours to complete (gone, or Offered /
    // Completed — re-offered or released meanwhile; the verdict is about a claim that no longer exists).
    bool complete_claim(const std::shared_ptr<DSR::DSRGraph> &graph, std::uint64_t node_id, rc::affordance::Outcome outcome,
                        std::source_location loc = std::source_location::current());

    // Producer side: how the affordance this manager owns last ended. Valid after
    // consume_completion_event() returns true; Outcome::None before any completion.
    [[nodiscard]] rc::affordance::Outcome last_outcome() const { return last_outcome_; }

    /// The affordance node this manager owns (0 until published). Lets an agent's graph-signal slot
    /// recognise a change to ITS OWN affordance and latch the completion at the instant it happens,
    /// instead of waiting for the next poll — see monitor_execution's note on the missed-edge race.
    [[nodiscard]] std::uint64_t managed_node_id() const { return managed_node_id_; }

    // ── NO TWO IN A ROW ───────────────────────────────────────────────────────────────────────────
    // The affordance that was just completed is skipped by the next selection, however good its score.
    // Its producer re-offers it within a cycle or two (that is the protocol working as designed), and
    // its epistemic gain has not yet had time to fall — so the same affordance wins again immediately
    // and the robot loops on one object while everything else waits. Suppression lifts as soon as a
    // DIFFERENT affordance is selected, so this forbids repetition, not revisiting.
    // Name of the affordance suppressed on the last select_target call; empty when none was.
    [[nodiscard]] const std::string &suppressed_name() const { return suppressed_name_; }
    void clear_current();
    bool has_current() const;
    std::string current_name() const;

private:
    enum class State
    {
        Idle,
        Searching,
        Following,
        Claiming,
        Completing
    };

    enum class ProtocolState
    {
        Missing,
        Offered,
        Executing,
        Completed,
        Invalid
    };

    static std::string_view state_name(State state);
    static std::string_view protocol_state_name(ProtocolState state);
    static ProtocolState decode_protocol_state(bool active, bool pending);

    void transition_to(State next, std::string_view reason, std::uint64_t node_id = 0, std::string_view node_name = {});
    void log_observation(std::uint64_t node_id,
                         std::string_view node_name,
                         bool active,
                         bool pending,
                         float x,
                         float y,
                         float yaw,
                         float gain);
    void reset_observation();

    std::optional<Target> read_target(const std::shared_ptr<DSR::DSRGraph> &graph, const DSR::Node &node) const;
    std::optional<DSR::Node> get_managed_node(const std::shared_ptr<DSR::DSRGraph> &graph);
    rc::affordance::Outcome last_outcome_ = rc::affordance::Outcome::None;

    bool read_managed_flags(const std::shared_ptr<DSR::DSRGraph> &graph, bool &active, bool &pending);

    std::string managed_node_name_;
    std::uint64_t managed_node_id_ = 0;
    bool waiting_completion_ = false;
    // ★★★HAVE WE ACTUALLY SEEN THIS ARMING PENDING? publish_target() sets waiting_completion_
    // OPTIMISTICALLY, so if the next poll reads pending==false — a stale read of a node we just armed —
    // the "pending -> not pending" edge fires and a completion is declared with NO consumer
    // involvement at all. Measured 2026-08-19: completions climbing 389→392 while the robot sat still
    // 2.3–3.1 m from the offered cell and the consumer held no target. The producer was completing its
    // own offers, never marking the cell visited (the robot was not there), re-offering it, and the
    // consumer answered "just-completed". Neither agent was driving the robot.
    // ★Same defect, same cure as RoomSceneGraph::armed_seen_live_: a LEVEL may only be believed as an
    // EDGE once the level has actually been observed on the other side first.
    bool pending_seen_ = false;
    bool completion_detected_ = false;
    bool last_managed_active_ = false;
    bool last_managed_pending_ = true;

    std::uint64_t current_affordance_id_ = 0;
    std::uint64_t abandoned_claim_id_ = 0;   ///< a claim clear_current() dropped; release_execution_claim frees it
    std::string current_affordance_name_;
    // Grounded EFE selection (set_selection_params): nav-cost weight (nats/m) + hysteresis (nats).
    float select_lambda_cost_ = 0.2f;
    float select_switch_margin_ = 0.5f;
    float select_room_gain_scale_ = 1.0f;   // see set_room_gain_scale
    std::map<std::string, CostTerm> cost_terms_;   // set_cost_term
    // ★★★THE NODE IS NOT THE AFFORDANCE. "Do not immediately re-take the one that just finished" is
    // right for an object affordance, which owns its node. But room_concept publishes EVERY standpoint
    // through the single `afford_room` node, so keying this on the NODE ID blacklists ALL room
    // exploration from the first completion onwards. Measured live 2026-08-19 19:27: room held one
    // offer 1.96 m away for 60 s straight while the consumer logged
    //     tgt=0 plan=0 reject=just-completed elig=0
    // every 200 ms, robot moved 0.47 m. The only thing that clears this is the yield, and the yield
    // needs `suppressed_target`, which is assigned only inside the Offered branch the candidate never
    // reaches — so it never cleared.
    // ★So remember WHICH STANDPOINT finished, not merely which node. A different cell on the same node
    // is a different affordance and must be selectable at once. Same category error as suppress_target
    // (node-keyed, retires the whole channel) and as the first refusal-hold attempt.
    std::uint64_t last_completed_id_ = 0;   // skip this one on the next selection (see suppressed_name)
    // ★★★THE STANDPOINT WE ARE ACTUALLY EXECUTING, captured when we CLAIM it. mark_reached used to
    // recover it by RE-READING the node — but the producer overwrites that node with the NEXT cell as
    // soon as it sees the completion, so the read returned the incoming cell and we recorded it as
    // "just completed". We then suppressed exactly the cell we were supposed to take. Measured
    // 2026-08-19: robot arrived at (-1.00,+3.62) to 0.11 m, room offered (-3.50,+1.62) — 3.2 m away —
    // and the consumer rejected it as just-completed, 72% of cycles, robot issuing NO command for 48 s.
    // ★Identity must be carried as DATA at the moment of the decision, never inferred later from
    // mutable shared state. Reading a shared register to find out what you yourself just did is a race.
    float claimed_x_ = 0.f, claimed_y_ = 0.f;
    float claimed_yaw_ = 0.f;   // the BEARING claimed — for an Orient this, not the pose, is the request
    bool  claimed_pose_known_ = false;
    float last_completed_x_ = 0.f, last_completed_y_ = 0.f;
    float last_completed_yaw_ = 0.f;
    bool  last_completed_pose_known_ = false;
    // node id -> selection rounds still to skip. See suppress_target: the consumer could not reach it.
    std::map<std::uint64_t, int> unreachable_rounds_;
    // ★★★WHEN EACH AFFORDANCE WAS LAST REFUSED. A refusal is a statement about the robot's CURRENT
    // situation, so re-offering it to the executor on the very next cycle is guaranteed to be refused
    // again — nothing can have changed in 50 ms. Without this the "yield rather than idle" rule below
    // re-takes the affordance it just refused, and producer and consumer spin at loop rate:
    //     REFUSED: already at this standpoint on the first cycle
    //     NONE ELIGIBLE — [afford_room (JustCompleted)]
    //     'afford_room' was the only affordance on offer — taking it again rather than idling
    //     REFUSED: already at this standpoint ...            (measured: ~104 completions/min)
    // ★The yield itself is RIGHT — a rule that can halt the agent for ever is a deadlock, not a
    // preference. What it lacked was any notion of time: it is only safe to retry once something
    // could have changed. So the yield still happens, just not before then.
    // ★KEYED ON THE STANDPOINT, NOT THE NODE. room_concept publishes EVERY standpoint through the one
    // `afford_room` node, so blocking the node would freeze all exploration for the hold; blocking the
    // POSE blocks only the spot that was actually refused and lets a different cell through at once.
    struct RefusedSpot { float x = 0.f, y = 0.f; std::uint64_t when_ms = 0; };
    std::map<std::uint64_t, RefusedSpot> refused_at_ms_;
    // ── MAP-ONLY VERDICTS, remembered against the map that produced them (see note_map_verdict) ──
    // (cell, pose) pairs already decided against on the CURRENT grid. Dropped whole when the grid's
    // identity moves: an answer cannot outlive the thing that made it true.
    std::set<std::pair<std::int64_t, std::int64_t>> map_verdicts_;
    std::size_t map_verdict_hash_ = 0;
    std::size_t map_identity_ = 0;
    std::string   suppressed_name_;         // what that skip cost, for the viewer
    std::uint64_t last_selected_id_ = 0;   // for commitment hysteresis across cycles
    std::vector<Candidate> last_candidates_;
    std::string required_name_;        // set_required_name: "" = every affordance competes
    std::string required_option_;      // set_required_name: the option of that node ("" = its default)
    std::string room_scope_;           // set_room_scope: "" = every room competes
    std::vector<rc::affordance::ExcludedCandidate> last_room_excluded_;
    std::string room_scope_log_key_;   // the last [aff-select] scope line printed: once per change
    std::string last_reject_reason_;   // all affordances evaluated in the last select_target()
    State state_ = State::Idle;
    std::optional<bool> last_observed_active_;
    std::optional<bool> last_observed_pending_;
    std::string selected_target_debug_report_;
    // The claim observer (set_claim_observer) and the claim it last reported started and not yet ended.
    std::function<void(const ClaimEvent &)> claim_observer_;
    std::optional<ClaimEvent> open_claim_;
    std::uint64_t open_claim_id_ = 0;
    ClaimEvent describe_claim(const std::shared_ptr<DSR::DSRGraph> &graph, std::uint64_t affordance_id, int epoch) const;
    void end_claim(std::string outcome);
};

namespace affordance
{
/// The key (`room_id`) of the room an affordance's target is in: up its parent chain to the first room node. nullopt
/// when the chain reaches no room or that room carries no room_id. For cost-term writers (place preferences).
std::optional<std::uint64_t> target_room_key(DSR::DSRGraph &G, const DSR::Node &affordance);
/// The names of the door nodes on an affordance's parent chain (a door's approach/open/cross offers hang under it).
std::vector<std::string> target_doors(DSR::DSRGraph &G, const DSR::Node &affordance);
}   // namespace affordance

} // namespace rc