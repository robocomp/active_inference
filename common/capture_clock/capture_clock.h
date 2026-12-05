// common/capture_clock/capture_clock.h — ONE time base for every elapsed-time quantity of an agent: SCENE time. SHARED, DSR-free.
//
// ET1 (shared-engine; owner rulings 12-05, fix rounds 1-2). Every per-step quantity of the object engine — process noise, the
// permanence jump probability, the volatility memory, stale aging, birth and removal evidence, the settled run and the cooldown —
// runs on the time of the SCENE, never on the agent's steady clock.
//
// ★What the stamps are. The capture stamps the producer puts on frames, sweeps and odometry (robot_concept: mask/zed, lidar3D, the
// robot node's robot_current_speed_timestamp) are the PRODUCER's WALL clock — under Webots, not sim time. The producer ships the sim
// clock beside the twist (robot_current_speed_sim_timestamp, robot_current_speed_simulated), so scene time is the wall stamp mapped
// through SimClockRate (consecutive (wall, sim) samples; the identity on real hardware). Every duration below is taken between
// MAPPED stamps (SceneTime::map); the raw stamps stay what RT pinning reads.
//
// Pieces, small on purpose, read by the engine plumbing, the shared tracker's birth evidence and PMB alike:
//   SimClockRate  — wall → producer sim clock by consecutive twist samples (moved here from common/rt_twist, which aliases it).
//   StreamClock   — ONE stream's raw scene Δt (its own last stamp). A repeat (the same stamp) and an out-of-order stamp (older than
//                   the last) both return 0 and are COUNTED separately — a channel never reads another channel's stamps (N1).
//   SceneClock    — the latest scene stamp of any stream (frames, sweeps, odometry): scene time's "now" for the sites with no fresh
//                   frame of their own (stale aging, agent-side timeouts). Advances only with stamps: a paused simulator ages nothing.
//   LookAcf       — the detector's MEASURED within-cell autocorrelation of its detect/miss verdicts, r(Δt), by scene time
//                   (common/concept_manifest/mask_acf_by_time.csv; mask_detection_table.h loads it).
//   LookHistory   — one object's looks on ONE channel: what each new look is worth (N_eff, see below).
//
// What a look is worth (fix round 2, N2). The measured within-cell ACF is NOT exponential: chair r = 0.74 at 0.1 s, 0.50 at 1-1.5 s,
// 0.17 at 3-4 s, where AR(1) from lag 1 gives 0.07 and 0.001; nightstand stays 0.5-0.67 out to 4 s, table and hood 0.84-1.0
// (docs/superpowers/results/2026-12-05-mask-acf.tables.md). So the look weight comes from the measured r(Δt) itself, not from a
// tanh: the equal-weight effective sample size of n looks at times t_i is
//         N_eff = n² / Σ_ij r(|t_i − t_j|)              (the variance of the mean of n correlated verdicts, Σ over ρ(k)),
// and a look adds the N_eff it raises. The agents' counts (Tracker.BirthFrames 8, Model.ExistenceRemoveFrames 15, the per-look
// log-ratios) were set in frames at the nominal period T₀, so a look is expressed in NOMINAL LOOKS: u = N_nom⁻¹(N_eff), where
// N_nom(k) is the N_eff of k looks at steady T₀ under the same r. A look's span = u_after − u_before. At the nominal rate u = k:
// every span is 1 (to roundoff) and every threshold sits where the count put it; at any other rate, or after a gap, the threshold is
// reached at the same N_eff. Order-free (Σ over pairs), so an out-of-order look of the same channel counts with its true time.
// ⚠ Model choices, flagged: r is the measured table made non-increasing (pool-adjacent-violators weighted by pairs — the detector's
// persistence does not grow with time; the raw bins wobble from route sampling, e.g. refrigerator 0.34 at 1-2 s, 0.73 at 3-4 s),
// interpolated linearly between bin centres from r(0) = 1, and HELD at its last value beyond the last measured bin (3.5 s): the
// re-entry pairs that would measure longer gaps are 0-4 per class (unmeasurable), and holding is the reading that claims no
// decorrelation the data does not show. The equal-weight N_eff can dip when a look is nearly a repeat; the span is then 0 (a look
// never subtracts) and the nominal-look count resumes from the highest u reached.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <vector>

namespace rc::capture
{

// ── wall → producer sim clock (verbatim from common/rt_twist, Task 9; rt_twist.h now aliases this) ─────────────────────────────
// sim_at(wall) maps a WALL instant onto the producer's sim clock by the last two samples: sim_last + (wall − wall_last)·r, r = Δsim/Δwall
// between those two CONSECUTIVE samples (a pause is Δsim = 0, so nothing is integrated). Unobserved (real hardware) ⇒ the identity.
// A restart (sim stepping back) re-anchors.
class SimClockRate
{
public:
    void observe(std::int64_t wall_ms, std::int64_t sim_ms)
    {
        if (wall_ms <= 0 or sim_ms <= 0 or (n_ > 0 and wall_ms <= wall_[1])) return;   // the same sample again, or out of order
        if (n_ > 0 and sim_ms < sim_[1]) n_ = 0;                                         // the simulator restarted
        wall_[0] = wall_[1]; sim_[0] = sim_[1];
        wall_[1] = wall_ms; sim_[1] = sim_ms;
        n_ = std::min(n_ + 1, 2);
    }
    [[nodiscard]] double rate() const
    {
        return n_ < 2 ? 1.0 : double(sim_[1] - sim_[0]) / double(wall_[1] - wall_[0]);
    }
    [[nodiscard]] double sim_at(std::int64_t wall_ms) const
    {
        if (n_ == 0) return double(wall_ms);
        return double(sim_[1]) + double(wall_ms - wall_[1]) * rate();
    }
    [[nodiscard]] double interval_s(std::int64_t wall_then, std::int64_t wall_now) const
    {
        return std::max(0.0, sim_at(wall_now) - sim_at(wall_then)) * 1e-3;
    }
    [[nodiscard]] bool observed() const { return n_ > 0; }
private:
    std::int64_t wall_[2] = {0, 0}, sim_[2] = {0, 0};
    int n_ = 0;
};

// The latest scene stamp of any stream (scene ms) — scene time's "now".
struct SceneClock
{
    std::uint64_t now_ms = 0;
    void observe(std::uint64_t scene_ms) { now_ms = std::max(now_ms, scene_ms); }
    // Scene time elapsed since `then_ms` (s); −1 when either is unknown, 0 when `then_ms` is not in the past.
    float since(std::uint64_t then_ms) const
    {
        if (now_ms == 0 or then_ms == 0) return -1.0f;
        return now_ms > then_ms ? float(double(now_ms - then_ms) * 1e-3) : 0.0f;
    }
};

// The agent's scene time: the producer's sim rate and the scene clock. map() turns a producer wall stamp into scene ms.
struct SceneTime
{
    SimClockRate rate;
    SceneClock   clock;
    std::uint64_t map(std::uint64_t wall_ms) const
    {
        if (wall_ms == 0) return 0;
        const double s = rate.sim_at(static_cast<std::int64_t>(wall_ms));
        return s > 0.0 ? static_cast<std::uint64_t>(std::llround(s)) : 0;
    }
    void observe_wall(std::uint64_t wall_ms) { if (const auto s = map(wall_ms); s) clock.observe(s); }
};

// One stream's raw scene interval. advance() once per capture of THIS stream (scene ms): the interval (s) since its previous
// capture, −1 when there is none (the first capture, an unstamped producer), 0 for a repeat (counted) or an out-of-order stamp
// (counted; the stream keeps its newest stamp). A caller that must not lose an out-of-order capture reads `last_out_of_order`.
struct StreamClock
{
    std::uint64_t last_ms = 0;
    float         dt_s    = -1.0f;
    long          n_repeat = 0, n_out_of_order = 0;
    bool          last_out_of_order = false;

    float advance(std::uint64_t stamp_ms)
    {
        last_out_of_order = false;
        if (stamp_ms == 0) return dt_s = -1.0f;
        if (last_ms == 0) { last_ms = stamp_ms; return dt_s = -1.0f; }
        if (stamp_ms == last_ms) { ++n_repeat; return dt_s = 0.0f; }
        if (stamp_ms < last_ms) { ++n_out_of_order; last_out_of_order = true; return dt_s = 0.0f; }
        dt_s = float(double(stamp_ms - last_ms) * 1e-3);
        last_ms = stamp_ms;
        return dt_s;
    }
    void reset() { *this = StreamClock{}; }
};

// The detector's measured within-cell ACF r(Δt) (see the header) and the nominal-look map for one nominal period T₀.
struct LookAcf
{
    std::vector<double> t_s{0.0}, r{1.0};   // knots, t ascending, r non-increasing; r(0) = 1
    double r_inf = 1.0;                      // held beyond the last knot
    bool   pooled = false;                   // the class's own ACF was unmeasurable: the pooled one
    double nominal_s = 0.1;                  // T₀ the nominal map is built for
    std::vector<double> rj;                  // r(j·T₀), j = 1..J (J·T₀ ≤ the last knot)
    double A = 0.0, B = 0.0;                 // Σ r_j, Σ j·r_j over j = 1..J

    bool valid() const { return t_s.size() >= 2; }
    double support() const { return t_s.back(); }

    double operator()(double dt) const
    {
        dt = std::abs(dt);
        if (dt >= t_s.back()) return r_inf;
        const auto it = std::upper_bound(t_s.begin(), t_s.end(), dt);
        const std::size_t i = std::size_t(it - t_s.begin());   // t_s[i-1] <= dt < t_s[i]
        const double a = t_s[i - 1], b = t_s[i], w = (dt - a) / std::max(b - a, 1e-12);
        return (1.0 - w) * r[i - 1] + w * r[i];
    }

    // Build from measured bins (centre, value, pairs; NaN values skipped): weighted pool-adjacent-violators to a non-increasing
    // sequence, anchored at r(0) = 1, then the nominal map for T₀.
    static LookAcf from_bins(const std::vector<double>& centre_s, const std::vector<double>& value, const std::vector<double>& pairs,
                             double nominal_s)
    {
        struct Blk { double w, v, t0, t1; int n; };
        std::vector<Blk> st;
        for (std::size_t i = 0; i < centre_s.size(); ++i)
        {
            if (not std::isfinite(value[i]) or not (pairs[i] > 0.0)) continue;
            st.push_back({pairs[i], value[i], centre_s[i], centre_s[i], 1});
            while (st.size() >= 2 and st[st.size() - 2].v < st.back().v)   // violates non-increasing: pool
            {
                Blk b = st.back(); st.pop_back();
                Blk& a = st.back();
                a.v = (a.w * a.v + b.w * b.v) / (a.w + b.w); a.w += b.w; a.t1 = b.t1; a.n += b.n;
            }
        }
        LookAcf f;
        f.nominal_s = nominal_s;
        // knots at each ORIGINAL bin centre, value = its pooled block's (a pooled block is flat over its centres)
        std::vector<double> cs, vs;
        for (std::size_t i = 0; i < centre_s.size(); ++i)
            if (std::isfinite(value[i]) and pairs[i] > 0.0) { cs.push_back(centre_s[i]); }
        for (const auto& b : st) for (int k = 0; k < b.n; ++k) vs.push_back(std::min(1.0, b.v));
        for (std::size_t i = 0; i < cs.size() and i < vs.size(); ++i) { f.t_s.push_back(cs[i]); f.r.push_back(vs[i]); }
        f.r_inf = f.r.back();
        f.build_nominal();
        return f;
    }

    void build_nominal()
    {
        rj.clear(); A = B = 0.0;
        if (not (nominal_s > 0.0)) return;
        for (int j = 1; j * nominal_s <= support() + 1e-12; ++j)
        {
            const double v = (*this)(j * nominal_s);
            rj.push_back(v); A += v; B += j * v;
        }
    }
    // N_eff of k looks at steady T₀: k² / (k + 2 Σ_{j=1}^{k−1} (k − j) r(j·T₀)), r held beyond the last knot.
    double n_nom(double k) const
    {
        if (k <= 0.0) return 0.0;
        if (k <= 1.0) return k;
        const long K = static_cast<long>(k);
        const long J = static_cast<long>(rj.size());
        double s;
        if (K - 1 <= J)
        {
            s = 0.0;
            for (long j = 1; j <= K - 1; ++j) s += double(K - j) * rj[std::size_t(j - 1)];
        }
        else
        {
            const double m = double(K - J - 1);   // j = J+1 .. K−1
            s = double(K) * A - B + r_inf * m * (m + 1.0) / 2.0;
        }
        return double(K) * double(K) / (double(K) + 2.0 * s);
    }
    // The nominal-look count u with N_nom(u) = n_eff (linear between integers; u = n_eff below one look).
    double nominal_looks(double n_eff) const
    {
        if (n_eff <= 1.0) return std::max(0.0, n_eff);
        long lo = 1, hi = 2;
        constexpr long kMax = 100'000'000;   // ⚠ numerical search bound (10⁸ nominal looks), not a model constant
        while (n_nom(double(hi)) < n_eff and hi < kMax) { lo = hi; hi *= 2; }
        if (n_nom(double(hi)) < n_eff) return double(hi);
        while (hi - lo > 1) { const long mid = lo + (hi - lo) / 2; (n_nom(double(mid)) < n_eff ? lo : hi) = mid; }
        const double a = n_nom(double(lo)), b = n_nom(double(hi));
        return double(lo) + (b > a ? (n_eff - a) / (b - a) : 0.0);
    }
};

// One object's looks on ONE channel (scene seconds). add() returns the look's worth in nominal looks (see the header).
struct LookHistory
{
    std::deque<double> recent;       // look times within the ACF's support of the newest, ascending
    double t_max = -std::numeric_limits<double>::infinity();
    long   n = 0, n_old = 0;         // all looks; those pruned out of `recent` (beyond the support: r = r_inf with every new look)
    double S = 0.0;                  // Σ_ij r(|t_i − t_j|)
    double u = 0.0;                  // the nominal looks reached
    float  span = 0.0f;              // the last add()'s value

    double n_eff() const { return S > 0.0 ? double(n) * double(n) / S : 0.0; }

    float add(double t_s, const LookAcf& acf)
    {
        for (const double t : recent) if (std::abs(t - t_s) < 5e-4) return span = 0.0f;   // the same capture again: no new look
        double c = 0.0;
        for (const double t : recent) c += acf(t_s - t);
        c += double(n_old) * acf.r_inf;
        S += 1.0 + 2.0 * c;
        ++n;
        recent.insert(std::upper_bound(recent.begin(), recent.end(), t_s), t_s);
        t_max = std::max(t_max, t_s);
        while (not recent.empty() and recent.front() < t_max - acf.support()) { recent.pop_front(); ++n_old; }
        const double un = acf.nominal_looks(n_eff());
        span = float(std::max(0.0, un - u));
        u = std::max(u, un);
        return span;
    }
};

}  // namespace rc::capture
