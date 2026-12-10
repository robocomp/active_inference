// common/capture_clock/mask_detection_table.h — ONE parser for the measured mask-detector tables. SHARED.
//
// ET1 fix round 2 (owner ruling (c), PMB prep): the ZED mask detector's measured tables are read here, once, by every consumer —
// countable_concept's look weights and PMB's birth (feat/model-birth's countable_pmb.h carries a copy of DetectionTable /
// load_detection_table; on its rebase it reads this one instead). Both files share one schema, "class,kind,fov_bin,range_bin,D,E,value":
//   common/concept_manifest/mask_pd_by_visibility.csv   P_D by visibility, lag-1 within-cell rho, clutter, confusions
//                                                       (docs/superpowers/results/2026-12-05-mask-correlation.py --csv, feat/model-birth)
//   common/concept_manifest/mask_acf_by_time.csv        the within-cell ACF by scene time (kind acf; fov_bin/range_bin = the bin's
//                                                       edges in ms; E = pairs; an 8th column L = the bin's moving-block length)
//                                                       (docs/superpowers/results/2026-12-05-mask-acf.py --csv)
// ⚠ IN-SAMPLE SENSOR MEASUREMENTS (base world, the two FD1 dump runs, route-dependent), not tuned constants.
// DetectionTable / load_detection_table below are VERBATIM from countable_pmb.h (f8965eb2), moved to namespace rc::capture.
// Locale: numbers through std::from_chars only (CLAUDE.md).
#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "capture_clock.h"

namespace rc::capture
{

// ── the measured detection table ────────────────────────────────────────────────────────────────────────────────────
struct DetectionTable
{
    std::vector<float> fov_edges, range_edges;   // bins (e0, e1], ...; fov: share of the box's horizontal angular extent in the FOV
    std::vector<float> pd;                       // nf × nr, Jeffreys posterior means, empty cells filled (see load)
    float rho = 0.0f;                            // lag-1 frame correlation within visibility cells, per rho_dt_s (0 = unmeasurable)
    float rho_dt_s = 0.0f;                       // the elapsed time ρ was measured at (the dumps' median spacing)
    float clutter_rate = 0.0f;                   // residual false masks per frame: on no object of another class (Jeffreys)
    struct Confusion { float p = 0.0f, rho = 0.0f; };   // P(a mask of this class | an object of class c2 in view), its persistence
    std::map<std::string, Confusion> confusion;  // keyed by c2
    // A per-step correlation from the per-measurement one: elapsed time, not frames (review N1, owner: every per-step quantity on
    // elapsed time). ρ^(Δt/Δt_dump) for the measured chain; no clamp needed (0 ≤ ρ < 1 stays there).
    float rho_over(float r, float dt_s) const
    {
        if (not (r > 0.0f) or not (dt_s > 0.0f) or not (rho_dt_s > 0.0f)) return 0.0f;
        return std::pow(std::min(r, 1.0f), dt_s / rho_dt_s);
    }
    int nf() const { return static_cast<int>(fov_edges.size()) - 1; }
    int nr() const { return static_cast<int>(range_edges.size()) - 1; }
    bool valid() const { return nf() > 0 and nr() > 0 and pd.size() == static_cast<std::size_t>(nf() * nr()); }
    // ★Bilinear between bin CENTRES (flagged interpolation of a binned measurement, no parameter): each cell is the bin's average,
    // read at its centre; P_D = 0 at fov = 0 (an object wholly out of view is never detected); constant beyond the outer centres.
    // A piecewise-constant table jumps from 0 to the first bin's value at the FOV edge, and a grid cell's centre a few cm outside
    // the FOV then reads 0 where the object 5 cm inside reads the bin — the discretisation error that left real objects at the edge of
    // the view with r ≈ 0 (review fix round 1, the bed's under-confidence).
    float operator()(float fov, float range) const
    {
        if (not valid() or not (fov > 0.0f)) return 0.0f;
        const auto centre = [](const std::vector<float>& e, int i) { return 0.5f * (e[i] + e[i + 1]); };
        // the fov axis: (0, P=0) then the bin centres
        const auto fov_at = [&](int ri)
        {
            const auto at = [&](int fi) { return pd[static_cast<std::size_t>(fi * nr() + ri)]; };
            if (fov <= centre(fov_edges, 0)) return at(0) * fov / centre(fov_edges, 0);
            for (int fi = 0; fi + 1 < nf(); ++fi)
                if (fov <= centre(fov_edges, fi + 1))
                {
                    const float a = centre(fov_edges, fi), b = centre(fov_edges, fi + 1), t = (fov - a) / std::max(b - a, 1e-6f);
                    return (1.0f - t) * at(fi) + t * at(fi + 1);
                }
            return at(nf() - 1);
        };
        // the range axis: between the bin centres; the last bin is open (> 8 m), so its "centre" is its lower edge
        const auto rc = [&](int ri) { return ri + 1 < nr() ? centre(range_edges, ri) : range_edges[ri]; };
        if (range <= rc(0)) return fov_at(0);
        for (int ri = 0; ri + 1 < nr(); ++ri)
            if (range <= rc(ri + 1))
            {
                const float t = (range - rc(ri)) / std::max(rc(ri + 1) - rc(ri), 1e-6f);
                return (1.0f - t) * fov_at(ri) + t * fov_at(ri + 1);
            }
        return fov_at(nr() - 1);
    }
};

// Read one class from the CSV written by docs/superpowers/results/2026-12-05-mask-correlation.py --csv. std::from_chars only (the
// agents run under es_ES). Each cell is (D + ½)/(E + 1), the Jeffreys posterior mean — so a measured 261/261 is 0.998, not 1 (review
// M3: the rate of ONE bed must not reach certainty). ★An empty cell (E = 0) takes its fov row's pooled posterior mean, an empty row
// the class's: a flagged fill-in where nothing was measured (e.g. beyond 8 m, where FD1 had no eligible pairs).
inline std::optional<DetectionTable> load_detection_table(const std::string& path, const std::string& cls, std::string* why = nullptr)
{
    std::ifstream f(path);
    if (not f) { if (why) *why = "cannot open " + path; return std::nullopt; }
    DetectionTable t;
    std::map<std::pair<int, int>, std::pair<long, long>> cells;
    std::string line;
    const auto num = [](std::string_view s, auto& out) { return std::from_chars(s.data(), s.data() + s.size(), out).ec == std::errc{}; };
    while (std::getline(f, line))
    {
        if (line.starts_with("#"))
        {   // "... fov_edges a b c ; range_edges_m d e f"
            const auto parse = [&](std::string_view key, std::vector<float>& out)
            {
                const auto k = line.find(key);
                if (k == std::string::npos) return;
                std::string_view rest(line); rest.remove_prefix(k + key.size());
                out.clear();
                while (not rest.empty())
                {
                    while (not rest.empty() and rest.front() == ' ') rest.remove_prefix(1);
                    if (rest.empty() or rest.front() == ';') break;
                    const auto e = rest.find(' ');
                    float v; if (num(rest.substr(0, e), v)) out.push_back(v);
                    if (e == std::string_view::npos) break;
                    rest.remove_prefix(e);
                }
            };
            parse("fov_edges ", t.fov_edges);
            parse("range_edges_m ", t.range_edges);
            std::vector<float> dt;
            parse("rho_dt_ms ", dt);
            if (not dt.empty()) t.rho_dt_s = dt.front() / 1000.0f;
            continue;
        }
        std::vector<std::string_view> c;
        std::string_view sv(line);
        for (std::size_t p = 0;;) { const auto q = sv.find(',', p); c.push_back(sv.substr(p, q - p)); if (q == std::string_view::npos) break; p = q + 1; }
        if (c.size() < 7 or c[0] != cls) continue;
        if (c[1] == "pd")
        {
            int fi, ri; long D, E;
            if (num(c[2], fi) and num(c[3], ri) and num(c[4], D) and num(c[5], E)) cells[{fi, ri}] = {D, E};
        }
        else if (c[1] == "rho")
        {   // ★[0, 1]: a correlation coefficient's own domain (review N4: the 0.95 bound is gone; the elapsed-time power keeps it < 1)
            float r; if (not c[6].empty() and num(c[6], r) and std::isfinite(r)) t.rho = std::clamp(r, 0.0f, 1.0f);
        }
        else if (c[1] == "clutter")
        {   // Jeffreys posterior mean of a Poisson rate: (k + ½) / exposure
            long D, E; if (num(c[4], D) and num(c[5], E) and E > 0) t.clutter_rate = (D + 0.5f) / static_cast<float>(E);
        }
        else if (c[1] == "conf")
        {   // Jeffreys mean of a rate per eligible pair; a persistence that could not be measured reads as 0 (independent)
            long D, E; float r = 0.0f;
            if (num(c[4], D) and num(c[5], E) and E > 0)
            {
                if (not c[6].empty()) { if (not num(c[6], r) or not std::isfinite(r)) r = 0.0f; }
                t.confusion[std::string(c[2])] = {(D + 0.5f) / (E + 1.0f), std::clamp(r, 0.0f, 1.0f)};
            }
        }
    }
    if (t.fov_edges.size() < 2 or t.range_edges.size() < 2 or cells.empty())
    { if (why) *why = "no table for class '" + cls + "' in " + path; return std::nullopt; }
    const int nf = t.nf(), nr = t.nr();
    t.pd.assign(static_cast<std::size_t>(nf * nr), 0.0f);
    long cD = 0, cE = 0;
    for (const auto& [k, v] : cells) { cD += v.first; cE += v.second; }
    if (cE == 0) { if (why) *why = "class '" + cls + "' has no eligible pairs in " + path; return std::nullopt; }
    for (int fi = 0; fi < nf; ++fi)
    {
        long rD = 0, rE = 0;
        for (int ri = 0; ri < nr; ++ri) if (const auto it = cells.find({fi, ri}); it != cells.end()) { rD += it->second.first; rE += it->second.second; }
        const float row = rE > 0 ? (rD + 0.5f) / (rE + 1.0f) : (cD + 0.5f) / (cE + 1.0f);
        for (int ri = 0; ri < nr; ++ri)
        {
            const auto it = cells.find({fi, ri});
            t.pd[static_cast<std::size_t>(fi * nr + ri)] = (it != cells.end() and it->second.second > 0)
                ? (it->second.first + 0.5f) / (it->second.second + 1.0f) : row;
        }
    }
    return t;
}


// ── the GENERIC prior: a class nobody has measured (owner 12-09, prior-only operation) ─────────────────────────────────
// A class with no rows in the table (a generated class: a plant) acts from its first sighting on the zero-information element of
// the table's own representation, not on a pooled or fitted value. The table is Jeffreys counts: a P_D cell is (D + ½)/(E + 1), a
// clutter rate (k + ½)/exposure. With NO data (D = E = k = 0) the cell is Beta(½, ½)'s mean, ½ (maximum entropy, the same ½ the
// merge already takes for P_D), and the clutter row is the Jeffreys posterior of ONE unit of exposure, a frame, that saw no false
// mask: Gamma(½, 1 frame), mean ½ per frame, coefficient of variation √2 (as wide as a one-frame measurement is). One visibility
// cell (the whole FOV × the whole range): no structure is claimed. rho = 0 (independent), no confusions. As soon as the class has
// rows the loader's measured table replaces it, whole.
inline DetectionTable generic_detection_table()
{
    DetectionTable t;
    t.fov_edges = {0.0f, 1.001f};
    t.range_edges = {0.0f, 99.0f};
    t.pd = {(0.0f + 0.5f) / (0.0f + 1.0f)};
    t.clutter_rate = (0.0f + 0.5f) / 1.0f;
    return t;
}

// The table the class runs on: its measured rows when the file has any, else (the file is readable but the class is absent from it)
// the generic prior, flagged through *generic. An unreadable file stays an error (nullopt, *why): that is a deployment fault, not an
// unmeasured class.
inline std::optional<DetectionTable> detection_table_or_generic(const std::string& path, const std::string& cls, bool* generic = nullptr,
                                                                std::string* why = nullptr)
{
    if (generic) *generic = false;
    std::string w;
    if (auto t = load_detection_table(path, cls, &w)) return t;
    if (not std::ifstream(path)) { if (why) *why = w; return std::nullopt; }
    if (generic) *generic = true;
    return generic_detection_table();
}



// ── the within-cell ACF by scene time (kind acf) ────────────────────────────────────────────────────────────────────────
// The class's measured bins (centre = the bin's midpoint, value, pairs), each shrunk toward the pooled bin by its sampling precision
// (fix round 3, see the loader), made into a LookAcf for the nominal period T₀. A class whose
// own ACF is unmeasurable (every within-cell verdict the same: bed was never missed; toilet's 47 within-cell pairs were all detections
// or persisted misses, so phi is undefined) takes the POOLED ACF: per bin, the pairs-weighted mean of the measured classes. ⚠ Flagged:
// for bed there is no evidence about its persistence at all (never missed), and for toilet it is weak — within cells a miss was always
// followed by a miss (P(miss | prev miss) = 1.0, few pairs), while its UNCONDITIONAL lags 2-10 are ≈ −0.05 (consistent with
// independence beyond one frame, though that series mixes cells). The pooled ACF is a stand-in, not a measurement of either class.
struct LookAcfLoad
{
    LookAcf acf;
    std::string note;
};
inline std::optional<LookAcfLoad> load_look_acf(const std::string& path, const std::string& cls, double nominal_s, std::string* why = nullptr)
{
    std::ifstream f(path);
    if (not f) { if (why) *why = "cannot open " + path; return std::nullopt; }
    const auto num = [](std::string_view s, auto& out) { return std::from_chars(s.data(), s.data() + s.size(), out).ec == std::errc{}; };
    struct Bin { double lo, hi; std::map<std::string, std::pair<double, double>> by_cls; };   // class -> (value, effective pairs)
    std::map<std::pair<long, long>, Bin> bins;
    bool have_blk = false;
    std::string line;
    while (std::getline(f, line))
    {
        if (line.starts_with("#") or line.empty()) continue;
        if (not line.empty() and line.back() == '\r') line.pop_back();
        std::vector<std::string_view> c;
        std::string_view sv(line);
        for (std::size_t p = 0;;) { const auto q = sv.find(',', p); c.push_back(sv.substr(p, q - p)); if (q == std::string_view::npos) break; p = q + 1; }
        if (c.size() < 7 or c[1] != "acf") continue;
        long lo, hi; double pairs, v;
        if (not num(c[2], lo) or not num(c[3], hi) or not num(c[5], pairs)) continue;
        if (c[6].empty() or not num(c[6], v) or not std::isfinite(v)) continue;
        // fix round 4 (re-review 3, I-b): the bin's pairs are serially dependent, so its sampling precision is the EFFECTIVE pair
        // count pairs / L, L the moving-block length the measurement writes per class and bin (column 8). A table without it (an
        // older CSV) counts every pair as independent — the round-3 behaviour — and says so in the note.
        double blk = 1.0;
        if (c.size() >= 8 and not c[7].empty() and num(c[7], blk) and blk >= 1.0) have_blk = true; else blk = 1.0;
        auto& b = bins[{lo, hi}];
        b.lo = lo * 1e-3; b.hi = hi * 1e-3;
        b.by_cls[std::string(c[0])] = {v, pairs / blk};
    }
    // ET1 fix round 3 (review I-a, hood's 26-pair r = 1.000): each class's bin is SHRUNK toward the pooled bin by its own sampling
    // precision — empirical Bayes, no free constant. Per bin: r̄ = the n-weighted mean over the measured classes; a class's
    // sampling variance σ²_c = (1 − r̄²)² / n_c (the large-sample variance of a correlation estimate); the between-class variance
    // τ² = max(0, the n-weighted variance of r_c − the n-weighted mean σ²_c) (method of moments); r_c ← r̄ + τ²/(τ² + σ²_c)·(r_c − r̄).
    // A thin bin moves toward the pool, a thick one barely moves; τ² = 0 (the classes do not differ beyond sampling) pools fully.
    // Fix round 4 (re-review 3, I-b): n_c is the EFFECTIVE pair count, pairs / L_c (the bin's moving-block length, measured), not the
    // raw pair count — the pairs come from overlapping windows of one time-ordered series. The same n weights the PAV in from_bins.
    // Measured effect (2026-12-05 CSV): every class keeps 5-30 effective pairs per bin, so τ² is 0 or near it in most bins and every
    // class's ACF lands on (or near) the pooled one: the dumps cannot tell the classes' persistence apart once the serial dependence
    // is counted. FX1 (re-review 4, b): a thin bin's own block length is the rule's low power, not a measurement (FD1's block_len
    // declares independence at the first lag inside ±2/√n — 0.39 on hood's 26 pairs, so it returned L = 2; round 4 wrongly blamed the
    // n/4 cap, which no bin of the three tables hits). The measurement now writes L never below the CLASS-level block length (and
    // the class's alone where a bin's hits the cap); hood's first bin is L = 24, ~1 effective pair. The bootstrap variance would be
    // worse there: a bin whose every pair agrees resamples to the same r, variance 0, no shrinkage — hence the analytic σ² at r̄.
    // FX1 (re-review 4, a): (1 − ρ²)²/n is the large-sample variance of a Pearson r under bivariate NORMALITY. These are φ coefficients
    // of BINARY verdicts, whose sampling variance also depends on the marginals and grows as P(miss) moves away from ½; the analytic
    // form therefore UNDER-states σ²_c, so the shrinkage it gives is if anything too weak (conservative in the direction that keeps a
    // class's own estimate). Not corrected: the exact φ variance needs each bin's marginals, which the table does not carry.
    std::vector<double> centre, value, pairs;
    bool own = false;
    for (const auto& [k, b] : bins) if (b.by_cls.contains(cls)) own = true;
    for (const auto& [k, b] : bins)
    {
        double sv = 0.0, sw = 0.0;
        for (const auto& [cn, vp] : b.by_cls) { sv += vp.first * vp.second; sw += vp.second; }
        if (not (sw > 0.0)) continue;
        const double rbar = sv / sw;
        const double sig_unit = (1.0 - rbar * rbar) * (1.0 - rbar * rbar);   // σ² × n
        double var_w = 0.0, sig_w = 0.0;
        for (const auto& [cn, vp] : b.by_cls)
        {
            var_w += vp.second * (vp.first - rbar) * (vp.first - rbar);
            sig_w += vp.second * (sig_unit / vp.second);
        }
        const double tau2 = std::max(0.0, var_w / sw - sig_w / sw);
        if (own)
        {
            const auto it = b.by_cls.find(cls);
            if (it == b.by_cls.end()) continue;
            const double n_c = it->second.second, s2 = sig_unit / n_c;
            const double w = (tau2 + s2) > 0.0 ? tau2 / (tau2 + s2) : 0.0;
            centre.push_back(0.5 * (b.lo + b.hi)); value.push_back(rbar + w * (it->second.first - rbar)); pairs.push_back(n_c);
        }
        else { centre.push_back(0.5 * (b.lo + b.hi)); value.push_back(rbar); pairs.push_back(sw); }
    }
    if (centre.empty()) { if (why) *why = "no acf rows in " + path; return std::nullopt; }
    LookAcfLoad out;
    out.acf = LookAcf::from_bins(centre, value, pairs, nominal_s);
    out.acf.pooled = not own;
    out.note = std::string(own ? "" : "POOLED (the class's own ACF is unmeasurable) ")
             + (have_blk ? "" : "⚠ NO block lengths in the table: pairs counted as independent, thin bins under-shrunk; ") + "r(0.1 s) " + std::to_string(out.acf(0.1))
             + ", r(1 s) " + std::to_string(out.acf(1.0)) + ", held beyond " + std::to_string(out.acf.support()) + " s at "
             + std::to_string(out.acf.r_inf) + " (in-sample, " + path + ")";
    return out;
}

}  // namespace rc::capture
