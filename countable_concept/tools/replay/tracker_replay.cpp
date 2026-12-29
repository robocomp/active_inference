// tracker_replay — re-run a countable agent's tracker tape (src/countable_tracker_tape.h, written with Model.ReplayDump on) through
// the SAME birth / association / merge code and the SAME engine (the instances' replay dumps), on the scene clock, and diff every
// decision against the live run's (src/countable_tracker_replay.h says what is replayed and what is read from the tape).
//
// Run: ./tracker_replay <etc/replay/tracker_<class>_<run>.bin> [DUMP_DIR] [--csv OUT.csv] [--verbose]
//   DUMP_DIR: where the instances' <node>_<run>_<serial>.bin dumps are (default: the tape's directory).
//   --csv: the replayed beliefs (countable_tracker_replay.h, BELIEFS), one row per instance per cycle, in the live track log's
//   names: node_id,node,capture_ms,t_s,measured,replayed,cx,cy,h,w,d,yaw,var_yaw_marg,c00..c55 (the published float covariance over
//   (cx,cy,h,w,d,yaw), row-major). Numbers are the shortest text that reads back to the same float/double (std::format "{}"), in
//   the classic locale; a row from the tape (no usable dump) has h, var_yaw_marg and c** = nan. The last two columns,
//   decision_verdict and value_verdict, are the instance's two verdicts AS OF THAT ROW (countable_tracker_replay.h, PER INSTANCE):
//   REPRODUCED while no discrepancy of that kind (tracker DECISIONS: births, merges, track order, assignment / engine VALUES: results,
//   footprint, gate covariance) has named the instance up to the cycle the row describes, DIFFERS from the first one on (sticky); the
//   instance's last row carries its final verdicts. They are per instance and say nothing about the build: under another build
//   REPRODUCED means "agrees bit for bit with the tape". Two-build comparisons pair tracks on decision_verdict (spec decision 7).
// Prints the births (live and replay, scene seconds since the first packet), the first mismatches, a summary and the speed
// (scene seconds replayed per wall second), then the verdict: REPRODUCED only when this binary is the build that recorded the tape
// (its git sha + dirty hash, cmake/build_id.cmake) and nothing differs; another build, or a v1 tape (which names none), is a
// COUNTERFACTUAL (AGREES / DIFFERS). Exit 0 = REPRODUCED or COUNTERFACTUAL, AGREES; 1 = something differs; 2 = unreadable input.
#include <clocale>
#include <cstdio>
#include <fstream>
#include <locale>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include "countable_tracker_replay.h"
#include "rc_build_id.h"

int main(int argc, char** argv)
{
    std::setlocale(LC_ALL, "");   // as the agent (Qt) runs; every number read here is binary
    std::string tape, dir, csv, xcsv, dcsv, gcsv, mcsv, ex_key, ex_file, answers, acsv;
    bool verbose = false;
    std::optional<bool> envelope_override;   // --shape-envelope-bbox on|off
    std::optional<bool> one_question_override;   // --one-question on|off (explain before birth; absent ⇒ as the tape recorded it)
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        if (a == "--verbose") verbose = true;
        else if (a == "--csv")
        {
            if (i + 1 >= argc) { std::println(stderr, "tracker_replay: --csv needs a file"); return 2; }
            csv = argv[++i];
        }
        else if (a == "--existence-csv")
        {
            if (i + 1 >= argc) { std::println(stderr, "tracker_replay: --existence-csv needs a file"); return 2; }
            xcsv = argv[++i];
        }
        else if (a == "--dets-csv")
        {
            if (i + 1 >= argc) { std::println(stderr, "tracker_replay: --dets-csv needs a file"); return 2; }
            dcsv = argv[++i];
        }
        else if (a == "--gate-example")   // STAMP_MS,CYCLE,DET,TRACK_ID FILE: dump that pair's points and the track's shape parts
        {
            if (i + 2 >= argc) { std::println(stderr, "tracker_replay: --gate-example needs KEY and FILE"); return 2; }
            ex_key = argv[++i]; ex_file = argv[++i];
        }
        else if (a == "--shape-envelope-bbox")
        {
            if (i + 1 >= argc or (std::string_view(argv[i + 1]) != "on" and std::string_view(argv[i + 1]) != "off"))
            { std::println(stderr, "tracker_replay: --shape-envelope-bbox needs on or off"); return 2; }
            envelope_override = std::string_view(argv[++i]) == "on";
        }
        else if (a == "--one-question")
        {
            if (i + 1 >= argc or (std::string_view(argv[i + 1]) != "on" and std::string_view(argv[i + 1]) != "off"))
            { std::println(stderr, "tracker_replay: --one-question needs on or off"); return 2; }
            one_question_override = std::string_view(argv[++i]) == "on";
        }
        else if (a == "--merges-csv")
        {
            if (i + 1 >= argc) { std::println(stderr, "tracker_replay: --merges-csv needs a file"); return 2; }
            mcsv = argv[++i];
        }
        else if (a == "--answers" or a == "--answers-csv")   // scripted answers (countable_answer_script.h), and what became of them
        {
            if (i + 1 >= argc) { std::println(stderr, "tracker_replay: {} needs a file", a); return 2; }
            (a == "--answers" ? answers : acsv) = argv[++i];
        }
        else if (a == "--gate-csv")
        {
            if (i + 1 >= argc) { std::println(stderr, "tracker_replay: --gate-csv needs a file"); return 2; }
            gcsv = argv[++i];
        }
        else if (tape.empty()) tape = a;
        else dir = a;
    }
    if (tape.empty()) { std::println(stderr, "usage: tracker_replay TAPE.bin [DUMP_DIR] [--csv OUT.csv] [--existence-csv OUT.csv] [--dets-csv OUT.csv] [--gate-csv OUT.csv] [--merges-csv OUT.csv] [--answers FILE [--answers-csv OUT.csv]] [--shape-envelope-bbox on|off] [--one-question on|off] [--verbose]"); return 2; }
    std::ofstream out;
    if (not csv.empty())
    {
        out.open(csv, std::ios::trunc);
        if (not out) { std::println(stderr, "tracker_replay: cannot write {}", csv); return 2; }
        out.imbue(std::locale::classic());
        out << "node_id,node,capture_ms,t_s,measured,replayed,cx,cy,h,w,d,yaw,var_yaw_marg";
        for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) out << std::format(",c{}{}", i, j);
        out << ",decision_verdict,value_verdict,n_views,n_unexplained,wander_w,wander_d,wander_h,wander_x,wander_y,wander_yaw\n";
    }
    const auto write_row = [&](const rc::countable::trk::BeliefRow& b)
    {
        std::string line = std::format("{},{},{},{},{},{},{},{},{},{},{},{},{}", b.node_id, b.node, b.capture_ms, b.t_s, b.measured ? 1 : 0,
                                       b.replayed ? 1 : 0, b.cx, b.cy, b.h, b.w, b.d, b.yaw, b.var_yaw_marg);
        for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) line += std::format(",{}", b.cov(i, j));
        line += b.decisions_reproduced ? ",REPRODUCED" : ",DIFFERS";
        line += b.values_reproduced ? ",REPRODUCED" : ",DIFFERS";
        line += std::format(",{},{}", b.history.views(), b.history.unexplained());
        for (const float s : b.history.wander_sd()) line += std::format(",{}", s);
        line += "\n";
        out << line;
    };
    std::ofstream xout;
    if (not xcsv.empty())
    {
        xout.open(xcsv, std::ios::trunc);
        if (not xout) { std::println(stderr, "tracker_replay: cannot write {}", xcsv); return 2; }
        xout.imbue(std::locale::classic());
        xout << rc::countable::trk::existence_csv_header();
    }
    std::ofstream dout;
    if (not dcsv.empty())
    {
        dout.open(dcsv, std::ios::trunc);
        if (not dout) { std::println(stderr, "tracker_replay: cannot write {}", dcsv); return 2; }
        dout.imbue(std::locale::classic());
        dout << rc::countable::trk::det_csv_header();
    }
    std::ofstream gout;
    if (not gcsv.empty())
    {
        gout.open(gcsv, std::ios::trunc);
        if (not gout) { std::println(stderr, "tracker_replay: cannot write {}", gcsv); return 2; }
        gout.imbue(std::locale::classic());
        gout << rc::countable::trk::gate_csv_header();
    }
    std::function<void(const rc::countable::trk::CycleIn&, int, const rc::DetectionView&, const rc::TrackView&)> on_pair;
    if (not ex_key.empty())
        on_pair = [&](const rc::countable::trk::CycleIn& in, int d, const rc::DetectionView& dv, const rc::TrackView& tv)
        {
            if (std::format("{},{},{},{}", in.stamp_ms, in.cycle, d, tv.id) != ex_key or dv.pts == nullptr or not tv.shape) return;
            std::ofstream o(ex_file, std::ios::trunc);
            o.imbue(std::locale::classic());
            o << "kind,x,y,z,e_out,e_top,e_bot,c_x,c_y,yaw,hx,hy,z_lo,z_hi\n";
            for (const auto& b : tv.shape->parts)
                o << std::format("part,,,,,,,{},{},{},{},{},{},{}\n", b.c.x(), b.c.y(), b.yaw, b.hx, b.hy, b.z_lo, b.z_hi);
            for (const auto& p : *dv.pts)
            {
                float dmin = std::numeric_limits<float>::infinity(); const rc::assoc::ShapePart* nr = nullptr;
                for (const auto& b : tv.shape->parts)
                {
                    const float dd = rc::assoc::detail::outside(b, Eigen::Vector2f(p.x(), p.y()));
                    if (dd < dmin or (dd == dmin and nr and b.z_hi > nr->z_hi)) { dmin = dd; nr = &b; }
                }
                o << std::format("pt,{},{},{},{},{},{}\n", p.x(), p.y(), p.z(), dmin, std::max(0.0f, p.z() - nr->z_hi), std::max(0.0f, nr->z_lo - p.z()));
            }
        };
    rc::countable::trk::AnswerScript script;
    std::ofstream aout;
    if (not acsv.empty() and answers.empty()) { std::println(stderr, "tracker_replay: --answers-csv needs --answers"); return 2; }
    if (not answers.empty())
    {
        std::string error;
        auto read = rc::countable::trk::read_answers(answers, error, &script.rooms);
        if (not read) { std::println(stderr, "tracker_replay: {}", error); return 2; }
        script.answers = std::move(*read);
        if (not acsv.empty())
        {
            aout.open(acsv, std::ios::trunc);
            if (not aout) { std::println(stderr, "tracker_replay: cannot write {}", acsv); return 2; }
            aout.imbue(std::locale::classic());
            aout << rc::countable::trk::answers_csv_header();
            script.on_row = [&](const std::string& l) { aout << l; };
        }
    }
    bool env_recorded = false, env_replayed = false;
    const auto tweak = [&](rc::countable::trk::CoreParams& p)
    {
        env_recorded = p.shape_envelope_bbox;
        if (envelope_override) p.shape_envelope_bbox = *envelope_override;
        if (one_question_override) p.one_question = *one_question_override;
        env_replayed = p.shape_envelope_bbox;
    };
    const auto r = rc::countable::trk::replay_tape(tape, dir, RC_BUILD_ID, verbose, tweak,
                                                   csv.empty() ? std::function<void(const rc::countable::trk::BeliefRow&)>{}
                                                               : std::function<void(const rc::countable::trk::BeliefRow&)>(write_row),
                                                   {},
                                                   xcsv.empty() ? std::function<void(const std::string&)>{}
                                                                : std::function<void(const std::string&)>([&](const std::string& l) { xout << l; }),
                                                   dcsv.empty() ? std::function<void(const std::string&)>{}
                                                                : std::function<void(const std::string&)>([&](const std::string& l) { dout << l; }),
                                                   gcsv.empty() ? std::function<void(const std::string&)>{}
                                                                : std::function<void(const std::string&)>([&](const std::string& l) { gout << l; }),
                                                   on_pair, answers.empty() ? nullptr : &script);
    if (not r.error.empty() and r.cycles == 0) { std::println(stderr, "tracker_replay: {}", r.error); return 2; }
    int unused = 0;
    if (not script.answers.empty()) std::println("DENIALS {} births on a denied place {}", script.denials.size(), script.births_on_denied);
    for (const auto& a : script.answers)
    {
        std::println("ANSWER {} {}: {}", a.node, rc::reported::encode_claim(a.report),
                     a.refused ? "REFUSED" : a.given ? "given" : "NEVER GIVEN (no such node on this tape, or no unexplained view of it)");
        unused += a.refused or not a.given;
    }
    std::println("shape_envelope_bbox: recorded {}, replayed {}", env_recorded ? "on" : "off", env_replayed ? "on" : "off");
    if (one_question_override) std::println("one_question: replayed {}", *one_question_override ? "on" : "off");
    for (const auto& b : r.births) std::println("{}", b);
    for (const auto& m : r.mismatches) std::println("MISMATCH {}", m);
    std::println("cycles {} (with detections {}), births live {} replay {}, merges live {} replay {}", r.cycles, r.cycles_with_dets,
                 r.births_live, r.births_replay, r.merges_live, r.merges_replay);
    std::println("mismatching cycles: births {} merges {} assignment {} candidates {} track order {} hold {}", r.birth_mismatches,
                 r.merge_mismatches, r.assign_mismatches, r.cand_mismatches, r.track_order_mismatches, r.hold_mismatches);
    std::println("tracks from the replayed engine {}, from the tape {} (missing dumps {}, truncated dumps {}, instances with no dump {}); "
                 "max |footprint| diff {:.3g}, max |cov| diff {:.3g}", r.replayed_tracks, r.recorded_tracks, r.missing_dumps,
                 r.truncated_dumps, r.no_dump_instances, r.max_fp_diff, r.max_cov_diff);
    std::println("engine: {} live results, {} differ from the replay", r.engine_results, r.engine_result_mismatches);
    if (not dcsv.empty()) std::println("detections: {} rows written, {} admissible class slices ({} class slices in all) over new-observation cycles", r.det_rows, r.det_slices, r.det_slices_all);
    for (const auto& l : r.removals) std::println("REMOVAL {}", l);
    if (not mcsv.empty())
    {   // the replay's merges; written after the run, so it cannot change a decision
        std::ofstream mout(mcsv, std::ios::trunc);
        if (not mout) { std::println(stderr, "tracker_replay: cannot write {}", mcsv); return 2; }
        mout.imbue(std::locale::classic());
        mout << "stamp_ms,cycle,keep_id,drop_id\n";
        for (const auto& m : r.merge_pairs) mout << std::format("{},{},{},{}\n", m.stamp_ms, m.cycle, m.keep, m.drop);
    }
    if (r.ex_frames == 0)
        std::println("existence: no existence events on this tape (recorded before the instrument): removals are read from the tape, not re-decided");
    else
        std::println("existence: {} frames, {} looks replayed; removals live {} replay {} ({} differ); values differing {}, carried-state drift {}",
                     r.ex_frames, r.ex_looks, r.ex_removals_live, r.ex_removals_replay, r.ex_removal_mismatches, r.ex_value_mismatches,
                     r.ex_state_drift);
    std::println("shape gate: {} tracks centre-only (no dump){}", r.shape_centre_only,
                 r.shape_centre_only > 0 ? " -- these track-cycles gate on the centre alone, where the live run tested the shape" : "");
    std::println("camera mask complement: {} updates carry it, {} rebuilt, {} failed the probe guard, {} without recorded inputs "
                 "(pre-1b dump)", r.complements, r.complements_rebuilt, r.complement_probe_frames, r.complements_unrecorded);
    if (r.complement_probe_frames > 0)
        std::println("WARNING — PROBE GUARD: on {} frames the replay's pinhole copy does NOT reproduce the live CameraAPI::project samples "
                     "bit for bit (libdsr drifted from countable_image_projection.h): the complement does not replay as it ran live",
                     r.complement_probe_frames);
    for (const auto& [what, set] : {std::pair{"DECISIONS", &r.differing_decisions}, std::pair{"VALUES", &r.differing_values}})
    {
        std::string d;
        for (const auto id : *set) d += " " + std::to_string(id);
        std::println("instances whose {} DIFFER:{}", what, set->empty() ? std::string(" none") : d);
    }
    std::println("belief rows {} (dropped last rows {}){}", r.belief_rows, r.dropped_last_rows, csv.empty() ? "" : " -> " + csv);
    if (out.is_open() and not out.flush()) { std::println(stderr, "tracker_replay: write failed: {}", csv); return 2; }
    std::println("wall time {:.3f} s; speed: {:.2f} scene s in {:.3f} wall s = {:.1f}x real time", r.wall_s, r.scene_span_s, r.wall_s,
                 r.wall_s > 0.0 ? r.scene_span_s / r.wall_s : 0.0);
    if (not r.error.empty()) std::println("error: {}", r.error);
    std::println("tape v{} recorded by build {}; replayed by build {}", r.tape_version, r.tape_build, r.replay_build);
    std::println("{}", r.verdict());
    if (unused > 0) { std::println(stderr, "tracker_replay: {} scripted answer(s) had no effect", unused); return 2; }
    return r.decisions_equal() ? 0 : 1;
}
