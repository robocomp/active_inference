// tracker_replay — re-run a countable agent's tracker tape (src/countable_tracker_tape.h, written with Model.ReplayDump on) through
// the SAME birth / association / merge code and the SAME engine (the instances' replay dumps), on the scene clock, and diff every
// decision against the live run's (src/countable_tracker_replay.h says what is replayed and what is read from the tape).
//
// Run: ./tracker_replay <etc/replay/tracker_<class>_<run>.bin> [DUMP_DIR] [--verbose]
//   DUMP_DIR: where the instances' <node>_<run>_<serial>.bin dumps are (default: the tape's directory).
// Prints the births (live and replay, scene seconds since the first packet), the first mismatches, a summary and the speed
// (scene seconds replayed per wall second). Exit 0 = every decision reproduced bit for bit; 1 = mismatches; 2 = unreadable input.
#include <clocale>
#include <cstdio>
#include <print>
#include <string>
#include "countable_tracker_replay.h"

int main(int argc, char** argv)
{
    std::setlocale(LC_ALL, "");   // as the agent (Qt) runs; every number read here is binary
    std::string tape, dir;
    bool verbose = false;
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        if (a == "--verbose") verbose = true;
        else if (tape.empty()) tape = a;
        else dir = a;
    }
    if (tape.empty()) { std::println(stderr, "usage: tracker_replay TAPE.bin [DUMP_DIR] [--verbose]"); return 2; }
    const auto r = rc::countable::trk::replay_tape(tape, dir, verbose);
    if (not r.error.empty() and r.cycles == 0) { std::println(stderr, "tracker_replay: {}", r.error); return 2; }
    for (const auto& b : r.births) std::println("{}", b);
    for (const auto& m : r.mismatches) std::println("MISMATCH {}", m);
    std::println("cycles {} (with detections {}), births live {} replay {}, merges live {} replay {}", r.cycles, r.cycles_with_dets,
                 r.births_live, r.births_replay, r.merges_live, r.merges_replay);
    std::println("mismatching cycles: births {} merges {} assignment {} candidates {} track order {}", r.birth_mismatches,
                 r.merge_mismatches, r.assign_mismatches, r.cand_mismatches, r.track_order_mismatches);
    std::println("tracks from the replayed engine {}, from the tape {} (missing dumps {}); max |footprint| diff {:.3g}, max |cov| diff {:.3g}",
                 r.replayed_tracks, r.recorded_tracks, r.missing_dumps, r.max_fp_diff, r.max_cov_diff);
    std::println("engine: {} live results, {} differ from the replay", r.engine_results, r.engine_result_mismatches);
    std::println("speed: {:.2f} scene s in {:.3f} wall s = {:.1f}x real time", r.scene_span_s, r.wall_s,
                 r.wall_s > 0.0 ? r.scene_span_s / r.wall_s : 0.0);
    if (not r.error.empty()) std::println("error: {}", r.error);
    std::println("{}", r.reproduced() ? "REPRODUCED" : "NOT REPRODUCED");
    return r.reproduced() ? 0 : 1;
}
