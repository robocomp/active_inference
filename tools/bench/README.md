# Object replay bench, stage 1

Spec: `docs/superpowers/specs/2026-12-17-replay-bench-design.md` (see its "Amendments 12-17 (implementation)").
The driver builds nothing: a "build" is a `tracker_replay` binary
(`countable_concept/tests/build/tracker_replay`).

## Run

One build (score the current code on the stage-1 set):

    python3 tools/bench/bench.py --set tools/bench/tapesets/stage1.tsv --build A=/path/to/tracker_replay --out /tmp/bench_A

Two builds (paired per-track differences B - A):

    python3 tools/bench/bench.py --set tools/bench/tapesets/stage1.tsv \
        --build A=/path/to/baseline/tracker_replay --build B=/path/to/changed/tracker_replay --out /tmp/bench_AB

`--jobs N` caps the parallel tracker runs and scoring jobs (default: every CPU). Output: `bench_report.txt` (byte-identical
for the same tapes and builds), `objects.csv`, `paired.csv`, `replay/<pass>/<build>/<agent>.{csv,out}`, `timing.txt`.

## Trust: the reference replayer

A pass is scored as TRUSTED only when a recording-equivalent replay reproduces its tapes (every decision and every engine
value, bit for bit), equals the live track log, and rebuilt the camera mask complement on every frame that carried one.

- The manifest column `reference_replayer` names a PINNED `tracker_replay` for the pass. The driver runs it in addition to the
  `--build` binaries (under the name `ref`) and treats it as the recording build whatever its build id; the id the tape
  recorded is still printed. A replay-side fix (e.g. the tracker shape gate, 12-17) changes the replayer's build id while the
  recorded agent code is the same, which is why identity is by pinned path, not by id.
- With the cell empty, the recording build is the `--build` whose printed build id equals the tape's. Any commit changes the
  build id (`git sha + dirty hash`), so in practice that only holds for a binary pinned at recording time.
- tourEF: the reference replayer is `/home/pbustos/robocomp/components/active_inference.worktrees/live-bins/rb1b-ref/tracker_replay`
  (pinned by the controller after review; until it exists the tourEF passes are UNTRUSTED with "reference replayer missing").
  The binary that RECORDED tourEF (agent + tracker_replay at dbc665ab39d2) is
  `/home/pbustos/robocomp/components/active_inference.worktrees/live-bins/rb1b-bd2b16d0/`; its tracker_replay does not
  replay the shape gate, so it does NOT reproduce tourEF.
- `live-bins/` is never written by the bench or its tests.

## Verdicts and pairing

Per instance, `tracker_replay --csv` writes two sticky verdicts: `decision_verdict` (births, merges, track order, assignment)
and `value_verdict` (engine results, footprint, gate covariance). Paired differences use the tracks whose decisions reproduce
in BOTH builds and are matched to the same GT object; a value difference is the effect being measured. Decision-DIFFERS
tracks are scored apart. Nodes with no replayed row (no usable dump) are ungraded "not replayed (no dump)".

## Tests

    python3 -m pytest tools/bench/tests -q
