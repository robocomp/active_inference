"""bench.py driver: deterministic report, two-build paired differences over tracks whose DECISIONS reproduce (a value-only change
is the measured effect), UNTRUSTED on a failed self-check, recorded-fallback nodes ungraded, complement counts per pass.

The fixture is a tiny synthetic tape set: a fake `tracker_replay` (a Python script with its build id baked in) copies a fixed
replay CSV and prints a fixed console output in the real tool's format; the live track log, gt_error.csv, gt.tsv and a one-room
.wbt are written next to it. The world's room polygons are monkeypatched (the real reader rasterises the three-room world).
"""
import csv
import math
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.bench import bench, gt

ROOM = 34548157878632453          # a DSR-sized room id (> 2^53): must survive every CSV round trip exactly
REC = "recbuild000001"            # the build that "recorded" the tapes
NODES = ["chair_1", "chair_2", "chair_3"]
GT = {"CHAIR_A": (0.0, 0.0), "CHAIR_B": (2.0, 0.0), "CHAIR_C": (0.0, 2.0)}
COV = 0.0025                      # every diagonal entry; sd = 0.05 exactly in the {:.6g} print


def _replay_rows(pass_k, shift=None, decision=None, value=None, old_verdict=False):
    """3 nodes x 5 measured rows. Node k sits near GT object k; row times are distinct to 2 decimals. decision / value: node ->
    that verdict on its LAST row (earlier rows REPRODUCED: the verdict is sticky from the first discrepancy, and the bench reads
    the final row). old_verdict: the single `verdict` column of a tracker_replay built before the decision/value split (the
    pinned recording binary of tourEF prints that format)."""
    shift, decision, value = shift or {}, decision or {}, value or {}
    rows = []
    t0 = 1_800_000_000_000 + pass_k * 1_000_000
    for k, (node, (gx, gy)) in enumerate(zip(NODES, GT.values())):
        for i in range(5):
            cap = t0 + 1000 * i + 100 * k
            cx = gx + 0.01 * (i + 1) + shift.get(node, 0.0)
            r = dict(node_id=34548217672630292 + k, node=node, capture_ms=cap, t_s=(cap - t0) / 1000.0, measured=1, replayed=1,
                     cx=cx, cy=gy, h=0.75, w=0.5, d=0.5, yaw=math.pi / 2, var_yaw_marg=COV)
            for a in range(6):
                for b in range(6):
                    r[f"c{a}{b}"] = COV if a == b else 0.0
            last = i == 4
            dv = decision.get(node, "REPRODUCED") if last else "REPRODUCED"
            vv = value.get(node, "REPRODUCED") if last else "REPRODUCED"
            if old_verdict:
                r["verdict"] = "DIFFERS" if "DIFFERS" in (dv, vv) else "REPRODUCED"
            else:
                r["decision_verdict"], r["value_verdict"] = dv, vv
            rows.append(r)
    return rows


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _live_rows(replay_rows):
    out = []
    for i, r in enumerate(replay_rows):
        th = 0.7 * i
        out.append(dict(wall_ms=r["capture_ms"] + 50, capture_ms=r["capture_ms"], agent="chair_concept", node=r["node"],
                        node_id=r["node_id"], **{"class": "chair"}, room_id=ROOM, cx=format(r["cx"], ".6g"), cy=r["cy"],
                        cz=0.4, yaw=format(r["yaw"], ".6g"), w=r["w"], d=r["d"], h=r["h"], sd_x=0.05, sd_y=0.05,
                        sd_yaw=0.05, sd_w=0.05, sd_d=0.05, sd_h=0.05, exist_L=0, exist_p=0.4, measured=1, mask_px=100,
                        cam_pts=100, lidar_pts=10, robot_x=1.0 + math.cos(th), robot_y=1.0 + 1.5 * math.sin(th),
                        robot_yaw=0.0, lambda_hat=1, innov_d2=0, innov_k=0, p_moved="nan"))
    return out


def _out_text(build, verdict, mismatches=(), counters=None, comp=(3, 3, 0, 0), inputs=(0, 0, 0), old=False):
    """The real tool's console format. comp = (carry, rebuilt, failed the probe guard, without recorded inputs); inputs =
    (missing dumps, truncated dumps, instances with no dump). old: the format of a tracker_replay built before the final fix
    (no truncated / no-dump counts, no unrecorded-inputs count)."""
    c = dict(births=0, merges=0, assignment=0, candidates=0, order=0, hold=0)
    c.update(counters or {})
    lines = ["live   cycle      1 t=    0.00s  (+0.000,+0.000)  born id=34548217672630292"]
    lines += [f"MISMATCH {m}" for m in mismatches]
    if old:
        tracks = f"tracks from the replayed engine 3, from the tape 0 (missing dumps {inputs[0]}); max |footprint| diff 0, max |cov| diff 0"
        cl = f"camera mask complement: {comp[0]} updates carry it, {comp[1]} rebuilt, {comp[2]} failed the probe guard"
    else:
        tracks = (f"tracks from the replayed engine 3, from the tape 0 (missing dumps {inputs[0]}, truncated dumps {inputs[1]}, "
                  f"instances with no dump {inputs[2]}); max |footprint| diff 0, max |cov| diff 0")
        cl = (f"camera mask complement: {comp[0]} updates carry it, {comp[1]} rebuilt, {comp[2]} failed the probe guard, "
              f"{comp[3]} without recorded inputs (pre-1b dump)")
    lines += ["cycles 15 (with detections 15), births live 3 replay 3, merges live 0 replay 0",
              f"mismatching cycles: births {c['births']} merges {c['merges']} assignment {c['assignment']} candidates "
              f"{c['candidates']} track order {c['order']} hold {c['hold']}",
              tracks,
              "engine: 3 live results, 0 differ from the replay",
              cl,
              "belief rows 15 (dropped last rows 0) -> x.csv",
              "wall time 0.001 s; speed: 4.00 scene s in 0.001 wall s = 4000.0x real time",
              f"tape v3 recorded by build {REC}; replayed by build {build}",
              verdict]
    return "\n".join(lines) + "\n"


FAKE = '''#!/usr/bin/env python3
import pathlib, shutil, sys
DATA = pathlib.Path({data!r})
tape = pathlib.Path(sys.argv[1])
csv = sys.argv[sys.argv.index("--csv") + 1]
key = tape.parent.parent.parent.name + "_" + tape.name
out = (DATA / (key + ".out")).read_text()
if out.startswith("EXIT "):          # a crashing build: no CSV, nothing on stdout
    sys.exit(int(out.split()[1]))
shutil.copy(DATA / (key + ".csv"), csv)
out = (DATA / (key + ".out")).read_text()
sys.stdout.write(out)
sys.exit(0 if out.rstrip().endswith(("REPRODUCED", "AGREES")) and "NOT REPRODUCED" not in out else 1)
'''


def _fake_build(root: Path, name: str) -> Path:
    data = root / f"fake_{name}"
    data.mkdir()
    exe = root / f"tracker_replay_{name}"
    exe.write_text(FAKE.format(data=str(data)))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return exe


WBT = """#VRML_SIM R2023b utf8
DEF CHAIR_A Solid {
  translation 0 0 0
  children [ Shape { geometry Box { size 0.5 0.5 0.9 } } ]
}
DEF CHAIR_B Solid {
  translation 2 0 0
  children [ Shape { geometry Box { size 0.5 0.5 0.9 } } ]
}
DEF CHAIR_C Solid {
  translation 0 2 0
  children [ Shape { geometry Box { size 0.5 0.5 0.9 } } ]
}
"""


def make_set(root: Path, n_pass=2, b_build=None, b_differs=None, live_tamper=False, b_value_differs=False):
    """Returns (manifest path, build A exe, build B exe or None). Build A is the recording build (REPRODUCED). Build B, if
    asked, shifts chair_1 by 0.1 m and chair_2 by 0.05 m; b_differs marks chair_2 of pass 0 decision DIFFERS in B's CSV;
    b_value_differs marks EVERY track of B value DIFFERS (an engine change: values move, decisions do not)."""
    (root / "world.wbt").write_text(WBT)
    (root / "gt.tsv").write_text("".join(f"{n} {x} {y} 0 0 0 0.7071067811865476 0.7071067811865476\n"
                                         for n, (x, y) in GT.items()))
    a = _fake_build(root, "A")
    b = _fake_build(root, "B") if b_build else None
    lines = ["# synthetic stage-1 set\nrun_dir\tworld_wbt\tgt_tsv\trecorded_build\n"]
    for k in range(n_pass):
        run = root / f"run{k}"
        tape_dir = run / "replay" / "chair_concept"
        tape_dir.mkdir(parents=True)
        (tape_dir / "tracker_chair_100.bin").write_bytes(b"")
        rows = _replay_rows(k)
        key = f"run{k}_tracker_chair_100.bin"
        _write_csv(root / "fake_A" / (key + ".csv"), rows)
        (root / "fake_A" / (key + ".out")).write_text(_out_text(REC, "REPRODUCED"))
        if b:
            dec = {"chair_2": "DIFFERS"} if b_differs and k == 0 else {}
            val = dict.fromkeys(NODES, "DIFFERS") if b_value_differs else {}
            _write_csv(root / "fake_B" / (key + ".csv"), _replay_rows(k, {"chair_1": 0.1, "chair_2": 0.05}, dec, val))
            if dec:
                txt = _out_text(b_build, "COUNTERFACTUAL, DIFFERS",
                                ["cycle 7 t=0.10s: assignment differs: det 0: live 34548217672630293 / replay none;"],
                                {"assignment": 1})
            elif val:
                txt = _out_text(b_build, "COUNTERFACTUAL, DIFFERS", ["cycle 3 t=0.20s: instance 34548217672630292 (chair_1): 1 "
                                                                     "engine result(s) not reproduced bit for bit (dump x.bin)"])
            else:
                txt = _out_text(b_build, "COUNTERFACTUAL, AGREES")
            (root / "fake_B" / (key + ".out")).write_text(txt)
        live = _live_rows(rows)
        if live_tamper and k == 0:
            live[3]["cx"] = format(float(live[3]["cx"]) + 0.001, ".6g")
        (run / "tracklogs").mkdir()
        _write_csv(run / "tracklogs" / "chair_concept_track_log.csv", live)
        with open(run / "gt_error.csv", "w") as f:
            f.write("ts_ms,gt_x,gt_y,gt_theta,room_name,room_est_x,room_est_y,room_est_yaw\n")
            for r in live:
                f.write(f"{r['wall_ms']},{r['robot_x']},{r['robot_y']},0,room_1,{r['robot_x']},{r['robot_y']},0\n")
        lines.append(f"{run}\t{root / 'world.wbt'}\t{root / 'gt.tsv'}\t{REC}\n")
    m = root / "set.tsv"
    m.write_text("".join(lines))
    return m, a, b


@pytest.fixture(autouse=True)
def _one_room(monkeypatch):
    monkeypatch.setattr(gt, "room_polygons", lambda wbt: {"room_1": np.array([[-3, -3], [5, -3], [5, 5], [-3, 5]], float)})


def _run(m, builds, out):
    args = ["--set", str(m), "--out", str(out)]
    for name, exe in builds:
        args += ["--build", f"{name}={exe}"]
    assert bench.main(args) == 0
    return (out / "bench_report.txt").read_text()


def test_deterministic(tmp_path):
    m, a, _ = make_set(tmp_path)
    r1 = _run(m, [("A", a)], tmp_path / "out1")
    r2 = _run(m, [("A", a)], tmp_path / "out2")
    assert r1 == r2
    assert (tmp_path / "out1" / "objects.csv").read_bytes() == (tmp_path / "out2" / "objects.csv").read_bytes()
    # the trusted run: no UNTRUSTED anywhere, every section present, in order, and the limits quoted
    assert "UNTRUSTED" not in r1
    heads = [r1.index(f"== {k}.") for k in range(1, 8)]
    assert heads == sorted(heads)
    assert bench.LIMITS in r1
    # every chair is matched, and the big room id survived the CSV round trips
    o = pd.read_csv(tmp_path / "out1" / "objects.csv", dtype={"room_id": "Int64"})
    assert set(o["node"]) == set(NODES) and set(o["room_id"]) == {ROOM}


def test_limits_are_the_spec_verbatim():
    spec = (Path(__file__).resolve().parents[3] / "docs/superpowers/specs/2026-12-17-replay-bench-design.md").read_text()
    sec = spec.split("## Known limits to state in every report\n\n", 1)[1].split("\n## ", 1)[0].rstrip("\n")
    assert bench.LIMITS == sec


def test_two_build_excludes_differs(tmp_path):
    m, a, b = make_set(tmp_path, b_build="buildB00000002", b_differs=True)
    rep = _run(m, [("A", a), ("B", b)], tmp_path / "out")
    p = pd.read_csv(tmp_path / "out" / "paired.csv")
    pairs = set(zip(p["pass"], p["node"]))
    assert ("run0", "chair_2") not in pairs                  # DIFFERS in build B: kept out
    assert ("run1", "chair_2") in pairs and ("run0", "chair_1") in pairs and len(pairs) == 5
    sec4 = rep.split("== 4.", 1)[1].split("== 5.", 1)[0]
    assert "coarse" not in rep and "decision" in sec4.splitlines()[0] and "UNTRUSTED" not in sec4
    assert set(p["trusted"]) == {True}
    line = next(ln for ln in sec4.splitlines() if ln.lstrip().startswith("chair"))
    assert "decision DIFFERS 1/6" in line and "GT changed 0/" in line
    # the paired e_xy_mean difference is the mean over the 5 kept tracks only
    want = p["d_e_xy_mean"].mean()
    assert f"{want:+.4f}" in line
    o = pd.read_csv(tmp_path / "out" / "objects.csv")
    sel = (o["build"] == "B") & (o["pass"] == "run0") & (o["node"] == "chair_2")
    assert set(o.loc[sel, "decision_verdict"]) == {"DIFFERS"} and set(o.loc[sel, "value_verdict"]) == {"REPRODUCED"}
    # spec decision 7, "scored separately": B's decision-DIFFERS track has its own per-class line in section 3, not pooled
    sec3 = rep.split("== 3.", 1)[1].split("== 4.", 1)[0]
    b3 = sec3.split("build B", 1)[1]
    assert "chair (decision DIFFERS: scored apart) objects 1" in b3
    assert "chair (decision DIFFERS" not in sec3.split("build B", 1)[0]


def test_value_only_change_pairs_every_track(tmp_path):
    """C1: a build whose ENGINE values differ but whose decisions all reproduce (value_verdict DIFFERS, decision_verdict
    REPRODUCED on every track) is the measured effect: every track is paired."""
    m, a, b = make_set(tmp_path, b_build="buildB00000002", b_value_differs=True)
    rep = _run(m, [("A", a), ("B", b)], tmp_path / "out")
    p = pd.read_csv(tmp_path / "out" / "paired.csv")
    assert len(p) == 6 and set(zip(p["pass"], p["node"])) == {(f"run{k}", n) for k in range(2) for n in NODES}
    assert (p.loc[p["node"] == "chair_1", "d_e_xy_mean"] > 0.05).all()
    line = next(ln for ln in rep.split("== 4.", 1)[1].splitlines() if ln.lstrip().startswith("chair"))
    assert "paired 6" in line and "decision DIFFERS 0/6" in line and "value DIFFERS 6/6" in line


def test_decision_verdict_from_final_row_only(tmp_path):
    """The verdict is read from each node's LAST CSV row (sticky): earlier REPRODUCED rows do not hide a final DIFFERS, and a
    console MISMATCH line is not used to attribute anything."""
    m, a, b = make_set(tmp_path, b_build="buildB00000002", b_differs=True)
    rows = bench.read_csv(tmp_path / "fake_B" / "run0_tracker_chair_100.bin.csv")
    v = bench.csv_verdicts(rows)
    assert v["chair_2"] == ("DIFFERS", "REPRODUCED") and v["chair_1"] == ("REPRODUCED", "REPRODUCED")
    assert not hasattr(bench, "track_verdicts")


def test_old_single_verdict_column_is_read(tmp_path):
    """The pinned recording binary (built before the split) writes one `verdict` column: read as both verdicts."""
    df = pd.DataFrame(_replay_rows(0, decision={"chair_3": "DIFFERS"}, old_verdict=True))
    v = bench.csv_verdicts(df)
    assert v["chair_3"] == ("DIFFERS", "DIFFERS") and v["chair_1"] == ("REPRODUCED", "REPRODUCED")


def test_selfcheck_failure_marks_untrusted(tmp_path):
    m, a, _ = make_set(tmp_path, live_tamper=True)
    rep = _run(m, [("A", a)], tmp_path / "out")
    top = rep.split("== 1.", 1)[0]
    assert "UNTRUSTED" in top and "SELF-CHECK FAILED" in top and "RUN0" in top
    assert "RUN1" not in top                                   # the other pass is fine
    sec2 = rep.split("== 2.", 1)[1].split("== 3.", 1)[0]
    assert "pass run0  UNTRUSTED" in sec2 and "pass run1  trusted" in sec2
    sec3 = rep.split("== 3.", 1)[1].split("== 4.", 1)[0]
    assert "UNTRUSTED" in sec3


def test_no_recording_build_is_untrusted(tmp_path):
    m, a, _ = make_set(tmp_path, n_pass=1)
    for f in (tmp_path / "fake_A").glob("*.out"):
        f.write_text(f.read_text().replace(f"replayed by build {REC}", "replayed by build other0000001")
                     .replace("REPRODUCED", "COUNTERFACTUAL, AGREES"))
    rep = _run(m, [("A", a)], tmp_path / "out")
    assert "NO RECORDING BUILD" in rep.split("== 1.", 1)[0]


def test_manifest_lists_every_stage1_pass():
    m = bench.read_manifest(Path(bench.__file__).parent / "tapesets" / "stage1.tsv")
    names = [Path(p.run_dir).name for p in m]
    assert names == ["tourED_p1", "tourEDw_p2", "tourEE_p1", "tourEEw_p2", "tourEF_p1", "tourEFw_p2"]
    ef = [p for p in m if p.name.startswith("tourEF")]
    assert {p.recorded_build for p in ef} == {"dbc665ab39d2"}
    assert {p.reference_replayer for p in ef} == {
        "/home/pbustos/robocomp/components/active_inference.worktrees/live-bins/rb1b-ref/tracker_replay"}
    assert {p.reference_replayer for p in m if not p.name.startswith("tourEF")} == {""}
    txt = (Path(bench.__file__).parent / "tapesets" / "stage1.tsv").read_text()
    assert "COUNTERFACTUAL" in txt


def test_missing_run_dir_is_reported_not_a_crash(tmp_path):
    """I5: a manifest row whose run dir does not exist yet: the pass says 'run dir missing', the run completes."""
    m, a, _ = make_set(tmp_path, n_pass=1)
    with open(m, "a") as f:
        f.write(f"{tmp_path / 'tourEF_p1'}\t{tmp_path / 'world.wbt'}\t{tmp_path / 'gt.tsv'}\tdbc665ab39d2\n")
    rep = _run(m, [("A", a)], tmp_path / "out")
    assert "RUN DIR MISSING" in rep.split("== 1.", 1)[0]
    assert "pass tourEF_p1  UNTRUSTED" in rep and "pass run0  trusted" in rep


def test_gt_in_unvisited_room_is_listed_not_missed(tmp_path, monkeypatch):
    """An unmatched GT object in a world room the robot never entered (no gt_error pose in it): listed, not a miss."""
    monkeypatch.setattr(gt, "room_polygons", lambda wbt: {
        "room_1": np.array([[-3, -3], [5, -3], [5, 5], [-3, 5]], float),
        "room_9": np.array([[10, 10], [12, 10], [12, 12], [10, 12]], float)})
    m, a, _ = make_set(tmp_path, n_pass=1)
    with open(tmp_path / "gt.tsv", "a") as f:
        f.write("CHAIR_D 11 11 0 0 0 0.7071067811865476 0.7071067811865476\n")
    (tmp_path / "world.wbt").write_text(WBT + WBT.split("\n", 1)[1].split("DEF CHAIR_B")[0]
                                        .replace("CHAIR_A", "CHAIR_D").replace("translation 0 0 0", "translation 11 11 0"))
    rep = _run(m, [("A", a)], tmp_path / "out")
    assert "misses 0 []" in rep.split("== 5.", 1)[1]
    sec6 = rep.split("== 6.", 1)[1].split("== 7.", 1)[0]
    assert "CHAIR_D" in sec6 and "never entered" in sec6


def test_section2_track_verdict_counts(tmp_path):
    m, a, b = make_set(tmp_path, n_pass=1, b_build="buildB00000002", b_differs=True)
    sec2 = _run(m, [("A", a), ("B", b)], tmp_path / "out").split("== 2.", 1)[1].split("== 3.", 1)[0]
    tl = [ln for ln in sec2.splitlines() if "tracks " in ln]
    assert len(tl) == 2 and not any("coarse" in ln for ln in tl)
    assert "decisions REPRODUCED 3 DIFFERS 0" in tl[0] and "decisions REPRODUCED 2 DIFFERS 1" in tl[1]
    assert all("not replayed (no dump) 0" in ln for ln in tl)


def test_untrusted_pass_tags_paired_and_ungraded(tmp_path):
    m, a, b = make_set(tmp_path, b_build="buildB00000002", live_tamper=True)
    with open(tmp_path / "gt.tsv", "a") as f:
        f.write("CHAIR_Z 1 1 0 0 0 0 0\n")          # invalid quaternion: an ungraded GT object in every pass
    rep = _run(m, [("A", a), ("B", b)], tmp_path / "out")
    sec4 = rep.split("== 4.", 1)[1].split("== 5.", 1)[0]
    assert "UNTRUSTED" in sec4.splitlines()[0] and "run0" in sec4.splitlines()[0]
    p = pd.read_csv(tmp_path / "out" / "paired.csv")
    assert set(p.loc[p["pass"] == "run0", "trusted"]) == {False} and set(p.loc[p["pass"] == "run1", "trusted"]) == {True}
    sec6 = [ln for ln in rep.split("== 6.", 1)[1].split("== 7.", 1)[0].splitlines() if "CHAIR_Z" in ln]
    assert len(sec6) == 4
    assert all("UNTRUSTED" in ln for ln in sec6 if ln.lstrip().startswith("run0"))
    assert not any("UNTRUSTED" in ln for ln in sec6 if ln.lstrip().startswith("run1"))


def test_paired_excludes_changed_gt(tmp_path):
    """Same node, AGREES in both builds, but matched to a different GT object in B: not a pair, and counted."""
    m, a, b = make_set(tmp_path, b_build="buildB00000002")
    f = tmp_path / "fake_B" / "run1_tracker_chair_100.bin.csv"
    rows = list(csv.DictReader(open(f)))
    pos = {r["node"]: (r["cx"], r["cy"]) for r in rows}
    for r in rows:   # chair_1 <-> chair_2 positions swapped
        other = {"chair_1": "chair_2", "chair_2": "chair_1"}.get(r["node"])
        if other:
            r["cx"], r["cy"] = pos[other]
    _write_csv(f, rows)
    rep = _run(m, [("A", a), ("B", b)], tmp_path / "out")
    p = pd.read_csv(tmp_path / "out" / "paired.csv")
    pairs = set(zip(p["pass"], p["node"]))
    assert ("run1", "chair_1") not in pairs and ("run1", "chair_2") not in pairs and len(pairs) == 4
    assert (p["gt_A"] == p["gt_B"]).all()
    line = next(ln for ln in rep.split("== 4.", 1)[1].splitlines() if ln.lstrip().startswith("chair"))
    assert "GT changed 2/6" in line


def test_single_pass_ci_is_na(tmp_path):
    m, a, _ = make_set(tmp_path, n_pass=1)
    sec3 = _run(m, [("A", a)], tmp_path / "out").split("== 3.", 1)[1].split("== 4.", 1)[0]
    assert "CI n/a (1 pass)" in sec3 and "[" not in sec3.split("e_xy_mean", 1)[1].split("e_xy_final", 1)[0]
    # passes counted are those with finite values, not those that merely hold the class
    v = bench._boot([np.array([1.0, 2.0]), np.array([math.nan])], np.mean)
    assert v[3] == 1 and bench._ci(v) == "1.500 CI n/a (1 pass)"
    v = bench._boot([np.array([1.0]), np.array([3.0])], np.mean)
    assert v[3] == 2 and bench._ci(v).endswith("(2 passes)")


def test_broken_inputs_mark_the_pass_not_abort(tmp_path):
    m, a, b = make_set(tmp_path, n_pass=3, b_build="buildB00000002")
    (tmp_path / "fake_B" / "run0_tracker_chair_100.bin.out").write_text("EXIT 139\n")   # B crashes on run0
    (tmp_path / "run1" / "gt_error.csv").unlink()                                       # run1: no gt_error
    (tmp_path / "run2" / "replay" / "chair_concept" / "tracker_chair_200.bin").write_bytes(b"")  # run2: two tapes
    rep = _run(m, [("A", a), ("B", b)], tmp_path / "out")
    top = rep.split("== 1.", 1)[0]
    assert "RUN0" in top and "RC=139" in top
    assert "RUN1" in top and "GT_ERROR.CSV" in top
    assert "RUN2" in top and "2 TRACKER TAPES" in top
    sec2 = rep.split("== 2.", 1)[1].split("== 3.", 1)[0]
    assert "pass run0  UNTRUSTED" in sec2 and "pass run1  UNTRUSTED" in sec2 and "pass run2  UNTRUSTED" in sec2


def test_not_replayed_node_ungraded_never_scored_or_paired(tmp_path):
    """I2: a node whose rows are all replayed == 0 (no usable dump) is UNGRADED 'not replayed (no dump)' in every build: never
    scored, never paired; its GT object is claimed (not a miss). The tool's missing / truncated dump counts are a pass note."""
    m, a, b = make_set(tmp_path, n_pass=1, b_build="buildB00000002")
    for build in ("A", "B"):
        f = tmp_path / f"fake_{build}" / "run0_tracker_chair_100.bin.csv"
        rows = list(csv.DictReader(open(f)))
        for r in rows:
            if r["node"] == "chair_3":
                r["replayed"] = "0"
                r["h"] = r["var_yaw_marg"] = "nan"
                for x in range(6):
                    for y in range(6):
                        r[f"c{x}{y}"] = "nan"
        _write_csv(f, rows)
        o = tmp_path / f"fake_{build}" / "run0_tracker_chair_100.bin.out"
        o.write_text(o.read_text().replace("(missing dumps 0, truncated dumps 0,", "(missing dumps 1, truncated dumps 2,"))
    rep = _run(m, [("A", a), ("B", b)], tmp_path / "out")
    o = pd.read_csv(tmp_path / "out" / "objects.csv")
    assert "chair_3" not in set(o["node"])
    p = pd.read_csv(tmp_path / "out" / "paired.csv")
    assert "chair_3" not in set(p["node"]) and len(p) == 2
    sec6 = rep.split("== 6.", 1)[1].split("== 7.", 1)[0]
    # per build: the node's own line and its claimed GT object's "claimed by chair_3: not replayed" line
    assert sum("chair_3" in ln and "not replayed (no dump)" in ln for ln in sec6.splitlines()) == 4
    assert "misses 0 []" in rep.split("== 5.", 1)[1]
    sec2 = rep.split("== 2.", 1)[1].split("== 3.", 1)[0]
    assert "note: replay inputs (build A): missing dumps 1, truncated dumps 2" in sec2
    assert "pass run0  trusted" in sec2                       # a note, not UNTRUSTED by itself


def test_complement_counts_per_pass(tmp_path):
    """I3: per build per pass in section 2. Recording build with rebuilt < carried or a failed probe: UNTRUSTED; another
    build: a note naming the frames it ran with the complement OFF. A pre-1b tape says 'not recorded', not '0 failed'."""
    m, a, b = make_set(tmp_path, n_pass=3, b_build="buildB00000002")
    def out(build, k, **kw):
        f = tmp_path / f"fake_{build}" / f"run{k}_tracker_chair_100.bin.out"
        v = "REPRODUCED" if build == "A" else "COUNTERFACTUAL, AGREES"
        f.write_text(_out_text(REC if build == "A" else "buildB00000002", v, **kw))
    out("A", 0, comp=(10, 10, 0, 0)); out("B", 0, comp=(10, 7, 0, 0))     # run0: B ran 3 frames with the term OFF
    out("A", 1, comp=(10, 10, 2, 0)); out("B", 1, comp=(10, 10, 2, 0))    # run1: the recording build failed the probe
    out("A", 2, comp=(10, 0, 0, 10)); out("B", 2, comp=(10, 0, 0, 10))    # run2: a pre-1b tape
    rep = _run(m, [("A", a), ("B", b)], tmp_path / "out")
    sec2 = rep.split("== 2.", 1)[1].split("== 3.", 1)[0]
    p0, p1, p2 = (sec2.split(f"pass run{k}", 1)[1].split("pass run", 1)[0] for k in range(3))
    assert "pass run0  trusted" in sec2 and "complement (build A): 10 carry, 10 rebuilt, 0 failed the probe guard" in p0
    assert "PROBLEM" in p0 and "build B ran with complement OFF on 3 frames" in p0
    assert "pass run1  UNTRUSTED" in sec2 and "complement (build A): 10 carry, 10 rebuilt, 2 failed the probe guard  PROBLEM" in p1
    assert "complement (build A): not recorded (pre-1b tape)" in p2 and "0 failed" not in p2
    top = rep.split("== 1.", 1)[0]
    assert "RUN1" in top and "COMPLEMENT" in top and "RUN0" not in top
    assert bench.parse_replay_out(_out_text("x", "REPRODUCED", comp=(5, 4, 1, 0))).complement == (5, 4, 1, 0)
    assert bench.parse_replay_out(_out_text("x", "REPRODUCED", comp=(5, 4, 1, 0), old=True)).complement == (5, 4, 1, None)


def test_section3_headline_is_trusted_passes_only(tmp_path):
    """Section 3's headline pools TRUSTED passes only; untrusted passes are reported in a separate block below it."""
    m, a, _ = make_set(tmp_path, live_tamper=True)
    rep = _run(m, [("A", a)], tmp_path / "out")
    sec3 = rep.split("== 3.", 1)[1].split("== 4.", 1)[0]
    head, _, untrusted = sec3.partition("UNTRUSTED PASSES")
    assert untrusted, "no separate untrusted block"
    assert "run0" not in head and "passes holding the class 1" in head
    assert "run0" in untrusted and "passes holding the class 1" in untrusted


def _with_ref(m: Path, ref: str) -> None:
    """Rewrite a fixture manifest to the 5-column form with `ref` as every row's reference_replayer."""
    lines = m.read_text().splitlines()
    out = []
    for ln in lines:
        if ln.startswith("#") or not ln.strip():
            out.append(ln)
        elif ln.startswith("run_dir"):
            out.append(ln + "\treference_replayer")
        else:
            out.append(ln + "\t" + ref)
    m.write_text("\n".join(out) + "\n")


def test_reference_replayer_is_the_recording_equivalent(tmp_path):
    """Item B: the manifest's reference_replayer (a pinned tracker_replay whose build id is NOT the tape's: a replay-side fix
    changed it) is run by the driver and IS the self-check, whatever its id; COUNTERFACTUAL, AGREES from it is a reproduction.
    The --build given is then diagnostic only even though its id equals the tape's."""
    m, a, _ = make_set(tmp_path, n_pass=1)
    ref = _fake_build(tmp_path, "R")
    for f in (tmp_path / "fake_A").iterdir():
        (tmp_path / "fake_R" / f.name).write_bytes(f.read_bytes())
    for f in (tmp_path / "fake_R").glob("*.out"):
        f.write_text(f.read_text().replace(f"replayed by build {REC}", "replayed by build refbuild0009")
                     .replace("REPRODUCED", "COUNTERFACTUAL, AGREES"))
    _with_ref(m, str(ref))
    rep = _run(m, [("A", a)], tmp_path / "out")
    sec2 = rep.split("== 2.", 1)[1].split("== 3.", 1)[0]
    assert "UNTRUSTED" not in rep and "pass run0  trusted" in sec2
    assert f"reference replayer: {ref} (build refbuild0009; recording-equivalent" in sec2
    assert "ref: COUNTERFACTUAL, AGREES (reference replayer (recording-equivalent)); tape by recbuild000001; self-check ok" in sec2
    assert "A: REPRODUCED (not the recording build: diagnostic only)" in sec2
    assert (tmp_path / "out" / "replay" / "run0" / "ref" / "chair_concept.csv").exists()
    # the reference replayer's verdicts are not scored as a build
    assert "build ref" not in rep.split("== 3.", 1)[1]


def test_reference_replayer_missing_or_differing_is_untrusted(tmp_path):
    m, a, _ = make_set(tmp_path, n_pass=1)
    _with_ref(m, str(tmp_path / "no_such_dir" / "tracker_replay"))
    rep = _run(m, [("A", a)], tmp_path / "out")
    assert "REFERENCE REPLAYER MISSING" in rep.split("== 1.", 1)[0] and "pass run0  UNTRUSTED" in rep
    m2, a2, _ = make_set(tmp_path / "b", n_pass=1) if (tmp_path / "b").mkdir() is None else None
    ref = _fake_build(tmp_path / "b", "R")
    for f in (tmp_path / "b" / "fake_A").iterdir():
        (tmp_path / "b" / "fake_R" / f.name).write_bytes(f.read_bytes())
    for f in (tmp_path / "b" / "fake_R").glob("*.out"):
        f.write_text(f.read_text().replace(f"replayed by build {REC}", "replayed by build refbuild0009")
                     .replace("REPRODUCED", "COUNTERFACTUAL, DIFFERS"))
    _with_ref(m2, str(ref))
    rep = _run(m2, [("A", a2)], tmp_path / "b" / "out")
    assert "REFERENCE REPLAYER GIVES COUNTERFACTUAL, DIFFERS" in rep.split("== 1.", 1)[0]
