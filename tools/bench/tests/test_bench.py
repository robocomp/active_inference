"""bench.py driver: deterministic report, two-build paired differences without DIFFERS tracks, UNTRUSTED on a failed self-check.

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


def _replay_rows(pass_k, shift=None):
    """3 nodes x 5 measured rows. Node k sits near GT object k; row times are distinct to 2 decimals."""
    shift = shift or {}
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


def _out_text(build, verdict, mismatches=(), counters=None):
    c = dict(births=0, merges=0, assignment=0, candidates=0, order=0, hold=0)
    c.update(counters or {})
    lines = ["live   cycle      1 t=    0.00s  (+0.000,+0.000)  born id=34548217672630292"]
    lines += [f"MISMATCH {m}" for m in mismatches]
    lines += ["cycles 15 (with detections 15), births live 3 replay 3, merges live 0 replay 0",
              f"mismatching cycles: births {c['births']} merges {c['merges']} assignment {c['assignment']} candidates "
              f"{c['candidates']} track order {c['order']} hold {c['hold']}",
              "tracks from the replayed engine 3, from the tape 0 (missing dumps 0); max |footprint| diff 0, max |cov| diff 0",
              "engine: 3 live results, 0 differ from the replay",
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


def make_set(root: Path, n_pass=2, b_build=None, b_differs=None, live_tamper=False):
    """Returns (manifest path, build A exe, build B exe or None). Build A is the recording build (REPRODUCED). Build B, if
    asked, shifts chair_1 by 0.1 m and chair_2 by 0.05 m, and marks chair_2 of pass 0 as DIFFERS (a MISMATCH at its row time)."""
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
            _write_csv(root / "fake_B" / (key + ".csv"), _replay_rows(k, {"chair_1": 0.1, "chair_2": 0.05}))
            if b_differs and k == 0:
                t = next(r["t_s"] for r in rows if r["node"] == "chair_2")
                txt = _out_text(b_build, "COUNTERFACTUAL, DIFFERS", [f"cycle 7 t={t:.2f}s: assignment differs"],
                                {"assignment": 1})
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
    assert "coarse" in sec4.splitlines()[0] and "UNTRUSTED" not in sec4
    assert set(p["trusted"]) == {True}
    line = next(ln for ln in sec4.splitlines() if ln.lstrip().startswith("chair"))
    assert "DIFFERS 1/6" in line and "GT changed 0/" in line
    # the paired e_xy_mean difference is the mean over the 5 kept tracks only
    want = p["d_e_xy_mean"].mean()
    assert f"{want:+.4f}" in line
    o = pd.read_csv(tmp_path / "out" / "objects.csv")
    assert set(o.loc[(o["build"] == "B") & (o["pass"] == "run0") & (o["node"] == "chair_2"), "verdict"]) == {"DIFFERS"}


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


def test_track_verdicts_attribution():
    df = pd.DataFrame({"node": ["a", "a", "b", "c"], "t_s": [1.0, 2.004, 2.0, 3.0]})
    out = bench.parse_replay_out(_out_text("x", "COUNTERFACTUAL, DIFFERS", ["cycle 7 t=2.00s: assignment differs"],
                                           {"assignment": 1}))
    assert bench.track_verdicts(out, df) == {"a": "DIFFERS", "b": "DIFFERS", "c": "AGREES"}
    # a mismatch the output does not attribute (cycle only, no time known for it): the rest is unknown, not AGREES
    out = bench.parse_replay_out(_out_text("x", "COUNTERFACTUAL, DIFFERS", ["cycle 9: hold differs"], {"hold": 1}))
    assert bench.track_verdicts(out, df) == {"a": "unknown", "b": "unknown", "c": "unknown"}
    out = bench.parse_replay_out(_out_text("x", "COUNTERFACTUAL, AGREES"))
    assert set(bench.track_verdicts(out, df).values()) == {"AGREES"}


def test_manifest_lists_every_stage1_pass():
    m = bench.read_manifest(Path(bench.__file__).parent / "tapesets" / "stage1.tsv")
    names = [Path(p.run_dir).name for p in m]
    assert names == ["tourED_p1", "tourEDw_p2", "tourEE_p1", "tourEEw_p2"]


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


def test_coarse_label_in_section2(tmp_path):
    m, a, _ = make_set(tmp_path, n_pass=1)
    sec2 = _run(m, [("A", a)], tmp_path / "out").split("== 2.", 1)[1].split("== 3.", 1)[0]
    tl = [ln for ln in sec2.splitlines() if "tracks " in ln]
    assert tl and all("coarse" in ln for ln in tl)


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
