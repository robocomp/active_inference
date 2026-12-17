import os

from tools.bench import tracklogs

HDR = "wall_ms,capture_ms,agent,node,node_id,class,room_id,cx\n"


def _w(path, first_wall):
    with open(path, "w") as f:
        f.write(HDR)
        f.write(f"{first_wall},1,a,n,1,c,1,0.5\n")
        f.write(f"{first_wall + 10},2,a,n,1,c,1,0.5\n")


def _run(tmp_path, gt_first_ts=4000, gt_last_ts=9000, rotated_wall=1000, plain_wall=5000):
    tl = tmp_path / "tracklogs"
    tl.mkdir()
    _w(tl / "bed_concept_track_log.csv.20261216_100000", rotated_wall)
    _w(tl / "bed_concept_track_log.csv", plain_wall)
    (tmp_path / "gt_error.csv").write_text(f"ts_ms,gt_x\n{gt_first_ts},0\n{gt_last_ts},0\n")
    return str(tmp_path)


def test_pass_logs_splits_rotated_pass2(tmp_path):
    run = _run(tmp_path)
    got = tracklogs.pass_logs(run)
    assert got == {"bed_concept": os.path.join(run, "tracklogs", "bed_concept_track_log.csv")}


def test_pass_logs_pass1_gets_rotated(tmp_path):
    # pass 1 started at 1000: the rotated file is this run's, the plain one is a later pass
    run = _run(tmp_path, gt_first_ts=900, gt_last_ts=3000)
    got = tracklogs.pass_logs(run)
    assert got["bed_concept"].endswith("bed_concept_track_log.csv.20261216_100000")


def test_pass_logs_never_concatenates(tmp_path):
    run = _run(tmp_path)
    assert len(tracklogs.pass_logs(run)) == 1


def test_pass_logs_single_plain_file(tmp_path):
    tl = tmp_path / "tracklogs"
    tl.mkdir()
    _w(tl / "chair_concept_track_log.csv", 5000)
    (tmp_path / "gt_error.csv").write_text("ts_ms,gt_x\n4000,0\n9000,0\n")
    assert tracklogs.pass_logs(str(tmp_path)) == {"chair_concept": str(tl / "chair_concept_track_log.csv")}


def test_pass_logs_no_file_after_pass_start_is_omitted(tmp_path):
    # every file begins before the pass: nothing of this pass was logged -> the agent is absent, not wrong
    run = _run(tmp_path, gt_first_ts=9000, gt_last_ts=9500)
    assert tracklogs.pass_logs(run) == {}
