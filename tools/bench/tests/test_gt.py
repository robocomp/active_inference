import math
from pathlib import Path

from tools.bench import gt

ROOT = Path(__file__).resolve().parents[3]
TSV = "/home/pbustos/robocomp/components/active_inference/room_concept/estimation_scripts/crossing/fixtures/three_rooms_objects_live1212/gt_objects.tsv"
WBT = "/home/pbustos/robocomp/components/webots-shadow/worlds/piso/threerooms-piso-living.wbt"


def test_yaw_error():
    assert abs(gt.yaw_error(0.1, 0.1 + math.pi, math.pi)) < 1e-9
    assert abs(gt.yaw_error(0.1, 0.4, 2 * math.pi) - 0.3) < 1e-9
    assert gt.yaw_error(1.0, 2.0, 0) == 0
    assert abs(gt.yaw_error(0.1, 2 * math.pi - 0.1, 2 * math.pi) - 0.2) < 1e-9


def test_class_of():
    assert gt.class_of("FRIDGE_0") == "refrigerator"
    assert gt.class_of("SOFA_0") is None
    assert gt.class_of("TABLE_ROUND") == "table"
    assert gt.class_of("NIGHTSTAND_L") == "nightstand"
    assert gt.class_of("CABINET_0") is None


def test_yaw_period():
    assert gt.yaw_period("table") == math.pi
    assert gt.yaw_period("table", "TABLE_ROUND") == 0
    assert gt.yaw_period("chair") == 2 * math.pi


def test_load_living():
    objs = gt.load(TSV, WBT)
    bench = [o for o in objs if o.cls is not None]
    assert bench and all(math.isfinite(o.x) and math.isfinite(o.yaw) for o in bench if o.pose_note is None)
    print('POSE UNGRADED:', [(o.name, o.pose_note) for o in bench if o.pose_note])
    print("\nname cls w d h source")
    for o in bench:
        print(o.name, o.cls, o.w, o.d, o.h, o.size_source[:12] + '..' + o.size_source[40:] if len(o.size_source) > 40 else o.size_source)
    print("UNGRADED SIZE:", [o.name for o in bench if o.size_source == "none"])
    by = {o.name: o for o in objs}
    assert abs(by["TABLE_ROUND"].w - 1.2) < 1e-6 and by["TABLE_ROUND"].size_source != "none"
    for t in ("TABLE_1", "TABLE_1B"):
        assert by[t].pose_note and math.isnan(by[t].yaw) and gt.period_of(by[t]) == "unknown pose"
    assert abs(by["TABLE_ROUND"].w - 1.2) < 1e-6
    # the protos resolved from the Webots asset cache
    for n in ("CHAIR_0", "BED_1", "TOILET_1"):
        assert by[n].size_source != "none" and by[n].w > 0.3, n
    
    assert abs(by["CHAIR_0"].yaw - (1.0472 + math.pi / 2)) < 1e-3  # node yaw + the chair offset


def _raw():
    return {l.split()[0]: [float(v) for v in l.split()[1:3]] for l in open(TSV)}


def test_pinned_sizes_and_centres():
    """w, d, h and the centre shift (centre - raw origin), with the evidence in gt.py's docstring."""
    by = {o.name: o for o in gt.load(TSV, WBT)}
    raw = _raw()
    # name: (w, d, h, centre shift in the room frame)
    want = {"FRIDGE_0": (0.679, 0.539, 1.989, (-0.2695, 0.0)),    # c3a_objects.py REF_OFFSET (0.2695, 0) rotated by yaw pi
            "HOOD_0": (1.296, 0.5, 0.85, (0.0, 0.0)),
            "NIGHTSTAND_L": (0.5046, 0.5087, 0.6155, (0.0, 0.0)),
            "TOILET_1": (0.589, 0.738, 1.010, (-0.0087, 0.0657)),  # c3a: "toilet 0.06 m"; (-0.066, -0.0085) rotated by -pi/2
            "BED_1": (1.766, 2.090, 1.250, (0.0077, 0.0)),         # node yaw -pi/2: local bbox centre (0, -0.0077) rotated
            "CHAIR_1": (0.5, 0.534, 0.999, (-0.017, 0.0))}          # node yaw 0: (-0.017, 0)
    for n, (w, d, h, (dx, dy)) in want.items():
        o = by[n]
        assert all(
            abs(a - b) < 0.002 for a, b in ((o.w, w), (o.d, d), (o.h, h))), (n, o.w, o.d, o.h)
        assert abs(o.x - raw[n][0] - dx) < 0.002 and abs(o.y - raw[n][1] - dy) < 0.002, (n, o.x, o.y)


def test_yaw_offsets():
    by = {o.name: o for o in gt.load(TSV, WBT)}
    assert gt.YAW_OFFSET == {"chair": math.pi / 2, "bed": math.pi / 2, "toilet": math.pi / 2, "hood": math.pi / 2,
                             "refrigerator": -math.pi / 2, "nightstand": 0.0, "table": 0.0}
    # engine +y must point at the back: BED_1/TOILET_1/NIGHTSTAND/HOOD_0/FRIDGE_0 all stand with their back to a wall
    for n, back in {"BED_1": (0, 1), "TOILET_1": (0, 1), "NIGHTSTAND_L": (0, 1), "HOOD_0": (-1, 0), "FRIDGE_0": (-1, 0)}.items():
        y = (-math.sin(by[n].yaw), math.cos(by[n].yaw))
        assert abs(y[0] - back[0]) < 1e-4 and abs(y[1] - back[1]) < 1e-4, n
    assert by["CHAIR_0"].yaw_note is None


def test_loud_failures(monkeypatch, tmp_path):
    monkeypatch.setattr(gt, "CACHE", tmp_path)  # an empty asset cache
    by = {o.name: o for o in gt.load(TSV, WBT)}
    for n in ("CHAIR_0", "BED_1", "TOILET_1"):
        assert by[n].w is None and by[n].size_source == "none" and "cache file" in by[n].size_note, n
    assert by["TABLE_ROUND"].w == 1.2 and by["TABLE_ROUND"].size_note is None
    assert by["TABLE_1"].size_note and by["TABLE_1"].yaw_note


def test_room_polygons_living_world():
    """The living world's rooms: three polygons, the areas wbt_rooms gives the base world (same walls and doors), and every
    bench-class GT object lies in exactly one room."""
    polys = gt.room_polygons(WBT)
    assert sorted(polys) == ["room_1", "room_2", "room_3"]
    areas = {k: round(gt.polygon_area(p), 2) for k, p in polys.items()}
    assert areas == {"room_1": 60.88, "room_2": 25.1, "room_3": 31.77}
    for o in gt.load(TSV, WBT):
        if o.cls is not None and math.isfinite(o.x):
            assert gt.room_of(polys, o.x, o.y) is not None, o.name
    assert gt.room_of(polys, 100.0, 100.0) is None


def test_room_polygons_refuses_other_walls(tmp_path):
    w = tmp_path / "other.wbt"
    w.write_text('#VRML_SIM R2023b utf8\nWall {\n  translation 0 0 0\n  size 0.1 4 2.4\n  name "w"\n}\n')
    import pytest
    with pytest.raises(ValueError):
        gt.room_polygons(str(w))
