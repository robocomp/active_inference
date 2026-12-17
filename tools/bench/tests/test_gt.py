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
    assert bench and all(math.isfinite(o.x) and math.isfinite(o.yaw) for o in bench)
    print("\nname cls w d h source")
    for o in bench:
        print(o.name, o.cls, o.w, o.d, o.h, o.size_source)
    print("UNGRADED SIZE:", [o.name for o in bench if o.size_source == "none"])
    by = {o.name: o for o in objs}
    assert abs(by["TABLE_ROUND"].w - 1.2) < 1e-6 and by["TABLE_ROUND"].size_source != "none"
    assert abs(by["CHAIR_0"].yaw - 1.0472) < 1e-3
