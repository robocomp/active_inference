import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import class_knowledge as ck  # noqa: E402

REPLY = {"width": {"mean": 1.65, "sd": 0.1, "min": 1.2, "max": 1.9}, "depth": {"mean": 0.75, "sd": 0.05, "min": 0.65, "max": 0.9},
         "height": {"mean": 0.57, "sd": 0.04, "min": 0.45, "max": 0.65}, "note": "alcove tubs", "p_against_wall": 0.9, "wall_note": "alcove",
         "layers": {"width": 0.10, "depth": 0.12, "note": "rim against basin"}}


def test_layers_from_knowledge():
    out = ck.validate(REPLY)["layers"]
    assert out["w"] == 0.10 and out["d"] == 0.12 and "rim against basin" in out["source"]


@pytest.mark.parametrize("side,v", [("width", -0.1), ("width", 5.0), ("depth", 0.75), ("depth", float("nan"))])
def test_layers_must_fit_in_the_object(side, v):   # an inner layer is inside the object: 0 <= difference < its mean size
    with pytest.raises(ValueError):
        ck.validate({**REPLY, "layers": {**REPLY["layers"], side: v}})


def test_the_question_asks_for_the_layers_and_names_only_the_class():
    p = ck.prompt("bathtub")
    assert "'layers'" in p and "bathtub" in p and "layers" in ck.SCHEMA["required"]


def test_the_objections_reach_the_question():
    p = ck.prompt("bathtub", ["H too high for alcove tubs"])
    assert "H too high for alcove tubs" in p and p.startswith(ck.prompt("bathtub").removesuffix("JSON only."))
