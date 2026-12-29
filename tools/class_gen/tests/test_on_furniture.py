"""A class that rests on other objects (monitor, cup): spec 2026-12-29-resting-concepts-design.md."""
import copy
import json
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import assemble_manifest as am  # noqa: E402
import class_knowledge as ck  # noqa: E402
import create_concept as cc  # noqa: E402
import draft_structure as ds  # noqa: E402

FIX = Path(__file__).parent / "fixtures"
SK = json.loads((FIX / "crate_rests_ok.json").read_text())
REPLY = {"width": {"mean": 0.5, "sd": 0.08, "min": 0.35, "max": 0.7}, "depth": {"mean": 0.3, "sd": 0.05, "min": 0.2, "max": 0.45},
         "height": {"mean": 0.4, "sd": 0.06, "min": 0.25, "max": 0.6}, "note": "synthetic", "p_against_wall": 0.3, "wall_note": "x",
         "layers": {"width": 0.0, "depth": 0.0, "note": "flat"}, "stands_on": {"floor": 0.05, "elsewhere": 0.15, "note": "mostly desks"}}


def sk(**model):
    d = copy.deepcopy(SK)
    d["model"].update(model)
    return d


def test_resting_and_on_furniture_go_together_and_never_attach_to_a_wall():
    assert ds.validate(sk())["model"]["support"] == "rests_on"
    for bad, field in ((dict(sk(), family="floor_furniture"), "model.support"), (sk(support="floor_anchored"), "model.support"),
                       (dict(sk(), attachment={"kind": "wall_flush", "face": "back"}), "attachment")):
        with pytest.raises(ds.SkeletonError) as e:
            ds.validate(bad)
        assert e.value.field == field


def test_the_drafting_prompt_and_schema_offer_the_support():
    assert '(support "rests_on"' in ds.build_prompt("cup", [])
    assert "rests_on" in json.loads(ds.SCHEMA_PATH.read_text())["properties"]["model"]["properties"]["support"]["enum"]


def test_only_a_resting_class_is_asked_what_it_stands_on():
    assert ck.prompt("bathtub") == ck.prompt("bathtub", support="floor_anchored") and "stands_on" not in ck.prompt("bathtub")
    p = ck.prompt("cup", support="rests_on")
    assert "'stands_on'" in p and all(w in p for w in ("table", "cabinet", "nightstand", "desk")) and "own vertical size" in p
    assert "stands_on" in ck.schema("rests_on")["required"] and "stands_on" not in ck.schema("floor_anchored")["required"]


@pytest.mark.parametrize("floor,elsewhere", [(0.0, 0.2), (0.2, 0.0), (0.6, 0.4), (float("nan"), 0.1)])
def test_the_shares_are_probabilities_and_leave_room_for_the_known_furniture(floor, elsewhere):
    with pytest.raises(ValueError):
        ck.validate({**REPLY, "stands_on": {"floor": floor, "elsewhere": elsewhere, "note": ""}}, support="rests_on")


def test_an_answer_without_the_shares_is_asked_again(monkeypatch, tmp_path):
    cache = tmp_path / "class_prior.json"
    cache.write_text(json.dumps(ck.validate(REPLY)))
    asked = []
    monkeypatch.setattr(ck.claude_fallback, "claude_chat", lambda p, s, **k: asked.append(s) or json.dumps(REPLY))
    assert ck.class_size_prior("cup", cache=cache, support="rests_on")["stands_on"]["floor"] == 0.05
    assert ck.class_size_prior("cup", cache=cache, support="rests_on") and len(asked) == 1


def _assemble(tmp_path, monkeypatch, cp):
    monkeypatch.setattr(am, "OWNER_DIR", tmp_path / "none")
    return am.assemble(SK, FIX / "no_sources.tsv", tmp_path / "out", agent_id=99, class_prior=cp)


def test_the_card_says_what_it_stands_on(tmp_path, monkeypatch):
    m = tomllib.loads(_assemble(tmp_path, monkeypatch, ck.validate(REPLY, support="rests_on")).read_text())
    assert m["model"]["geometry"]["support"] == "rests_on" and "extent_m" not in m["model"]["geometry"] and "z_top_m" not in m["model"]["geometry"]
    r = m["model"]["rests_on"]
    assert r["on"] == ["table", "cabinet", "nightstand", "desk"]
    assert (r["floor_prior"], r["unmodelled_prior"], r["unmodelled_mean_m"], r["unmodelled_sd_m"]) == (0.05, 0.15, 0.8, 0.4)
    assert (r["own_height_mean_m"], r["own_height_sd_m"], r["room_area_prior_m2"]) == (0.4, 0.06, 20.0)
    assert "FLAG" in r["why"] and "mostly desks" in r["why"]
    assert (m["prior"]["height"]["mean_m"], m["prior"]["height"]["std_m"]) == (0.4, 0.06)
    assert m["prior"]["alignment"]["kind"] == "none" and m["prior"]["attachment"]["kind"] == "none"
    c = tomllib.loads((tmp_path / "out/etc/config.toml").read_text())["Model"]
    assert c["SupportContactSigmaM"] == 0.005 and c["RoomAxisStdDeg"] == 0.0
    assert c["WallFlushPrior"] == c["AI2WallPrecision"] == c["WallNoCrossPrecision"] == 0.0
    t = tomllib.loads((tmp_path / "out/etc/config.toml").read_text())["Tracker"]
    assert t["BirthMinSepM"] == 0.3   # two of them can stand side by side: the smaller side, not the toilet's half metre
    assert "Rests on" in (tmp_path / "out/REVIEW.md").read_text()


def test_without_class_knowledge_the_card_fails_and_names_what_is_missing(tmp_path, monkeypatch):
    with pytest.raises(am.AssembleError) as e:
        _assemble(tmp_path, monkeypatch, ck.validate(REPLY))
    assert e.value.quantity == "stands_on"


def test_the_box_keeps_the_support():
    b = ds.validate(cc.box_skeleton(sk()))
    assert b["model"]["support"] == "rests_on" and b["family"] == "on_furniture"


def test_a_resting_class_is_refused_before_any_search_and_the_reason_is_the_engine(tmp_path):
    """12-29: engine v2.8 cannot tell a table from a surface nobody models once the masks carry their error; until it can, no such concept."""
    calls = []
    stages = {"draft": lambda *a: (sk(), {"drafted_by": "fake"}), "sources": lambda *a: calls.append("sources")}
    r = cc.run_pipeline("crate", tmp_path, stages=stages)
    assert r["status"] == "failed" and r["stage"] == "support" and calls == []
    assert "stands on" in r["reason"] and "engine" in r["reason"]
