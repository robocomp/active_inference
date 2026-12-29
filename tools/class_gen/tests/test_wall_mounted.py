"""A class that hangs on a wall (mirror): spec 2026-12-27, amendment 12-28."""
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

SK = {"class": "mirror", "family": "wall_mounted", "mobility": "movable",
      "model": {"shape": "solid_box", "support": "hangs", "symmetry": "none", "opens": "none"},
      "attachment": {"kind": "wall_flush", "face": "back"}, "alignment_fold": 2, "clearance_face": "front",
      "parts": [{"name": "body", "x_f": "{centre}", "y_f": "{centre}", "w_f": "{mirror_w}/{mirror_w}", "h_f": "{mirror_d}/{mirror_d}",
                 "z0_f": "{zero}", "z1_f": "{full}"}],
      "measurements": [{"quantity": "mirror_w", "meaning": "width", "used_by": ["body"]},
                       {"quantity": "mirror_d", "meaning": "depth", "used_by": ["body"]}],
      "rationale": "one flat body on a wall"}
REPLY = {"width": {"mean": 0.7, "sd": 0.2, "min": 0.4, "max": 1.4}, "depth": {"mean": 0.03, "sd": 0.01, "min": 0.01, "max": 0.08},
         "height": {"mean": 0.8, "sd": 0.15, "min": 0.4, "max": 1.3}, "top": {"mean": 1.9, "sd": 0.1, "min": 1.6, "max": 2.2},
         "note": "framed", "p_against_wall": 0.97, "wall_note": "hung", "layers": {"width": 0.0, "depth": 0.01, "note": "frame"}}


def sk(**model):
    d = copy.deepcopy(SK)
    d["model"].update(model)
    return d


def test_hanging_and_wall_mounted_go_together():
    assert ds.validate(sk())["model"]["support"] == "hangs"
    for bad, field in ((dict(sk(), family="floor_furniture"), "model.support"), (sk(support="floor_anchored"), "model.support"),
                       (dict(sk(), attachment={"kind": "none", "face": "none"}), "attachment")):
        with pytest.raises(ds.SkeletonError) as e:
            ds.validate(bad)
        assert e.value.field == field


def test_the_drafting_prompt_offers_the_family():
    assert '"wall_mounted"' in ds.build_prompt("mirror", [])


def test_only_a_hanging_class_is_asked_for_its_top():
    assert "top" not in ck.schema()["required"] and "'top'" not in ck.prompt("bathtub")
    assert ck.prompt("bathtub") == ck.prompt("bathtub", support="floor_anchored")
    p = ck.prompt("mirror", support="hangs")
    assert "top" in ck.schema("hangs")["required"] and "'top'" in p and "own vertical size" in p and "from the floor or supporting surface" not in p


def test_the_top_must_clear_the_body():
    assert ck.validate(REPLY, support="hangs")["top"]["mean"] == 1.9
    with pytest.raises(ValueError):     # its underside would be under the floor
        ck.validate({**REPLY, "top": {"mean": 0.7, "sd": 0.1, "min": 0.5, "max": 0.9}}, support="hangs")
    with pytest.raises(KeyError):
        ck.validate({k: v for k, v in REPLY.items() if k != "top"}, support="hangs")
    assert "top" not in ck.validate(REPLY)


def test_an_answer_without_the_top_is_asked_again(monkeypatch, tmp_path):   # the draft can change its support between review rounds
    cache = tmp_path / "class_prior.json"
    cache.write_text(json.dumps(ck.validate(REPLY)))
    asked = []
    monkeypatch.setattr(ck.claude_fallback, "claude_chat", lambda p, s, **k: asked.append(s) or json.dumps(REPLY))
    assert ck.class_size_prior("mirror", cache=cache, support="hangs")["top"]["mean"] == 1.9
    assert ck.class_size_prior("mirror", cache=cache, support="hangs") and len(asked) == 1


def _assemble(tmp_path, monkeypatch, cp):
    monkeypatch.setattr(am, "OWNER_DIR", tmp_path / "none")
    tsv = tmp_path / "s.tsv"
    tsv.write_text("quantity\tvalue_m\tmaker\tproduct\turl\n")
    return am.assemble(SK, tsv, tmp_path / "out", agent_id=99, class_prior=cp)


def test_the_card_separates_the_top_from_the_own_height(tmp_path, monkeypatch):
    m = tomllib.loads(_assemble(tmp_path, monkeypatch, ck.validate(REPLY, support="hangs")).read_text())
    g = m["model"]["geometry"]
    assert (g["support"], g["z_top_m"], g["extent_m"], g["extent_std_m"]) == ("hangs", 1.9, 0.8, 0.15)
    assert (m["prior"]["height"]["mean_m"], m["prior"]["height"]["std_m"]) == (1.9, 0.1)
    assert 1.5 < m["prior"]["identity"]["height_min_m"] < 1.9 and m["prior"]["identity"]["height_soft_m"] == 0.1
    assert "FLAG: family hyperprior wall_mounted.permanence" in m["prior"]["permanence"]["source"]
    c = tomllib.loads((tmp_path / "out/etc/config.toml").read_text())
    assert c["Model"]["AI2PriorHeightM"] == 1.9 and c["Tracker"]["BirthHeightM"] == 1.9 and c["Tracker"]["SelectBandTopM"] > 1.9
    review = (tmp_path / "out/REVIEW.md").read_text()
    assert "| top |" in review and "own height is learned" in review and "constant" not in review


def test_without_class_knowledge_the_card_fails_and_names_the_top(tmp_path, monkeypatch):
    with pytest.raises(am.AssembleError) as e:
        _assemble(tmp_path, monkeypatch, {k: v for k, v in ck.validate(REPLY).items()})
    assert e.value.quantity == "top"


def test_the_box_keeps_the_support():
    b = ds.validate(cc.box_skeleton(sk()))
    assert b["model"]["support"] == "hangs" and b["family"] == "wall_mounted"
