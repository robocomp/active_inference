import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import draft_structure as ds  # noqa: E402

FX = Path(__file__).parent / "fixtures"
EX = [ds.MANIFEST_DIR / "chair.concept.toml"]


def ok():
    return json.loads((FX / "gemma_toilet_ok.json").read_text())


def test_accepts_recorded_toilet():
    sk, _ = ds.draft_structure("toilet", EX, chat=lambda p: (FX / "gemma_toilet_ok.json").read_text())
    assert sk["family"] == "floor_furniture"


def test_rejects_unknown_support():
    with pytest.raises(ds.SkeletonError) as e:
        ds.draft_structure("toilet", EX, chat=lambda p: (FX / "gemma_bad_support.json").read_text())
    assert e.value.field == "model.support"


def test_rejects_number_in_part():
    d = copy.deepcopy(ok())
    d["parts"][0]["w_f"] = 0.73
    with pytest.raises(ds.SkeletonError) as e:
        ds.draft_structure("toilet", EX, chat=lambda p: json.dumps(d))
    assert e.value.field == "parts[0].w_f"


def test_rejects_non_json():
    with pytest.raises(ds.SkeletonError):
        ds.draft_structure("toilet", EX, chat=lambda p: "Sure! Here is...")


def test_rejects_digit_literal_in_placeholder():
    d = copy.deepcopy(ok())
    d["parts"][0]["w_f"] = "{bowl_w}/2"
    with pytest.raises(ds.SkeletonError):
        ds.validate(d)


def test_prompt_masks_numbers_and_has_schema():
    p = ds.build_prompt("toilet", EX)
    assert "0.782" not in p and "alignment_fold" in p


def test_prompt_states_field_meanings():
    p = ds.build_prompt("toilet", EX)
    for frag in ("h_f = part DEPTH", "+y points toward the\n    BACK face", "NEGATIVE y_f", "z0_f, z1_f = the part's bottom and top",
                 '"c2v" = no front and no labelled sides', "family follows SUPPORT"):
        assert frag in p, frag


def test_repairs_after_rejection_then_accepts():
    replies = iter(["Sure! Here is...", (FX / "gemma_toilet_ok.json").read_text()])
    seen = []
    def chat(p):
        seen.append(p)
        return next(replies)
    assert ds.draft_structure("toilet", EX, chat=chat)[0]["class"] == "toilet"
    assert "rejected" in seen[1]


def test_gives_up_after_max_repairs():
    n = []
    with pytest.raises(ds.SkeletonError):
        ds.draft_structure("toilet", EX, chat=lambda p: n.append(1) or "nope")
    assert len(n) == 1 + ds.MAX_REPAIRS


def _bad(mutate, field):
    d = copy.deepcopy(ok())
    mutate(d)
    with pytest.raises(ds.SkeletonError) as e:
        ds.validate(d)
    assert e.value.field == field, e.value


def test_reserved_tokens_table():
    assert ds.RESERVED == {"zero": 0.0, "full": 1.0, "centre": 0.0, "half": 0.5}


def test_reserved_token_not_allowed_as_measurement():
    _bad(lambda d: d["measurements"].append({"quantity": "full", "meaning": "x", "used_by": ["bowl"]}),
         "measurements[5].quantity")


def test_undeclared_placeholder_rejected():
    _bad(lambda d: d["parts"][0].update(z1_f="{nowhere}"), "parts[0].z1_f")


def test_unused_measurement_rejected():
    _bad(lambda d: d["measurements"].append({"quantity": "spare", "meaning": "x", "used_by": ["bowl"]}),
         "measurements[5].quantity")


def test_standalone_quantity_must_be_ratio_named():
    _bad(lambda d: d["parts"][0].update(z1_f="{bowl_top}"), "parts[0].z1_f")  # undeclared first
    def m(d):
        d["parts"][0]["z1_f"] = "{depth}"
    _bad(m, "parts[0].z1_f")


def test_division_operand_must_not_be_ratio_named():
    def m(d):
        d["measurements"][2]["quantity"] = "tank_d_ratio"
        for p in d["parts"]:
            for k in ("y_f", "h_f"):
                p[k] = p[k].replace("tank_d", "tank_d_ratio")
    with pytest.raises(ds.SkeletonError):
        d = copy.deepcopy(ok()); m(d); ds.validate(d)


def test_digits_forbidden_in_identifiers_but_allowed_in_free_text():
    _bad(lambda d: d["measurements"][0].update(quantity="bowl_w2"), "measurements[0].quantity")
    d = copy.deepcopy(ok())
    d["rationale"] = "about 2 pieces"
    d["measurements"][0]["meaning"] = "width, 0.4 m typical"
    ds.validate(d)


def test_duplicates_rejected():
    _bad(lambda d: d["parts"][1].update(name="bowl"), "parts[1].name")
    _bad(lambda d: d["measurements"][1].update(quantity="bowl_w"), "measurements[1].quantity")


def test_used_by_must_name_real_parts():
    _bad(lambda d: d["measurements"][0].update(used_by=["ghost"]), "measurements[0].used_by")


def test_attachment_kind_face_consistent():
    _bad(lambda d: d["attachment"].update(face="none"), "attachment")


def test_num_ctx_from_llm_section():
    # the value is the language agent's (it changed on main 12-12: 262144 -> 65536); the test pins WHERE it is read from
    import tomllib
    assert ds._find_num_ctx() == int(tomllib.loads(ds.CONFIG.read_text())["LLM"]["num_ctx"]) > 0


def test_default_examples_exclude_own_manifest(monkeypatch):
    seen = []
    ds.draft_structure("toilet", None, chat=lambda p: seen.append(p) or (FX / "gemma_toilet_ok.json").read_text())
    assert "### toilet.concept.toml" not in seen[0] and "### chair.concept.toml" in seen[0]


def test_recorded_smoke_validates():
    ds.validate(json.loads((FX / "gemma_toilet_recorded.json").read_text()))


def _fake_run(pids, age):
    def run(cmd, **kw):
        class R: pass
        r = R()
        r.stdout = "\n".join(pids) if cmd[0] == "pgrep" else f"{age}\n"
        return r
    return run


def test_wait_young_retina_sleeps_then_proceeds():
    ages = iter([10, 70])
    def run(cmd, **kw):
        class R: pass
        r = R()
        r.stdout = "123\n" if cmd[0] == "pgrep" else f"{next(ages)}\n"
        return r
    slept = []
    ds.wait_for_retina(run=run, sleep=slept.append)
    assert slept == [51]


def test_wait_old_retina_proceeds():
    slept = []
    ds.wait_for_retina(run=_fake_run(["123"], 500), sleep=slept.append)
    assert slept == []


def test_wait_no_retina_proceeds():
    slept = []
    ds.wait_for_retina(run=_fake_run([], 0), sleep=slept.append)
    assert slept == []


def test_draft_waits_before_calling_gemma(monkeypatch):
    order = []
    monkeypatch.setattr(ds, "ollama_chat", lambda p: order.append("chat") or (FX / "gemma_toilet_ok.json").read_text())
    ds.draft_structure("toilet", EX, wait=lambda: order.append("wait"))
    assert order == ["wait", "chat"]


def test_rejects_extra_key_top_level_and_in_part():
    d = copy.deepcopy(ok())
    d["bonus"] = 1
    with pytest.raises(ds.SkeletonError, match="bonus") as e:
        ds.draft_structure("toilet", EX, chat=lambda p: json.dumps(d))
    assert e.value.field == "bonus"
    d = copy.deepcopy(ok())
    d["parts"][0]["colour"] = "red"
    with pytest.raises(ds.SkeletonError, match="colour") as e:
        ds.draft_structure("toilet", EX, chat=lambda p: json.dumps(d))
    assert e.value.field == "parts[0].colour"


def test_unary_minus_validates_and_evaluates():
    import assemble_manifest as am
    d = copy.deepcopy(ok())
    d["parts"][0]["y_f"] = "-{half}*{tank_d}/{depth}"
    d["measurements"] += [{"quantity": "tank_d", "meaning": "m", "used_by": [d["parts"][0]["name"]]}] \
        if not any(m["quantity"] == "tank_d" for m in d["measurements"]) else []
    d["measurements"] = [m for m in d["measurements"]]
    if not any(m["quantity"] == "depth" for m in d["measurements"]):
        d["measurements"].append({"quantity": "depth", "meaning": "m", "used_by": [d["parts"][0]["name"]]})
    ds.validate(d)
    assert am.evaluate("-{half}*{tank_d}/{depth}", {"half": 0.5, "tank_d": 0.3, "depth": 0.7}) == pytest.approx(-0.5 * 0.3 / 0.7)
    assert ds._EXPR.match("({a}-(-{b}))*-({c})")


@pytest.mark.parametrize("bad", ["-3", "--{x}", "{x}*3", "-", "- -{x}", "{x}-"])
def test_unary_minus_does_not_open_numerals(bad):
    assert not ds._EXPR.match(bad)


@pytest.mark.parametrize("bad", ["({bowl_w}", "{bowl_w})"])
def test_unbalanced_parentheses_rejected_by_validate(bad):
    d = copy.deepcopy(ok())
    d["parts"][0]["w_f"] = bad
    with pytest.raises(ds.SkeletonError, match="well-formed") as e:
        ds.validate(d)
    assert e.value.field == "parts[0].w_f"


def _c2v():
    return json.loads((FX / "planter_c2v_ok.json").read_text())


def test_c2v_fixture_validates():
    ds.validate(_c2v())


def test_symmetry_enum_is_the_engines():
    sk = _c2v(); sk["model"]["symmetry"] = "4fold"
    with pytest.raises(ds.SkeletonError):
        ds.validate(sk)


@pytest.mark.parametrize("mutate,field", [
    (lambda s: s["parts"][0].update(y_f="{half}*({full}-{pot_d}/{footprint})"), "model.symmetry"),   # back-anchored: not invariant
    (lambda s: s["parts"][0].update(h_f="{pot_d}/{footprint}*{pot_h_over_h}"), "model.symmetry"),      # w_f != h_f
    (lambda s: s["parts"][1].update(h_f="{pot_d}/{footprint}"), "model.symmetry"),                      # foliage w_f != h_f: no swapped image
    (lambda s: s.update(alignment_fold=2), "alignment_fold"),
    (lambda s: s.update(clearance_face="front"), "clearance_face"),
    (lambda s: s["attachment"].update(kind="wall_flush", face="back"), "attachment"),
])
def test_c2v_rejections_reach_the_repair_loop(mutate, field):
    sk = _c2v(); mutate(sk)
    with pytest.raises(ds.SkeletonError) as e:
        ds.validate(sk)
    assert e.value.field == field


def test_blind_prompt_feeds_no_manifest():
    """--no-examples (card bench 12-17): the generator is BLIND to the hand manifests; the prompt carries the schema only."""
    p = ds.build_prompt("chair", [])
    assert ".concept.toml" not in p and "[prior." not in p and "[[shape.part]]" not in p
    assert '"alignment_fold"' in p   # the schema is still there
    assert "Existing manifests" not in p   # no dangling header over an empty example list


def test_main_no_examples_and_raw_log(monkeypatch, tmp_path):
    """The CLI's --no-examples drafts with an empty example list; --raw-log keeps every prompt and raw reply (JSONL)."""
    seen = []
    monkeypatch.setattr(ds, "ollama_chat", lambda p: seen.append(p) or (FX / "gemma_toilet_ok.json").read_text())
    monkeypatch.setattr(ds, "wait_for_retina", lambda: None)
    out, raw = tmp_path / "toilet.json", tmp_path / "raw.jsonl"
    assert ds.main(["toilet", "--out", str(out), "--no-examples", "--raw-log", str(raw)]) == 0
    assert ".concept.toml" not in seen[0]
    recs = [json.loads(l) for l in raw.read_text().splitlines()]
    assert len(recs) == 1 and recs[0]["prompt"] == seen[0] and recs[0]["reply"] == (FX / "gemma_toilet_ok.json").read_text()
    assert recs[0]["model"] == ds.MODEL and recs[0]["attempt"] == 1
    assert json.loads(out.read_text())["class"] == "toilet"


@pytest.mark.parametrize("support", ["leg_supported", "counter_top", "resolved", "hangs"])
def test_support_the_engine_cannot_load_is_rejected(support):
    """Card bench 12-17: the blind chair draft chose leg_supported, which the schema allows but countable_config.cpp refuses at load
    ("countable_concept models floor_anchored, hangs and rests_on only"); counter_top is retired (OF1); hangs needs an extent below H
    and rests_on a [model.rests_on] block, neither of which assemble_manifest writes. The validator says so, so the repair loop sees it."""
    d = copy.deepcopy(ok())
    d["model"]["support"] = support
    with pytest.raises(ds.SkeletonError) as e:
        ds.validate(d)
    assert e.value.field == "model.support" and "floor_anchored" in e.value.reason


def test_unloadable_support_reaches_the_repair_loop():
    bad = copy.deepcopy(ok())
    bad["model"]["support"] = "leg_supported"
    replies = iter([json.dumps(bad), json.dumps(ok())])
    seen = []
    sk, _ = ds.draft_structure("toilet", [], chat=lambda p: seen.append(p) or next(replies))
    assert sk["model"]["support"] == "floor_anchored" and "model.support" in seen[1]


def test_prompt_carries_context_text():
    p = ds.build_prompt("sofa", [], context="a three-seat sofa\nReviewer objection (structure): no armrests")
    assert "a three-seat sofa" in p and "no armrests" in p
    assert "Context about this object" not in ds.build_prompt("sofa", [])


def test_claude_fallback_never_sees_the_description_but_sees_objections():
    secret = "SECRET-VLM-DESCRIPTION a tall thing with a lid"
    got = []

    def gemma(p):
        return "not json"

    def claude(prompt, schema):
        got.append(prompt); return json.dumps(ok())
    sk, prov = ds.draft_structure("toilet", [], chat=gemma, fallback=claude, context=secret,
                                  objections=["no armrests please"])
    assert prov["drafted_by"] == "claude-opus-5-5"
    assert len(got) == 1 and secret not in got[0] and "no armrests please" in got[0]
    # and Gemma did get both
    seen = []
    replies = iter([json.dumps(ok())])
    ds.draft_structure("toilet", [], chat=lambda p: seen.append(p) or next(replies), context=secret, objections=["no armrests please"])
    assert secret in seen[0] and "no armrests please" in seen[0]


def test_ollama_url_and_model_reach_ollama_chat(monkeypatch):
    bodies = []

    class R:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self): return json.dumps({"message": {"content": "x"}}).encode()

    def fake_open(req, timeout):
        bodies.append((req.full_url, json.loads(req.data)["model"])); return R()
    monkeypatch.setattr(ds.urllib.request, "urlopen", fake_open)
    monkeypatch.setattr(ds, "_find_num_ctx", lambda: 1)
    monkeypatch.setattr(ds, "wait_for_retina", lambda: None)
    with pytest.raises(ds.SkeletonError):
        ds.draft_structure("toilet", [], ollama_url="http://h:9", model="m9")
    assert bodies and all(b == ("http://h:9/api/chat", "m9") for b in bodies)


def test_a_draft_must_say_whether_the_object_is_built_in():
    d = json.loads((Path(__file__).parent / "fixtures/gemma_toilet_ok.json").read_text())
    d.pop("mobility", None)
    with pytest.raises(ds.SkeletonError, match="mobility"):
        ds.validate(d)
    assert ds.validate(dict(d, mobility="built_in"))["mobility"] == "built_in"
    assert "mobility" in ds.build_prompt("bathtub", [])
