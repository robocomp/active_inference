import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import assemble_manifest as am  # noqa: E402

FIX = Path(__file__).parent / "fixtures"
SK = FIX / "gemma_toilet_ok.json"
# toilet_pr1c.tsv (the 7 lid heights) plus SYNTHETIC rows for the skeleton's other quantities (not measurements)
TSV = FIX / "toilet_roundtrip.tsv"


def _qmean(q):
    v = [float(l.split("\t")[1]) for l in TSV.read_text().splitlines()[1:] if l.split("\t")[0] == q]
    return sum(v) / len(v)


def test_toilet_roundtrip(tmp_path):
    manifest = am.assemble(SK, TSV, tmp_path, agent_id=99)
    m = tomllib.loads(manifest.read_text(encoding="utf-8"))
    assert round(m["prior"]["height"]["mean_m"], 4) == 0.7824
    assert round(m["prior"]["height"]["std_m"], 4) == 0.0348
    assert round(m["model"]["geometry"]["z_top_m"], 4) == 0.7824
    assert m["concept"]["agent_id"] == 99 and m["concept"]["subtype"] == "toilet"
    bowl, tank = m["shape"]["part"]
    assert tank["y_f"] == pytest.approx(0.5 * (1 - _qmean("tank_d") / _qmean("depth")), rel=1e-6)
    assert bowl["h_f"] == 1.0 and bowl["x_f"] == 0.0 and bowl["z0_f"] == 0.0
    # I1: the footprint IS the quantities the parts divide by (tank_w, depth), so the two cannot disagree
    fp = m["prior"]["footprint"]
    assert fp["mean_m"] == pytest.approx(_qmean("tank_w")) and fp["depth_mean_m"] == pytest.approx(_qmean("depth"))
    assert bowl["w_f"] == pytest.approx(_qmean("bowl_w") / fp["mean_m"])
    assert "skeleton quantity tank_w" in fp["why"] and "FLAG" not in fp["why"]
    assert "FLAG: family hyperprior built_in.permanence" in m["prior"]["permanence"]["source"]
    # I3: identity height from the class's own H prior (lower predictive bound at 0.999), not the toilet's 0.50 / 0.08
    idn = m["prior"]["identity"]
    assert idn["height_min_m"] == pytest.approx(0.645, abs=1e-3)   # log-space bound; the linear form gave 0.6345 (-0.0105 m, -1.6 %) and idn["height_soft_m"] == pytest.approx(0.0348, abs=1e-4)
    assert not (tmp_path / "etc" / "countable.toml").exists()
    cfg = (tmp_path / "etc" / "config.toml").read_text(encoding="utf-8")
    c = tomllib.loads(cfg)
    assert c["Agent"]["id"] == 99 and c["Agent"]["name"] == "toilet_concept"
    assert c["Owns"]["nodes"] == ["toilet_concept 99", "toilet_*"]
    assert c["Concept"]["Class"] == "toilet"
    assert c["Model"]["AI2PriorFootprintM"] == pytest.approx(fp["mean_m"]) and c["Tracker"]["BirthHeightM"] == pytest.approx(0.7824, abs=1e-4)
    lines = cfg.splitlines()
    for key in ("SizeScale", "AI2WallReachM"):
        k = next(i for i, l in enumerate(lines) if l.startswith(key + " "))
        assert lines[k - 1].startswith("# COPIED FROM TOILET"), key
    k = next(i for i, l in enumerate(lines) if l.startswith("AI2PriorHeightM"))
    assert lines[k - 1].startswith("# FROM MANIFEST")
    k = next(i for i, l in enumerate(lines) if l.startswith("WallFlushPrior "))   # 12-20: tied to [prior.attachment].class_prior
    assert lines[k - 1].startswith("# FROM MANIFEST")
    assert json.loads((tmp_path / "numbers.json").read_text())["H"]["n"] == 7
    assert "| H | 7 |" in (tmp_path / "REVIEW.md").read_text()


def test_point_decimals_under_es_ES(tmp_path):
    """A subprocess that really switches the C locale to es_ES: float formatting and parsing stay point-decimal."""
    code = (f"import locale,sys; locale.setlocale(locale.LC_ALL,'es_ES.UTF-8'); sys.path.insert(0,{str(am.HERE)!r}); "
            f"import assemble_manifest as am; p=am.assemble({str(SK)!r},{str(TSV)!r},{str(tmp_path)!r},agent_id=99); "
            f"t=open(p).read(); import re; "
            f"assert not re.search(r'= -?[0-9]+,[0-9]', t); assert 'mean_m = 0.7824' in t; print('ok')")
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    if "unsupported locale" in r.stderr:
        pytest.skip("es_ES.UTF-8 not installed")
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr


def test_unsourced_part_quantity_gets_the_uninformative_prior(tmp_path):
    """Owner 12-19: a part quantity no source covers (bowl_w) no longer fails the card; it takes the uninformative part prior
    (a length: uniform over (0, the family's largest envelope bound)), flagged in REVIEW.md like every hyperprior."""
    only_h = tmp_path / "h.tsv"
    only_h.write_text((FIX / "toilet_pr1c.tsv").read_text())
    nums = am.resolve_numbers(json.loads(Path(SK).read_text()), only_h, [])
    assert nums["bowl_w"]["from"] == "hyperprior" and "uninformative part length" in nums["bowl_w"]["hyperprior_source"]
    assert nums["bowl_w"]["band_bottom_999"] == 0.0
    am.assemble(SK, only_h, tmp_path / "out", agent_id=99)
    row = next(l for l in (tmp_path / "out" / "REVIEW.md").read_text(encoding="utf-8").splitlines() if l.startswith("| bowl_w |"))
    assert "**FLAG: family hyperprior**" in row


def test_uninformative_ratio_prior_is_uniform_on_the_unit_interval():
    d = am.predictive.prior_for("floor_furniture", "seat_top_over_h")
    assert (d["band_bottom_999"], d["band_top_999"], d["mean"]) == (0.0, 1.0, 0.5)


def test_conflicting_denominators_raise(tmp_path):
    sk = json.loads(SK.read_text())
    sk["parts"][1]["w_f"] = "{bowl_w}/{tank_d}"   # a second denominator in a w_f field
    with pytest.raises(am.AssembleError) as e:
        am.assemble(sk, TSV, tmp_path, agent_id=99)
    assert e.value.quantity == "envelope w"


def test_c2v_fixture_assembles_with_shape_symmetry(tmp_path):
    m = tomllib.loads(am.assemble(FIX / "planter_c2v_ok.json", FIX / "planter_c2v.tsv", tmp_path, agent_id=99).read_text(encoding="utf-8"))
    assert m["shape"]["symmetry"] == "c2v" and m["model"]["symmetry"] == "c2v"
    cfg = (tmp_path / "etc" / "config.toml").read_text()
    assert re.search(r"^WallFlushPrior = 0\.0$", cfg, re.M) and re.search(r"^AI2WallPrecision = 0\.0$", cfg, re.M)


def test_hyperprior_height_has_band_top_and_lower_bound(tmp_path):
    h = am.predictive._hyperprior("floor_furniture", "H")
    assert h["band_top_999"] == pytest.approx(2.21)
    h.update({"from": "hyperprior"})
    assert am.height_lower_bound(h) == pytest.approx(0.61, abs=1e-6)  # the uniform's lo_m
    # a hyperprior H missing its band top raises AssembleError, not TypeError
    sk = json.loads(SK.read_text())
    orig = am.predictive._hyperprior
    am.predictive._hyperprior = lambda f, q: {**orig(f, q), "band_top_999": None}
    try:
        nh = tmp_path / "nh.tsv"
        nh.write_text("".join(l for l in TSV.read_text().splitlines(True) if not l.startswith("H\t")))
        with pytest.raises(am.AssembleError) as e:
            am.assemble(sk, nh, tmp_path / "o", agent_id=99)
        assert e.value.quantity == "H"
    finally:
        am.predictive._hyperprior = orig


def test_evaluator_refuses_calls():
    with pytest.raises(ValueError):
        am.evaluate("{full}**2", {"full": 1.0})
    with pytest.raises(ValueError):
        am.evaluate("__import__('os')", {})


def test_next_free_agent_id_is_above_the_registry():
    ids = {int(x) for l in (am.REPO / "CONCEPT_AGENT_RECIPE.md").read_text().split("Agent-ID registry")[1].split("### ★ Node type")[0].splitlines()
           if l.startswith("|") for x in re.findall(r"\|\s*(\d+)\s*(?=\|)", l)}
    for cfg in am.REPO.glob("*/etc/*.toml"):
        m = re.search(r"^\s*id\s*=\s*(\d+)", cfg.read_text(errors="replace"), re.M)
        if m:
            ids.add(int(m.group(1)))
    got = am.next_free_agent_id()
    assert got not in ids and got == max(ids) + 1


def test_slug_names_the_directory_files_and_nodes(tmp_path):
    sk = json.loads(SK.read_text()); sk["class"] = "Toilet Seat"
    assert am.slug("Toilet Seat") == "toilet_seat"
    mf = am.assemble(sk, TSV, tmp_path, agent_id=99)
    assert mf.name == "toilet_seat.concept.toml"
    m = tomllib.loads(mf.read_text(encoding="utf-8"))
    assert m["concept"]["name"] == "toilet_seat" and m["concept"]["subtype"] == "toilet_seat"
    cfg = (tmp_path / "etc" / "config.toml").read_text()
    assert 'name = "toilet_seat_concept"' in cfg and '"toilet_seat_*"' in cfg and 'Class = "toilet_seat"' in cfg
    assert 'name = "toilet seat' not in cfg and 'Class = "Toilet Seat"' not in cfg and 'seat_concept' in cfg


def test_class_key_is_the_slug_and_label_is_the_display_name(tmp_path):
    """Concept.Class names files/nodes/subtype (slug); Concept.Label is the exact retina mask label the agent claims."""
    sk = json.loads(SK.read_text()); sk["class"] = "Toilet Seat"
    am.assemble(sk, TSV, tmp_path, agent_id=99)
    cfg = (tmp_path / "etc" / "config.toml").read_text()
    assert re.search(r'^Class = "toilet_seat"', cfg, re.M) and re.search(r'^Label = "Toilet Seat"', cfg, re.M)
    assert re.search(r'^name = "toilet_seat_concept"', cfg, re.M)
    m = tomllib.loads((tmp_path / "toilet_seat.concept.toml").read_text(encoding="utf-8"))
    assert m["sensing"]["primary"] == "zed.masks:Toilet Seat"


def test_header_names_the_real_provenance_and_numbers_record_the_refusal(tmp_path):
    prov = {"drafted_by": "claude-opus-5-5", "gemma_attempts": 3}
    mf = am.assemble(SK, TSV, tmp_path / "a", agent_id=99, provenance=prov)
    head = mf.read_text(encoding="utf-8").splitlines()[0:4]
    assert any("claude-opus-5-5" in l for l in head) and not any("rationale (Gemma)" in l for l in head)
    assert json.loads((tmp_path / "a" / "numbers.json").read_text())["webots_refusal"] == "not run"
    am.assemble(SK, TSV, tmp_path / "b", agent_id=99, proto_dims=[0.04, 1.3])
    assert json.loads((tmp_path / "b" / "numbers.json").read_text())["webots_refusal"] == {"proto_dims_m": [0.04, 1.3]}


def test_owner_override_wins_over_the_tsv_and_has_positive_bounds(tmp_path):
    od = tmp_path / "owner"; od.mkdir()
    (od / "toilet.toml").write_text('[H]\nmean_m = 1.0\nsd_m = 0.3\nsource = "owner ruling test"\n')
    mf = am.assemble(SK, TSV, tmp_path / "o", agent_id=99, owner_dir=od)
    m = tomllib.loads(mf.read_text(encoding="utf-8"))
    assert m["prior"]["height"]["mean_m"] == 1.0 and m["prior"]["height"]["std_m"] == 0.3   # not the TSV's 0.7824 / 0.0348
    assert m["prior"]["height"]["band_top_m"] == pytest.approx(2.37, abs=0.02)
    assert m["prior"]["identity"]["height_min_m"] == pytest.approx(0.387, abs=0.005) and m["prior"]["identity"]["height_min_m"] > 0
    assert "OWNER-SET, not derived" in m["prior"]["height"]["why"] and "OWNER-SET (not derived): H" in mf.read_text(encoding="utf-8")
    assert "OWNER-SET" in (tmp_path / "o" / "REVIEW.md").read_text(encoding="utf-8")
    nums = json.loads((tmp_path / "o" / "numbers.json").read_text())
    assert nums["H"]["from"] == "owner" and nums["H"]["source_derived"]["n"] == 7   # the TSV rows stay as evidence


def _owner(tmp_path, body):
    od = tmp_path / "owner"; od.mkdir()
    (od / "toilet.toml").write_text(body)
    return od


def test_owner_override_unknown_key_raises(tmp_path):
    od = _owner(tmp_path, '[nonsense]\nmean_m = 1.0\nsd_m = 0.3\nsource = "t"\n')
    with pytest.raises(am.AssembleError, match="nonsense"):
        am.assemble(SK, TSV, tmp_path / "o", agent_id=99, owner_dir=od)


def _ratio_name():
    sk = SK if isinstance(SK, dict) else json.loads(Path(SK).read_text())
    return next(m["quantity"] for m in sk["measurements"] if am.predictive._is_ratio(m["quantity"]))


def test_owner_ratio_override_round_trip_and_bounds(tmp_path):
    r = _ratio_name()
    od = _owner(tmp_path, f'[{r}]\nmean = 0.05\nsd = 0.03\nsource = "t"\n')
    am.assemble(SK, TSV, tmp_path / "o", agent_id=99, owner_dir=od)
    d = json.loads((tmp_path / "o" / "numbers.json").read_text())[r]
    assert d["from"] == "owner" and d["mean"] == 0.05 and d["sd"] == 0.03
    m, s = am.predictive.logit_normal_moments(d["logit_mu"], d["logit_sigma"])
    assert abs(m - 0.05) < 1e-9 and abs(s - 0.03) < 1e-9
    assert 0.0 < d["band_bottom_999"] < 0.05 < d["band_top_999"] < 1.0
    assert "OWNER-SET" in (tmp_path / "o" / "REVIEW.md").read_text(encoding="utf-8")


def test_owner_ratio_override_metre_keys_warn(tmp_path, capsys):
    r = _ratio_name()
    od = _owner(tmp_path, f'[{r}]\nmean_m = 0.3\nsd_m = 0.1\nsource = "t"\n')
    am.assemble(SK, TSV, tmp_path / "o", agent_id=99, owner_dir=od)
    assert "WARNING" in capsys.readouterr().out


@pytest.mark.parametrize("mean,sd", [(0.05, 0.3), (0.5, 0.5), (1.2, 0.1), (0.0, 0.1), (0.3, -0.1)])
def test_owner_ratio_override_infeasible_raises(tmp_path, mean, sd):
    od = _owner(tmp_path, f'[{_ratio_name()}]\nmean = {mean}\nsd = {sd}\nsource = "t"\n')
    with pytest.raises(am.AssembleError):
        am.assemble(SK, TSV, tmp_path / "o", agent_id=99, owner_dir=od)


def test_owner_override_prints_one_line(tmp_path, capsys):
    od = _owner(tmp_path, '[H]\nmean_m = 1.0\nsd_m = 0.3\nsource = "owner ruling test"\n')
    am.assemble(SK, TSV, tmp_path / "o", agent_id=99, owner_dir=od)
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("[owner override]")]
    assert len(lines) == 1 and "H" in lines[0] and "owner ruling test" in lines[0]


def test_manifest_line_one_follows_the_provenance(tmp_path):
    mf = am.assemble(SK, TSV, tmp_path / "o", agent_id=99, provenance={"drafted_by": "claude-opus-5-5", "gemma_attempts": 3})
    first = mf.read_text(encoding="utf-8").splitlines()[0]
    assert "from a Gemma skeleton" not in first and "claude-opus-5-5" in first


def test_custom_envelope_names_fall_back_to_the_family_envelope_key(tmp_path, monkeypatch):
    """A skeleton that names its own envelope (bathtub_width / bathtub_depth) and has NO sources: the hyperprior is looked up
    under the family key w / d / H, and the numbers are flagged as hyperpriors."""
    monkeypatch.setattr(am, "OWNER_DIR", tmp_path / "no_owner_sizes")   # the bathtub's height is owner-set since 12-28
    sk = {"class": "bathtub", "family": "floor_furniture", "mobility": "movable",
          "model": {"shape": "solid_box", "support": "floor_anchored", "symmetry": "none", "opens": "front"},
          "attachment": {"kind": "none", "face": "none"}, "alignment_fold": 2, "clearance_face": "front",
          "parts": [{"name": "basin", "x_f": "{centre}", "y_f": "{centre}", "w_f": "{full}/{bathtub_width}",
                     "h_f": "{full}/{bathtub_depth}", "z0_f": "{zero}", "z1_f": "{full}"}],
          "measurements": [{"quantity": "bathtub_width", "meaning": "total width", "used_by": ["basin"]},
                           {"quantity": "bathtub_depth", "meaning": "total depth", "used_by": ["basin"]}],
          "rationale": "test"}
    assert am.envelope_names(sk) == {"H": "H", "w": "bathtub_width", "d": "bathtub_depth"}
    empty = tmp_path / "empty.tsv"
    empty.write_text("quantity\tvalue_m\tmaker\tproduct\turl\tnote\n")
    nums = am.resolve_numbers(sk, empty, [])
    for q, key in (("bathtub_width", "w"), ("bathtub_depth", "d"), ("H", "H")):
        want = am.predictive._hyperprior("floor_furniture", key)
        assert nums[q]["from"] == "hyperprior" and nums[q]["mean"] == pytest.approx(want["mean"])
    out = tmp_path / "out"
    am.assemble(sk, empty, out, agent_id=99)
    review = (out / "REVIEW.md").read_text(encoding="utf-8")
    for q in ("bathtub_width", "bathtub_depth", "H"):
        row = next(l for l in review.splitlines() if l.startswith(f"| {q} |"))
        assert "**FLAG: family hyperprior**" in row


def test_custom_envelope_names_with_too_few_sources_fall_back_to_the_family_key(tmp_path):
    """Live 12-19 (sofa): ONE verified row per envelope quantity (< N_MIN) went through predictive.numbers_for, whose hyperprior
    lookup used the skeleton's own name ("sofa_width") and raised. The short-of-N_MIN path must use the family key too."""
    sk = {"class": "sofa", "family": "floor_furniture", "mobility": "movable",
          "model": {"shape": "solid_box", "support": "floor_anchored", "symmetry": "none", "opens": "front"},
          "attachment": {"kind": "none", "face": "none"}, "alignment_fold": 2, "clearance_face": "front",
          "parts": [{"name": "seat", "x_f": "{centre}", "y_f": "{centre}", "w_f": "{full}/{sofa_width}",
                     "h_f": "{full}/{sofa_depth}", "z0_f": "{zero}", "z1_f": "{full}"}],
          "measurements": [{"quantity": "sofa_width", "meaning": "total width", "used_by": ["seat"]},
                           {"quantity": "sofa_depth", "meaning": "total depth", "used_by": ["seat"]}],
          "rationale": "test"}
    one = tmp_path / "one.tsv"
    one.write_text("quantity\tvalue_m\tmaker\tproduct\turl\tnote\n"
                   "sofa_width\t2.36\tItemFits\tSofa\thttps://example.com/a\tq\n"
                   "sofa_depth\t1.02\tItemFits\tSofa\thttps://example.com/a\tq\n"
                   "H\t1.11\tItemFits\tSofa\thttps://example.com/a\tq\n")
    nums = am.resolve_numbers(sk, one, [])
    for q, key in (("sofa_width", "w"), ("sofa_depth", "d"), ("H", "H")):
        want = am.predictive._hyperprior("floor_furniture", key)
        assert nums[q]["from"] == "hyperprior" and nums[q]["mean"] == pytest.approx(want["mean"])
        assert len(nums[q]["cited"]) == 1   # the verified row is still cited
    am.assemble(sk, one, tmp_path / "out", agent_id=99)


def test_drafted_by_names_the_model_that_drafted():
    assert am._drafted_by({"drafted_by": "claude-opus-5-5"}) == "claude-opus-5-5"          # --llm claude: no Gemma at all
    assert am._drafted_by(None) == "gemma4:26b"
    assert "fallback after 3 Gemma attempts" in am._drafted_by({"drafted_by": "claude-opus-5-5", "gemma_attempts": 3})


def test_class_prior_reaches_the_card_and_review(tmp_path):
    import class_knowledge
    sk = json.loads(Path(SK).read_text())
    empty = tmp_path / "empty.tsv"
    empty.write_text("quantity\tvalue_m\tmaker\tproduct\turl\tnote\n")
    cp = class_knowledge.validate({"width": {"mean": 1.65, "sd": 0.12, "min": 1.3, "max": 2.0},
                                   "depth": {"mean": 0.9, "sd": 0.07, "min": 0.7, "max": 1.1},
                                   "height": {"mean": 0.83, "sd": 0.07, "min": 0.65, "max": 1.0}, "note": "n",
                                   "p_against_wall": 0.6, "wall_note": "often free-standing"})
    out = tmp_path / "out"
    am.assemble(sk, empty, out, agent_id=99, class_prior=cp)
    nums = json.loads((out / "numbers.json").read_text())
    assert nums["H"]["from"] == "class_knowledge" and nums["H"]["mean"] == 0.83
    review = (out / "REVIEW.md").read_text(encoding="utf-8")
    row = next(l for l in review.splitlines() if l.startswith("| H |"))
    assert "**FLAG: class prior from model knowledge**" in row
    assert "class prior from model knowledge" in (out / f"{sk['class']}.concept.toml").read_text()


def test_class_knowledge_rejects_an_inverted_range():
    import class_knowledge
    bad = {"width": {"mean": 1.0, "sd": 0.1, "min": 1.2, "max": 2.0},
           "depth": {"mean": 0.9, "sd": 0.07, "min": 0.7, "max": 1.1},
           "height": {"mean": 0.83, "sd": 0.07, "min": 0.65, "max": 1.0}, "note": "", "p_against_wall": 0.5, "wall_note": ""}
    with pytest.raises(ValueError):
        class_knowledge.validate(bad)


def test_wall_prior_from_the_class_reaches_card_and_config(tmp_path):
    """Live 12-19 review: P(against a wall) 0.95 copied from toilet is too high for a sofa. The class's own value is used, in both
    the manifest and the config's WallFlushPrior (which must agree)."""
    import class_knowledge
    sk = json.loads(Path(SK).read_text())
    assert sk["attachment"]["kind"] == "wall_flush"
    empty = tmp_path / "empty.tsv"
    empty.write_text("quantity\tvalue_m\tmaker\tproduct\turl\tnote\n")
    cp = class_knowledge.validate({"width": {"mean": 1.65, "sd": 0.12, "min": 1.3, "max": 2.0},
                                   "depth": {"mean": 0.9, "sd": 0.07, "min": 0.7, "max": 1.1},
                                   "height": {"mean": 0.83, "sd": 0.07, "min": 0.65, "max": 1.0}, "note": "n",
                                   "p_against_wall": 0.6, "wall_note": "often free-standing"})
    out = tmp_path / "out"
    am.assemble(sk, empty, out, agent_id=99, class_prior=cp)
    card = tomllib.loads((out / f"{sk['class']}.concept.toml").read_text())
    assert card["prior"]["attachment"]["class_prior"] == 0.6
    assert "model knowledge" in card["prior"]["attachment"]["why"]
    cfg = (out / "etc" / "config.toml").read_text()
    assert re.search(r"^WallFlushPrior\s*=\s*0\.6\b", cfg, re.M)
    am.assemble(sk, empty, tmp_path / "out2", agent_id=99)            # no class prior: the flagged toilet value
    assert tomllib.loads((tmp_path / "out2" / f"{sk['class']}.concept.toml").read_text())["prior"]["attachment"]["class_prior"] == 0.95


def test_class_knowledge_rejects_a_wall_probability_outside_the_unit_interval():
    import class_knowledge
    r = {"width": {"mean": 1.65, "sd": 0.12, "min": 1.3, "max": 2.0}, "depth": {"mean": 0.9, "sd": 0.07, "min": 0.7, "max": 1.1},
         "height": {"mean": 0.83, "sd": 0.07, "min": 0.65, "max": 1.0}, "note": "", "p_against_wall": 1.0, "wall_note": ""}
    with pytest.raises(ValueError):
        class_knowledge.validate(r)


LAYERS = {"layers": {"w": 0.10, "d": 0.12, "source": "rim against basin"}}


def test_layer_spread_from_knowledge_is_flagged():
    v, src = am.layer_spread(LAYERS)
    assert v == [0.06, 0.06, 0.0, 0.10, 0.12, 0.0] and src.startswith("FLAG: model knowledge") and "rim against basin" in src


def test_layer_spread_reaches_the_card(tmp_path):
    import install_concept
    m = am.assemble(SK, TSV, tmp_path, agent_id=99, class_prior=LAYERS)
    assert tomllib.loads(m.read_text())["shape"]["layer_spread_m"] == [0.06, 0.06, 0.0, 0.10, 0.12, 0.0]
    assert install_concept.layer_spread_fault(m.read_text()) == ""
    assert "layer_spread_m: model knowledge" in (tmp_path / "REVIEW.md").read_text()


def test_no_layers_no_block(tmp_path):   # the installer then refuses the card
    m = am.assemble(SK, TSV, tmp_path, agent_id=99)
    assert "layer_spread_m" not in m.read_text() and "No [shape].layer_spread_m" in (tmp_path / "REVIEW.md").read_text()


@pytest.mark.parametrize("mobility, rate, scale, name", [("built_in", 0.00014, 0.1, "built_in"), ("movable", 0.0027, 0.5, "floor_furniture")])
def test_a_built_in_object_is_not_moved_like_furniture(tmp_path, mobility, rate, scale, name):
    """12-28: the reviewer refused the bathtub card, moved 'about once a year by half a metre'. The family follows the support, so it cannot tell."""
    sk = dict(json.loads(Path(SK).read_text()) if not isinstance(SK, dict) else SK, mobility=mobility)
    p = tomllib.loads(am.assemble(sk, TSV, tmp_path, agent_id=99).read_text(encoding="utf-8"))["prior"]["permanence"]
    assert p["move_rate_per_day"] == rate and p["move_scale_m"] == scale and f"FLAG: family hyperprior {name}.permanence" in p["source"]


def test_a_generated_class_explains_before_birth():
    """Live 12-28: the bathtub copied the toilet's own exception (OneQuestion off). Its sightings never matched the object it had
    just placed against the wall, so it was born 94 times and removed 93 times in 3 minutes; on: 1 birth, 0 removals."""
    cfg = tomllib.loads(am.agent_config("bathtub", 40, {}))
    assert cfg["Tracker"]["OneQuestion"] is True
    text = am.agent_config("bathtub", 40, {})
    line = next(l for l in text.splitlines() if l.startswith("OneQuestion"))
    assert "toilet" not in line.lower()                                # the toilet's reason for "off" must not sit beside "on"


def test_the_notes_of_the_class_prior_are_not_cut():
    """The review of 12-28 refused a card because its notes stopped in the middle of a sentence."""
    import class_knowledge
    long = "covers the usual variants " * 30 + "END"
    s = {"mean": 1.0, "sd": 0.1, "min": 0.8, "max": 1.2}
    r = class_knowledge.validate({"width": s, "depth": s, "height": s, "note": long, "p_against_wall": 0.5, "wall_note": long,
                                  "layers": {"width": 0.1, "depth": 0.1, "note": long}})
    assert all(r[k]["source"].endswith(long) for k in ("w", "d", "H", "wall", "layers"))


def test_the_bathtub_height_is_the_developers():
    p = tomllib.loads((am.OWNER_DIR / "bathtub.toml").read_text())
    assert set(p) == {"H"} and (p["H"]["mean_m"], p["H"]["sd_m"]) == (0.55, 0.10) and "2026-12-28" in p["H"]["source"]
