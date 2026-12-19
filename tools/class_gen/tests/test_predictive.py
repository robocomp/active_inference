import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predictive  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "toilet_pr1c.tsv"
HDR = "quantity\tvalue_m\tmaker\tproduct\turl\tnote\n"


def tsv(tmp_path, rows):
    p = tmp_path / "s.tsv"
    p.write_text(HDR + "".join(f"H\t{v}\tM\tP{i}\t{u}\t\n" for i, (v, u) in enumerate(rows)))
    return p


def test_reproduces_pr1c_toilet_lid():
    r = predictive.predict([.775, .814, .781, .729, .790, .794, .794])
    assert r["n"] == 7
    assert r["mean"] == pytest.approx(0.7824, abs=1e-4)
    assert r["sd"] == pytest.approx(0.0348, abs=1e-4)
    # bounds are log-space now (ruling 2026-12-08): the old LINEAR top was 0.930, the log-space top is 0.948 (+0.018 m, +1.9 %); mean/sd unchanged
    assert r["band_top_999"] == pytest.approx(0.948, abs=1e-3)
    assert r["band_bottom_999"] == pytest.approx(0.645, abs=1e-3)
    out = predictive.numbers_for(FIX, "toilet", "floor_furniture", [])
    assert out["H"]["from"] == "sources" and out["H"]["n"] == 7


def test_n3_falls_back_flagged(tmp_path):
    p = tsv(tmp_path, [(.7, "https://a.com/x"), (.8, "https://b.com/x"), (.9, "https://c.com/x")])
    h = predictive.numbers_for(p, "x", "floor_furniture", [])["H"]
    assert h["from"] == "hyperprior"
    assert "3 verified sources (< N_MIN 4)" in h["reason"] and h["n_sources"] == 3 and h["n"] == 0


def test_refuses_webots_host(tmp_path):
    rows = [(.7, "https://a.com/x"), (.8, "https://b.com/x"), (.9, "https://c.com/x"),
            (1.0, "https://d.com/x"), (1.1, "https://cyberbotics.com/doc/guide")]
    h = predictive.numbers_for(tsv(tmp_path, rows), "x", "floor_furniture", [])["H"]
    assert h["n"] == 4 and len(h["refused"]) == 1


def test_refuses_proto_match(tmp_path):
    rows = [(.6000, "https://a.com/x"), (.8, "https://b.com/x")]
    h = predictive.numbers_for(tsv(tmp_path, rows), "x", "floor_furniture", [0.6005])["H"]
    assert len(h["refused"]) == 1 and h["refused"][0][0]["product"] == "P0"
    assert "PROTO" in h["refused"][0][1]


def test_comma_decimal_rejected(tmp_path):
    p = tsv(tmp_path, [("0,775", "https://a.com/x")])
    with pytest.raises(ValueError, match="row 2"):
        predictive.numbers_for(p, "x", "floor_furniture", [])


def test_host_match_is_on_host_not_path(tmp_path):
    rows = [(.7, "https://a.com/x"), (.8, "https://b.com/webots-guide"), (.9, "https://c.com/x"),
            (1.0, "https://d.com/x")]
    h = predictive.numbers_for(tsv(tmp_path, rows), "x", "floor_furniture", [])["H"]
    assert h["n"] == 4 and not h["refused"]


def test_ratio_quantity_skips_proto_match(tmp_path):
    p = tmp_path / "s.tsv"
    p.write_text(HDR + "".join(f"seat_top_over_H\t{v}\tM\tP{v}\thttps://a.com/x\t\n" for v in (0.6, 0.5, 0.55, 0.45)))
    out = predictive.numbers_for(p, "x", "floor_furniture", [0.6])
    assert not out["seat_top_over_H"]["refused"] and out["seat_top_over_H"]["n"] == 4


def test_wide_positive_sample_has_positive_lower_bound():
    plants = [1.016, 0.9144, 1.7272, 1.905, 1.524, 1.8288, 1.524]   # the potted-plant heights: the linear bound was -0.667 m
    r = predictive.predict(plants)
    assert r["mean"] - 5.208 * r["t_scale"] < 0.0 or r["band_bottom_999"] > 0.0   # (the linear form is the one that broke)
    assert r["band_bottom_999"] > 0.0 and r["band_bottom_999"] < min(plants) < max(plants) < r["band_top_999"]


def test_ratio_bounds_stay_inside_the_unit_interval():
    r = predictive.predict([0.125, 0.088, 0.108, 0.170], ratio=True)
    assert 0.0 < r["band_bottom_999"] < 0.088 and 0.170 < r["band_top_999"] < 1.0


SOFA_PRIOR = {"H": {"mean": 0.83, "sd": 0.07, "min": 0.65, "max": 1.0, "source": "model"},
              "w": {"mean": 1.65, "sd": 0.12, "min": 1.3, "max": 2.0, "source": "model"},
              "d": {"mean": 0.90, "sd": 0.07, "min": 0.7, "max": 1.1, "source": "model"}}


def test_class_prior_comes_before_the_family_hyperprior(tmp_path):
    """Live 12-19: one sofa source (< N_MIN) fell back to a floor-furniture pool, H mean 1.41 m. The class's own range wins."""
    p = tsv(tmp_path, [(0.89, "https://a.com/x")])
    h = predictive.numbers_for(p, "sofa", "floor_furniture", [], class_prior=SOFA_PRIOR)["H"]
    assert h["from"] == "class_knowledge" and h["mean"] == 0.83
    assert h["sd"] == 0.07                                     # the model's own sd
    o = predictive.owner_override(0.83, 0.07, "")              # bounds: the matched-moment log-normal, as an owner prior
    assert h["band_bottom_999"] == pytest.approx(o["band_bottom_999"]) and h["band_top_999"] == pytest.approx(o["band_top_999"])
    assert 0.0 < h["band_bottom_999"] < 0.83 < h["band_top_999"]
    assert h["n_sources"] == 1 and len(h["cited"]) == 1


def test_class_prior_through_an_alias_and_not_for_parts():
    al = {"sofa_width": "w"}
    assert predictive.prior_for("floor_furniture", "sofa_width", al, SOFA_PRIOR)["mean"] == 1.65
    part = predictive.prior_for("floor_furniture", "seat_top_over_h", al, SOFA_PRIOR)
    assert part["from"] == "hyperprior" and part["band_top_999"] == 1.0


def test_enough_sources_ignore_the_class_prior(tmp_path):
    p = tsv(tmp_path, [(.7, "https://a.com/x"), (.8, "https://b.com/x"), (.9, "https://c.com/x"), (.85, "https://d.com/x")])
    h = predictive.numbers_for(p, "sofa", "floor_furniture", [], class_prior=SOFA_PRIOR)["H"]
    assert h["from"] == "sources" and h["n_sources"] == 4
