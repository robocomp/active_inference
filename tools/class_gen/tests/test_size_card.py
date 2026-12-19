"""size_card.py (card bench 12-17, owner amendment: option 1): the generated card supplies ONLY the sourceable size priors (overall
w, d, H and, where the hand card has one, the seat_top proportion); every other line is the hand card's."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predictive  # noqa: E402
import size_card  # noqa: E402

HAND = """# hand card
[concept]
name = "thing"

[prior.footprint]
kind = "gaussian"
dims = ["w", "h"]
mean_m = 0.60
std_m = 0.08
why  = "hand why"
source = "hand source"

[prior.height]
kind = "gaussian"
mean_m = 1.90   # a comment
std_m = 0.30
why = "hand"

[prior.identity]
height_min_m = 1.20

[[shape.proportion]]
name = "seat_top"
lo = 0.500
hi = 0.676
source = "hand"
"""


def _tsv(tmp_path, rows):
    p = tmp_path / "s.tsv"
    p.write_text("quantity\tvalue_m\tmaker\tproduct\turl\tnote\n"
                 + "".join(f"{q}\t{v!r}\tM{i}\tP{i}\thttps://x.example/{i}\tn\n" for i, (q, v) in enumerate(rows)))
    return p


def _rows(q, vals):
    return [(q, v) for v in vals]


W, D, H, S = [0.5, 0.55, 0.6, 0.62, 0.58], [0.6, 0.66, 0.64, 0.7], [1.7, 1.8, 1.86, 2.03, 1.76], [0.55, 0.6, 0.58, 0.62]


def test_replaces_only_the_size_priors(tmp_path):
    src = _tsv(tmp_path, _rows("w", W) + _rows("d", D) + _rows("H", H) + _rows("seat_top_over_h", S))
    text, nums = size_card.build(HAND, src, proto_dims=[])
    pw, pd_, ph, ps = (predictive.predict(v, ratio=r) for v, r in ((W, 0), (D, 0), (H, 0), (S, 1)))
    from size_card import _toml
    t = _toml(text)
    fp, ht = t["prior"]["footprint"], t["prior"]["height"]
    assert fp["mean_m"] == pw["mean"] and fp["std_m"] == pw["sd"]
    assert fp["depth_mean_m"] == pd_["mean"] and fp["depth_std_m"] == pd_["sd"]
    assert ht["mean_m"] == ph["mean"] and ht["std_m"] == ph["sd"] and ht["band_top_m"] == ph["band_top_999"]
    sp = t["shape"]["proportion"][0]
    assert math.isclose(sp["lo"], ps["mean"] - math.sqrt(3) * ps["sd"]) and math.isclose(sp["hi"], ps["mean"] + math.sqrt(3) * ps["sd"])
    # every line outside those blocks' numbers is the hand card's
    assert t["prior"]["identity"]["height_min_m"] == 1.20 and t["concept"]["name"] == "thing"
    assert fp["kind"] == "gaussian" and fp["dims"] == ["w", "h"]
    assert "GENERATED" in fp["source"] and "https://x.example/0" in fp["source"]


def test_no_proportion_rows_keeps_the_hand_proportion(tmp_path):
    src = _tsv(tmp_path, _rows("w", W) + _rows("d", D) + _rows("H", H))
    text, _ = size_card.build(HAND, src, proto_dims=[])
    sp = size_card._toml(text)["shape"]["proportion"][0]
    assert sp["lo"] == 0.5 and sp["hi"] == 0.676 and sp["source"] == "hand"


def test_too_few_sources_refused_no_hyperprior(tmp_path):
    """The amendment requires >= N_MIN sources per supplied quantity: no family-hyperprior fallback."""
    src = _tsv(tmp_path, _rows("w", W[:3]) + _rows("d", D) + _rows("H", H))
    with pytest.raises(size_card.CardError, match="w"):
        size_card.build(HAND, src, proto_dims=[])


def test_proto_equal_source_is_refused(tmp_path):
    """The PROTO-equality refusal stays: a value within 1 mm of a PROTO dim is dropped (here leaving w with 3 sources: refused)."""
    src = _tsv(tmp_path, _rows("w", W[:4]) + _rows("d", D) + _rows("H", H))
    with pytest.raises(size_card.CardError, match="w"):
        size_card.build(HAND, src, proto_dims=[0.6005])
