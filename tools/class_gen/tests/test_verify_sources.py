import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from verify_sources import Candidate, Verdict, fetch_text, parse_dims, to_tsv_rows, verify

PAGES = Path(__file__).parent / "fixtures" / "pages"


def fixture_fetch(url: str) -> str:
    # the fixture HTML goes through the real HTML -> text path
    from verify_sources import html_to_text
    return html_to_text((PAGES / (url.removeprefix("f://") + ".html")).read_text(encoding="utf-8"))


def raising_fetch(url: str) -> str:
    raise OSError("HTTP 403")


def cand(quote, quantity="W", url="f://sofa_a"):
    return Candidate(url=url, maker="A", product="P", quote=quote, quantity=quantity, found_by="gemma")


def test_parse_dims_units():
    assert parse_dims('84" W x 36" D x 34" H') == pytest.approx({"W": 2.1336, "D": 0.9144, "H": 0.8636})
    assert parse_dims("Dimensions: 213 x 95 x 85 cm (W x D x H)") == pytest.approx({"W": 2.13, "D": 0.95, "H": 0.85})
    assert parse_dims('Width 84 ½"') == pytest.approx({"W": 2.1463})
    assert parse_dims("Ancho: 2,13 m") == pytest.approx({"W": 2.13})
    assert parse_dims("Seats 3 people") == {}
    # more units / spellings
    assert parse_dims("Width 84 1/2 in") == pytest.approx({"W": 2.1463})
    assert parse_dims("Width: 84.5 inches") == pytest.approx({"W": 2.1463})
    assert parse_dims("Height 850 mm") == pytest.approx({"H": 0.85})
    assert parse_dims("Length: 7 ft") == pytest.approx({"W": 2.1336})
    assert parse_dims("Depth: 3' 1\"") == pytest.approx({"D": 0.9398})
    assert parse_dims("84″ W x 36″ D") == pytest.approx({"W": 2.1336, "D": 0.9144})  # unicode double prime
    assert parse_dims("84” W") == pytest.approx({"W": 2.1336})                         # curly quote
    assert parse_dims("213 × 95 × 85 cm (W × D × H)") == pytest.approx({"W": 2.13, "D": 0.95, "H": 0.85})
    assert parse_dims("2,13 m W x 0,95 m D") == pytest.approx({"W": 2.13, "D": 0.95})
    # never mis-scaled: no unit -> nothing; bare triple (axis order unknown) -> nothing
    assert parse_dims("Width 213") == {}
    assert parse_dims("213 x 95 x 85 cm") == {}
    # comma ambiguity: thousands-like groups rejected, not guessed
    assert parse_dims("Width 1,234 mm") == {}
    assert parse_dims("Width 1.234,5 mm") == {}
    assert parse_dims("Width 1,5 m") == pytest.approx({"W": 1.5})
    # a rejected dimension does not poison the others
    assert parse_dims("Height 850 mm, Width 1,234 mm") == pytest.approx({"H": 0.85})
    # association is never guessed across a shared label
    assert parse_dims("Width 84 in Height 36 in") == pytest.approx({"W": 2.1336, "H": 0.9144})
    assert parse_dims('84" W 36" D') == pytest.approx({"W": 2.1336, "D": 0.9144})
    assert parse_dims('Width 84" Depth 36"') == pytest.approx({"W": 2.1336, "D": 0.9144})


def test_quote_must_be_on_page():
    v = verify(cand('84" W x 36" D x 34" H'), fetch=fixture_fetch)
    assert v.ok and v.reason == "ok" and v.value_m == pytest.approx(2.1336)


def test_invented_quote_rejected():
    v = verify(cand('90" W'), fetch=fixture_fetch)
    assert not v.ok and v.reason == "quote_absent"


def test_fetch_failure_drops_source():
    v = verify(cand('84" W', url="f://403"), fetch=raising_fetch)
    assert not v.ok and v.reason == "fetch_failed"


def test_no_dimension_and_ambiguous_reasons():
    assert verify(cand("Seats 3 people"), fetch=fixture_fetch).reason == "no_dimension"
    assert verify(cand('34" H', quantity="W"), fetch=fixture_fetch).reason == "no_dimension"
    page = lambda u: "Width 1,234 mm"
    assert verify(cand("Width 1,234 mm"), fetch=page).reason == "ambiguous_unit"


def test_length_maps_to_w_quantity():
    page = lambda u: "Length: 7 ft"
    assert verify(cand("Length: 7 ft"), fetch=page).ok


def test_tsv_rows_parse_in_predictive(tmp_path):
    v = verify(cand('84" W x 36" D x 34" H'), fetch=fixture_fetch)
    bad = verify(cand('90" W'), fetch=fixture_fetch)
    rows = to_tsv_rows([v, bad], today="2026-12-19")
    assert len(rows) == 1
    assert list(rows[0]) == ["quantity", "value_m", "maker", "product", "url", "note"]
    assert rows[0]["note"] == 'quote verified 2026-12-19 (gemma): 84" W x 36" D x 34" H'
    import predictive
    p = tmp_path / "s.tsv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    got = predictive._read(p)
    assert got[0][2] == pytest.approx(2.1336)


def test_fetch_text_user_agent_generic(monkeypatch):
    import urllib.request
    seen = {}

    class R:
        headers = {}
        def read(self): return b"<p>Width\xc2\xa084&#8243;</p>"
        def __enter__(self): return self
        def __exit__(self, *a): pass

    def fake(req, timeout=None):
        seen["ua"] = req.get_header("User-agent")
        return R()
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    assert fetch_text("http://x") == 'Width 84"'
    assert seen["ua"].startswith("Mozilla/5.0") and "claude" not in seen["ua"].lower()


@pytest.mark.parametrize("quote,expected", [
    ('84"W x 36"D x 34"H', {"W": 2.1336, "D": 0.9144, "H": 0.8636}),
    ('84"W', {"W": 2.1336}),
    ('84.5"W', {"W": 2.1463}),
    ("7'W", {"W": 2.1336}),
    ('84"L x 36"W x 34"H', {"W": 2.1336, "D": 0.9144, "H": 0.8636}),   # L and W both labelled: L->W, W->D
    ("Overall: 84'' W x 36'' D", {"W": 2.1336, "D": 0.9144}),
    ('Length 84" Width 36" Height 34"', {"W": 2.1336, "D": 0.9144, "H": 0.8636}),
    ('Width 84" Height 36"', {"W": 2.1336, "H": 0.9144}),
    ('W 84" x D 36"', {"W": 2.1336, "D": 0.9144}),
    ('84" W 36" D 34" H', {"W": 2.1336, "D": 0.9144, "H": 0.8636}),
])
def test_parse_dims_retail_formats(quote, expected):
    assert parse_dims(quote) == pytest.approx(expected)


def test_double_apostrophe_page_matches():
    page = lambda u: "Overall: 84\u2019\u2019 W x 36\u2019\u2019 D"
    assert verify(cand("Overall: 84'' W"), fetch=page).ok


@pytest.mark.parametrize("quote,expected", [
    ('Seat Height 18" Width 84"', {"W": 2.1336}),
    ('Arm Height 25" Width 84" Depth 36"', {"W": 2.1336, "D": 0.9144}),
    ('Overall Height 34" Seat Height 18"', {"H": 0.8636}),
    ('84" W x 36" D x 34" H, seat height 18"', {"W": 2.1336, "D": 0.9144, "H": 0.8636}),
    ('Seat Depth 22" Depth 36"', {"D": 0.9144}),
    ("Package dimensions: 90 x 40 x 38 in", {}),
    ('Package Height 40" Product Height 34"', {"H": 0.8636}),
])
def test_qualified_labels_are_not_overall(quote, expected):
    assert parse_dims(quote) == pytest.approx(expected)


@pytest.mark.parametrize("quote,expected", [
    ("Package dimensions: 90 x 40 x 38 in (W x D x H)", {}),
    ("Box: 213 x 95 x 85 cm (W x D x H)", {}),
    ("Seat dimensions 60 x 55 x 45 cm (W x D x H)", {}),
    ("Overall dimensions: 213 x 95 x 85 cm (W x D x H)", {"W": 2.13, "D": 0.95, "H": 0.85}),
    ("Box: 90 x 40 x 38 in. Overall: 213 x 95 x 85 cm (W x D x H)", {"W": 2.13, "D": 0.95, "H": 0.85}),
])
def test_qualified_triples(quote, expected):
    assert parse_dims(quote) == pytest.approx(expected)


@pytest.mark.parametrize("quote,expected", [
    # a HEADING qualifier (not directly followed by a label) scopes the whole clause
    ('Seat: Height 18" Width 84"', {}),
    ('Seat (Height 18") Width 84"', {}),
    ('Arm: Height 25"', {}),
    ('Box dimensions: Width 90" Depth 40" Height 38"', {}),
    ('Box Dimensions Width 90" Depth 40"', {}),
    ('Package: 84" W x 36" D x 34" H', {}),
    ('Seat: 18" H, 84" W', {}),
    ("Box dimensions: Width 90 in. Depth 40 in. Height 38 in.", {}),   # "in." is not a clause end
    ('Box approx. 90" W', {}),                                         # numberless "approx." is not either
    ("60 x 55 x 45 cm (seat W x D x H)", {}),                          # adjective inside the label group
    # an ADJECTIVE qualifier ("Seat Height") disqualifies only its own measurement
    ('Overall Height 34" Seat Height 18"', {"H": 0.8636}),
    ('84" W x 36" D x 34" H, seat height 18"', {"W": 2.1336, "D": 0.9144, "H": 0.8636}),
    # a clause that carried a number ends the heading scope
    ('Seat height 18". Width 84"', {"W": 2.1336}),
    ('Seat: 18"; Width 84"', {"W": 2.1336}),
])
def test_qualifier_scope(quote, expected):
    assert parse_dims(quote) == pytest.approx(expected)


@pytest.mark.parametrize("quote,expected", [
    ("Width:\n\n38\u201d | 96.5 cm", {"W": 0.965}),
    ("Height:\n\n24\u201d | 60 cm", {"H": 0.60}),
    ("Depth:\n\n20\u201d | 50.8 cm", {"D": 0.508}),
    ("Width: 38\u2033 | 96.5 cm", {"W": 0.965}),
    ('Width: 60 cm | 24"', {"W": 0.60}),
])
def test_label_colon_newline_value_with_dual_units(quote, expected):
    assert parse_dims(quote) == pytest.approx(expected)


def test_dual_units_that_disagree_are_not_collapsed():
    # 38" vs 120 cm are not one measurement: no silent pick
    assert parse_dims("Width: 38\" | 120 cm") == pytest.approx({"W": 0.9652})


def test_gemma_unlabelled_table_row_stays_rejected():
    assert parse_dims("Alcove bathtub 54-60 inches 30-32 inches 15 inches") == {}
