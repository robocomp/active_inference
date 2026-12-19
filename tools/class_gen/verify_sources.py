"""Quote verification: a model never writes a number into a card.

A candidate source is (url, verbatim quote). It is kept only if the quote is really on the fetched
page, and the number is parsed from the quote by this script. Units are converted to metres or the
dimension is rejected; nothing is guessed (no unit -> nothing, bare triple -> nothing, ambiguous
comma -> nothing).
"""
from __future__ import annotations

import re
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Callable

_UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"


@dataclass
class Candidate:
    url: str
    maker: str
    product: str
    quote: str
    quantity: str
    found_by: str  # "gemma" | "claude"


@dataclass
class Verdict:
    candidate: Candidate
    ok: bool
    reason: str  # ok | fetch_failed | quote_absent | no_dimension | ambiguous_unit
    value_m: float | None


# ---------------------------------------------------------------- text normalisation
_TRANS = str.maketrans({"“": '"', "”": '"', "″": '"', "„": '"', "‘": "'", "’": "'", "′": "'",
                        "×": "x", "\u00a0": " ", "\u2009": " ", "\u202f": " "})


def normalise(s: str) -> str:
    return " ".join(s.translate(_TRANS).replace("''", '"').split())


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "template"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "template") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    p = _Text()
    p.feed(html)
    p.close()
    return normalise(" ".join(p.parts))


def fetch_text(url: str, timeout_s: float = 15.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "text/html,*/*;q=0.8"})
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        raw = r.read()
        charset = None
        try:
            charset = r.headers.get_content_charset()
        except Exception:
            pass
    return html_to_text(raw.decode(charset or "utf-8", errors="replace"))


# ---------------------------------------------------------------- dimension parsing
_FRAC = {"½": 0.5, "¼": 0.25, "¾": 0.75, "⅓": 1 / 3, "⅔": 2 / 3, "⅛": 0.125, "⅜": 0.375, "⅝": 0.625, "⅞": 0.875}
_LABEL = {"w": "W", "width": "W", "ancho": "W", "l": "W", "length": "W", "largo": "W",
          "d": "D", "depth": "D", "fondo": "D", "h": "H", "height": "H", "alto": "H"}
_LAB = r"(?:width|depth|height|length|ancho|fondo|alto|largo|W|D|H|L)"
_NUM = r"\d+(?:[.,]\d+)*"
_FR = r"(?:[½¼¾⅓⅔⅛⅜⅝⅞]|\d/\d)"
_UNIT = r"(?:mm|cm|meters|metres|meter|metre|m|inches|inch|in|feet|foot|ft|\"|')"
_AMBIG = object()
# Qualifier words name a PART or the packaging, not the overall size ("Seat Height", "Box dimensions:").
_QUAL = re.compile(r"(?<![A-Za-z])(?:seat|arm|armrest|back|backrest|leg|cushion|interior|inside|inner|clearance|"
                   r"shelf|shelves|drawer|door|opening|box|boxes|packaging|package|carton|shipping)s?(?![A-Za-z])",
                   re.I)
# Overall words restart a qualifier's scope ("Box: 90 x 40 x 38 in. Overall: ...").
_OVERALL = re.compile(r"(?<![A-Za-z])(?:overall|product|assembled|exterior|outer)(?![A-Za-z])", re.I)
_ADJ = re.compile(rf"[\s-]*{_LAB}(?![A-Za-z])", re.I)
# Clause boundary: ; | (newlines become |) or a full stop that is not inside a number and not a unit
# abbreviation ("38 in."). A boundary only counts if the text since the last one holds a number, so
# "Box approx. 90 x 40" stays one clause: a boundary can only ever SHORTEN a qualifier's scope.
_BOUND = re.compile(r"[;|]|(?<![^A-Za-z](?:in|ft|cm|mm))(?<![^A-Za-z]m)\.(?!\d)")


def _qualifier_scopes(q: str) -> tuple[list[tuple[int, int]], list[int]]:
    """ONE scoping rule for qualifier words. A qualifier directly followed by a label ("Seat Height",
    "seat W x D x H") is an ADJECTIVE: it disqualifies only the measurement holding that label. Any other
    qualifier ("Seat:", "Box dimensions", "Package (", "Seat 18\"") is a HEADING: it disqualifies every
    measurement from it to the end of its clause or to the next overall word, whichever comes first.
    Returns (heading scopes as [start, end) ranges, adjective label positions)."""
    bounds, last = [], 0
    for m in _BOUND.finditer(q):
        if re.search(r"\d", q[last:m.start()]):
            bounds.append(m.start())
            last = m.end()
    scopes, adj = [], []
    for m in _QUAL.finditer(q):
        a = _ADJ.match(q, m.end())
        if a:
            adj.append(a.end() - len(a.group().lstrip(" \t-")))
            continue
        end = min([b for b in bounds if b > m.start()] + [len(q)])
        o = _OVERALL.search(q, m.end(), end)
        scopes.append((m.start(), o.start() if o else end))
    return scopes, adj


def _disqualified(span: tuple[int, int], scopes, adj) -> bool:
    s, e = span
    return any(a < e and b > s for a, b in scopes) or any(s <= p < e for p in adj)


def _mk(sfx: str, unit_optional: bool = False) -> str:
    u = rf"(?:\s*(?P<u{sfx}>{_UNIT})(?:(?<=[\"'])|(?![A-Za-z])))"
    if unit_optional:
        u += "?"
    return (rf"(?P<n{sfx}>{_NUM})(?:[\s-]*(?P<f{sfx}>{_FR}))?" + u +
            rf"(?:(?<=['t])\s*(?P<i{sfx}>{_NUM})(?:[\s-]*(?P<if{sfx}>{_FR}))?\s*\")?")


def _number(txt: str, frac: str | None):
    """Point-decimal float, or _AMBIG. Comma = decimal only in a number with a single separator and
    not exactly three digits after it (that reads as a thousands group)."""
    seps = re.findall(r"[.,]", txt)
    if len(seps) > 1:
        return _AMBIG
    if "," in txt:
        if len(txt.split(",")[1]) == 3:
            return _AMBIG
        txt = txt.replace(",", ".")
    v = float(txt)
    if frac:
        v += _FRAC[frac] if frac in _FRAC else int(frac[0]) / int(frac[2])
    return v


_TO_M = {"mm": 0.001, "cm": 0.01, "m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0,
         "in": 0.0254, "inch": 0.0254, "inches": 0.0254, '"': 0.0254,
         "ft": 0.3048, "foot": 0.3048, "feet": 0.3048, "'": 0.3048}


def _measure(m: re.Match, sfx: str, unit: str | None = None):
    """Metres, _AMBIG, or None (no unit)."""
    unit = unit or m.group(f"u{sfx}")
    if unit is None:
        return None
    v = _number(m.group(f"n{sfx}"), m.group(f"f{sfx}"))
    if v is _AMBIG:
        return _AMBIG
    v *= _TO_M[unit.lower()]
    if m.group(f"i{sfx}") is not None:
        if unit.lower() not in ("ft", "foot", "feet", "'"):
            return _AMBIG                      # "12 cm 3 in" is nonsense: reject
        i = _number(m.group(f"i{sfx}"), m.group(f"if{sfx}"))
        if i is _AMBIG:
            return _AMBIG
        v += i * 0.0254
    return v


_METRIC = {"mm", "cm", "m", "meter", "meters", "metre", "metres"}


def _collapse_dual(q: str) -> str:
    """"38" | 96.5 cm" is ONE measurement in two units. When an imperial and a metric value are joined by "|" and agree
    within the imperial rounding (half an inch), keep only the metric one; when they disagree, leave both (the label then
    binds the first and the conflict surfaces as before). Never emits two measurements."""
    pat = re.compile(rf"{_mk('a')}\s*\|\s*{_mk('b')}", re.I)
    out, pos = [], 0
    for m in pat.finditer(q):
        va, vb = _measure(m, "a"), _measure(m, "b")
        if va is None or vb is None or va is _AMBIG or vb is _AMBIG:
            continue
        ma, mb = m.group("ua").lower() in _METRIC, m.group("ub").lower() in _METRIC
        if ma == mb or abs(va - vb) > 0.5 * 0.0254 + 1e-9:
            continue
        metric_txt = (q[m.start():m.end("ua")] if ma else q[m.start("nb"):m.end()])
        out.append(q[pos:m.start()] + metric_txt)
        pos = m.end()
    return "".join(out) + q[pos:] if out else q


def _parse(quote: str) -> tuple[dict[str, float], bool]:
    # "Width:\n\n38" -> "Width: 38": a label's value on the next line belongs to the label
    quote = re.sub(r"([:=])[ \t]*\n\s*", r"\1 ", quote)
    q = _collapse_dual(normalise(quote.replace("\n", " | ")))
    scopes, adj = _qualifier_scopes(q)
    dims: dict[str, float] = {}
    ambiguous = False
    spans: list[tuple[int, int]] = []
    # furniture L x W x H convention: when a quote labels BOTH length and width, L is the width axis
    # and W is the depth; W alone stays W.
    has_l = re.search(r"(?<![A-Za-z])(?:L|length|largo)(?![A-Za-z])", q, re.I)
    has_w = re.search(r"(?<![A-Za-z])(?:W|width|ancho)(?![A-Za-z])", q, re.I)

    def lab(name: str) -> str:
        k = _LABEL[name.lower()]
        return "D" if (has_l and has_w and name.lower() in ("w", "width", "ancho")) else k
    conflicted: set[str] = set()

    def take(key: str, v, span) -> None:
        nonlocal ambiguous
        spans.append(span)
        if v is _AMBIG:
            ambiguous = True
        elif v is not None:
            if key in conflicted:
                return
            if key in dims and abs(dims[key] - v) > 1e-9:   # same axis twice, different values
                del dims[key]
                conflicted.add(key)
                ambiguous = True
            else:
                dims[key] = v

    def free(span) -> bool:
        return all(span[1] <= a or span[0] >= b for a, b in spans)

    x = r"\s*x\s*"
    labs = rf"(?P<l1>{_LAB}){x}(?P<l2>{_LAB}){x}(?P<l3>{_LAB})(?![A-Za-z])"
    trip = rf"{_mk('1', True)}{x}{_mk('2', True)}{x}{_mk('3')}"
    pats = [rf"{trip}\s*[(\[]?\s*{labs}", rf"\b{labs}\s*[:=]?\s*{trip}"]
    for pat in pats:
        for m in re.finditer(pat, q, re.I):
            if not free(m.span()) or _disqualified(m.span(), scopes, adj):
                continue
            keys = [lab(m.group(f"l{i}")) for i in (1, 2, 3)]
            last = m.group("u3")
            for i, k in enumerate(keys, start=1):
                take(k, _measure(m, str(i), m.group(f"u{i}") or last), m.span())
    # Labelling STYLE is decided once, by whichever comes first: "<label> <num><unit>" (prefix) or
    # "<num><unit> <label>" (suffix). Every pair is then read in that one direction, so a label can never
    # bind to the neighbouring number on its other side. Pairs of the other style are not read.
    pre_re = re.compile(rf"(?<![A-Za-z])(?P<l>{_LAB})\s*[:=]?\s*{_mk('')}", re.I)
    suf_re = re.compile(rf"{_mk('')}\s*(?P<l>{_LAB})(?![A-Za-z])", re.I)
    fp, fs = pre_re.search(q), suf_re.search(q)
    if fp and (not fs or fp.start() < fs.start()):
        style = pre_re
    else:
        style = suf_re
    for m in style.finditer(q):
        if free(m.span()) and not _disqualified(m.span(), scopes, adj):
            take(lab(m.group("l")), _measure(m, ""), m.span())
    return dims, ambiguous


def parse_dims(quote: str) -> dict[str, float]:
    return _parse(quote)[0]


# ---------------------------------------------------------------- verification
def verify(c: Candidate, fetch: Callable[[str], str] = fetch_text) -> Verdict:
    try:
        page = normalise(fetch(c.url))
    except Exception:
        return Verdict(c, False, "fetch_failed", None)
    if normalise(c.quote).casefold() not in page.casefold():
        return Verdict(c, False, "quote_absent", None)
    dims, ambiguous = _parse(c.quote)
    key = {"L": "W"}.get(c.quantity.upper(), c.quantity.upper())
    if key in dims:
        return Verdict(c, True, "ok", dims[key])
    return Verdict(c, False, "ambiguous_unit" if ambiguous else "no_dimension", None)


def to_tsv_rows(verdicts: list[Verdict], today: str) -> list[dict]:
    return [{"quantity": v.candidate.quantity, "value_m": repr(v.value_m), "maker": v.candidate.maker,
             "product": v.candidate.product, "url": v.candidate.url,
             "note": f"quote verified {today} ({v.candidate.found_by}): {v.candidate.quote}"}
            for v in verdicts if v.ok and v.value_m is not None]
