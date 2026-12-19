"""Predictive Student-t numbers for a new object class from a table of spec-sheet values.

Formulas are the PR1c ones (tools/pr1c_predictive_spreads.py), verbatim:
  mean = sample mean; t_scale = s*sqrt(1+1/n); engine sd = t_scale*sqrt(nu/(nu-2)), nu = n-1 (finite only nu > 2);
  band top = mean + t_{nu,0.999} * t_scale.   <- the PR1c LINEAR form; kept for mean / sd (the moments the engine reads).

BOUNDS (band_top_999, band_bottom_999) are NOT linear (owner ruling 2026-12-08). A size is a positive scale quantity, and a linear
Student-t bound mean - t*scale goes negative when the sample is wide (7 plants, 0.9 to 1.9 m: a height_min_m of -0.67 m). So the
bounds are the 0.999 quantiles of the Student-t predictive of log(value), exp(m_log +- t*scale_log): positive by construction. A
ratio in (0,1) (name has _over_ / _ratio) uses logit(value), so its bounds stay inside (0,1). FLAG: moments linear, bounds log/logit.
"""
import csv
import math

import numpy as np
import statistics as st
import tomllib
from pathlib import Path
from urllib.parse import urlparse

from scipy import stats

# DESIGN CHOICE, not a measured value: fewer sources than this fall back to the family hyperprior.
N_MIN = 4
# CHOSEN coverage level of the band top (as in PR1c).
BAND_COVERAGE = 0.999
# Refusal tolerance against a Webots PROTO dimension (owner rule, metres).
PROTO_TOL_M = 0.001
REFUSED_HOSTS = ("cyberbotics", "webots")
HYPERPRIORS = Path(__file__).with_name("family_hyperpriors.toml")


def _bounds(values: list[float], ratio: bool, nu: int) -> tuple[float, float]:
    """0.999 two-sided predictive bounds from the Student-t predictive of log(v) (sizes) or logit(v) (ratios in (0,1))."""
    if ratio:
        if not all(0.0 < v < 1.0 for v in values):
            raise ValueError(f"a ratio quantity needs every value in (0,1), got {values}")
        z = [math.log(v / (1.0 - v)) for v in values]
    else:
        if not all(v > 0.0 for v in values):
            raise ValueError(f"a size quantity needs every value > 0, got {values}")
        z = [math.log(v) for v in values]
    n = len(z)
    scale = st.stdev(z) * math.sqrt(1 + 1 / n)
    t = stats.t.ppf(BAND_COVERAGE, nu)
    lo, hi = st.mean(z) - t * scale, st.mean(z) + t * scale
    inv = (lambda x: 1.0 / (1.0 + math.exp(-x))) if ratio else math.exp
    return inv(lo), inv(hi)


def predict(values: list[float], ratio: bool = False) -> dict:
    n = len(values)
    if n < 2:
        raise ValueError(f"predict needs n >= 2, got {n}")
    m = st.mean(values)
    s = st.stdev(values)
    nu = n - 1
    scale = s * math.sqrt(1 + 1 / n)
    sd = scale * math.sqrt(nu / (nu - 2)) if nu > 2 else None
    bottom, top = _bounds(values, ratio, nu) if nu > 2 else (None, None)
    return {"n": n, "mean": m, "s": s, "t_scale": scale, "sd": sd, "band_top_999": top, "band_bottom_999": bottom}


def _parse(text: str, row_no: int, row: dict) -> float:
    t = text.strip()
    if "," in t:
        raise ValueError(f"row {row_no}: decimal comma in value {text!r} ({row}); use a decimal point")
    try:
        return float(t)
    except ValueError as e:
        raise ValueError(f"row {row_no}: not a number {text!r} ({row})") from e


def _read(sources_tsv: Path) -> list[tuple[int, dict, float]]:
    out = []
    with open(sources_tsv, newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f, delimiter="\t"), start=2):
            out.append((i, row, _parse(row["value_m"], i, row)))
    return out


def _hyperprior(family: str, quantity: str) -> dict:
    with open(HYPERPRIORS, "rb") as f:
        hp = tomllib.load(f)
    try:
        e = hp[family][quantity]
    except KeyError as k:
        raise ValueError(f"no hyperprior for {family}.{quantity} in {HYPERPRIORS.name}") from k
    lo, hi = float(e["lo_m"]), float(e["hi_m"])
    mean, sd = (lo + hi) / 2, (hi - lo) / math.sqrt(12)  # uniform over the family range
    # band top of a uniform is its upper bound; no t-quantile applies (n = 0).
    return {"n": 0, "mean": mean, "s": sd, "t_scale": sd, "sd": sd, "band_top_999": hi, "band_bottom_999": lo,
            "hyperprior_source": e["source"]}


ENVELOPE_KEYS = ("H", "w", "d")


def _envelope_key(quantity: str, aliases: dict[str, str] | None) -> str | None:
    """The family envelope key ("H", "w", "d") a quantity stands for, by its own name or through the skeleton's alias."""
    if quantity in ENVELOPE_KEYS:
        return quantity
    k = (aliases or {}).get(quantity)
    return k if k in ENVELOPE_KEYS else None


def knowledge_prior(entry: dict) -> dict:
    """The CLASS prior from model knowledge (class_knowledge.py, owner 12-19): Claude's typical size of the class itself, asked by its
    label alone. It is knowledge, not a measurement, and is flagged as such. The moments are the model's own mean and sd; the 0.999
    bounds are those of the LOG-NORMAL with matched moments, as for an owner-set prior (owner_override): positive and consistent with
    the stated sd by construction. (Live 12-19: a uniform over the model's min..max gave a sofa depth band 0.7..1.7 around a 0.92 mean
    and sd 0.29 — lopsided, and so wide that the fit gate's +1.5 sd truth was a 2.9 m sofa.) min/max are kept for the record."""
    d = owner_override(float(entry["mean"]), float(entry["sd"]), "")
    d.pop("owner_source")
    d.update({"from": "class_knowledge", "knowledge_source": str(entry.get("source", "model knowledge")),
              "knowledge_range": [float(entry["min"]), float(entry["max"])]})
    return d


def prior_for(family: str, quantity: str, aliases: dict[str, str] | None = None,
              class_prior: dict[str, dict] | None = None) -> dict:
    """The fallback prior of a quantity short of N_MIN sources: the family hyperprior under its own name, else under its envelope
    key (aliases: "sofa_width" -> "w"), else (owner 12-19) the UNINFORMATIVE prior of a part quantity, which no web search covers:
    a ratio is uniform over (0, 1), a part length uniform over (0, the family's largest envelope bound). Maximum entropy on the
    only support the model knows, so the sigma is honest; REVIEW.md flags it like every hyperprior.
    class_prior (owner 12-19), keyed by envelope key, comes FIRST for an envelope quantity: the class's own typical range beats a
    family range pooled over other classes (a sofa is not a wardrobe). Every return carries its "from"."""
    k = _envelope_key(quantity, aliases)
    if class_prior and k in class_prior:
        return knowledge_prior(class_prior[k])
    return {**_prior_for_family(family, quantity, aliases), "from": "hyperprior"}


def _prior_for_family(family: str, quantity: str, aliases: dict[str, str] | None = None) -> dict:
    try:
        return _hyperprior(family, quantity)
    except ValueError:
        pass
    if quantity in (aliases or {}):
        return _hyperprior(family, aliases[quantity])
    with open(HYPERPRIORS, "rb") as f:
        hp = tomllib.load(f)
    if family not in hp:
        raise ValueError(f"no family {family} in {HYPERPRIORS.name}")
    if _is_ratio(quantity):
        lo, hi, why = 0.0, 1.0, "uninformative part ratio: uniform over (0, 1) (owner 12-19)"
    else:
        lo = 0.0
        hi = max(float(hp[family][k]["hi_m"]) for k in ("H", "w", "d") if k in hp[family])
        why = f"uninformative part length: uniform over (0, {hi} m), the largest {family} envelope bound (owner 12-19)"
    mean, sd = (lo + hi) / 2, (hi - lo) / math.sqrt(12)
    return {"n": 0, "mean": mean, "s": sd, "t_scale": sd, "sd": sd, "band_top_999": hi, "band_bottom_999": lo,
            "hyperprior_source": why}


def _is_ratio(quantity: str) -> bool:
    return "_over_" in quantity or quantity.endswith("_ratio")


def quantity_key(row: dict) -> str:
    return row["quantity"]


def numbers_for(sources_tsv: Path, cls: str, family: str, proto_dims: list[float],
                aliases: dict[str, str] | None = None, class_prior: dict[str, dict] | None = None) -> dict[str, dict]:
    """aliases maps a skeleton's own name for an envelope quantity ("sofa_width") to its family key ("w"), so a quantity
    with too few sources falls back to the family hyperprior under either name."""
    rows = _read(Path(sources_tsv))
    by_q: dict[str, dict] = {}
    for i, row, v in rows:
        q = by_q.setdefault(row["quantity"], {"vals": [], "cited": [], "refused": []})
        host = (urlparse(row.get("url", "").strip()).hostname or "").lower()
        host_bad = any(h in host for h in REFUSED_HOSTS)
        # Unitless ratios (name convention: contains "_over_" or ends with "_ratio") are not metres, so a
        # PROTO length cannot be compared to them.
        is_ratio = _is_ratio(quantity_key(row))
        proto_bad = (not is_ratio) and any(abs(v - d) <= PROTO_TOL_M + 1e-12 for d in proto_dims)
        if host_bad:
            q["refused"].append((row, "url host is cyberbotics/webots"))
        elif proto_bad:
            q["refused"].append((row, f"value {v} within {PROTO_TOL_M} m of a Webots PROTO dimension"))
        else:
            q["vals"].append(v)
            q["cited"].append(f"{row['maker']} {row['product']} {row['url']}")
    result = {}
    for quantity, q in by_q.items():
        n = len(q["vals"])
        if n >= N_MIN:
            d = predict(q["vals"], ratio=_is_ratio(quantity))
            d["from"] = "sources"
        else:
            d = prior_for(family, quantity, aliases, class_prior)
            # n stays the predictive's own count (0: nothing was fitted); n_sources says what the table held (live 12-19: the
            # reviewer read "n=0" beside "n 1" as a contradiction)
            d["reason"] = (f"{n} verified source{'s' if n != 1 else ''} (< N_MIN {N_MIN}) cited as evidence, not fitted"
                           if n else "no verified source")
        d["n_sources"] = n
        d["cited"] = q["cited"]
        d["refused"] = q["refused"]
        result[quantity] = d
    return result


def owner_override(mean: float, sd: float, source: str) -> dict:
    """An owner-set size distribution (mean, sd in metres). Its bounds are the 0.999 quantiles of the LOG-NORMAL with MATCHED moments,
    sigma_log^2 = ln(1 + sd^2/mean^2), mu_log = ln(mean) - sigma_log^2/2: positive by construction, the same log-space convention as the
    source-derived bounds (the t is replaced by the normal quantile: the owner's sd is taken as known, there is no sample)."""
    if not (mean > 0.0 and sd > 0.0):
        raise ValueError(f"an owner override needs mean > 0 and sd > 0, got {mean}, {sd}")
    s2 = math.log(1.0 + (sd / mean) ** 2)
    mu, z = math.log(mean) - 0.5 * s2, stats.norm.ppf(BAND_COVERAGE)
    return {"n": 0, "mean": mean, "s": sd, "t_scale": sd, "sd": sd,
            "band_top_999": math.exp(mu + z * math.sqrt(s2)), "band_bottom_999": math.exp(mu - z * math.sqrt(s2)),
            "from": "owner", "owner_source": source}


# Gauss-Hermite nodes for the logit-normal moments. NUMERICAL (not a model choice): 200 nodes integrate the smooth integrand to far below
# the solve tolerance for every feasible (mu, sigma) the solver visits.
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(200)
_GH_W = _GH_W / _GH_W.sum()
_SIGMA_MAX = 8.0   # NUMERICAL: beyond this the logistic is a step on the quadrature grid and the moments are no longer resolved
_SOLVE_XTOL = 1e-15  # NUMERICAL tolerance of the root solves (brentq), far below the 1e-9 round-trip contract


def logit_normal_moments(mu: float, sigma: float) -> tuple[float, float]:
    """(mean, sd) of sigmoid(N(mu, sigma^2)), by Gauss-Hermite quadrature (no closed form exists)."""
    p = 1.0 / (1.0 + np.exp(-(mu + sigma * _GH_X)))
    m = float(_GH_W @ p)
    return m, math.sqrt(max(float(_GH_W @ (p * p)) - m * m, 0.0))


def solve_logit_normal(mean: float, sd: float) -> tuple[float, float]:
    """(mu, sigma) of the logit-normal whose mean and sd are the given ones. METHOD: robust nested 1-D solve. For a fixed sigma the mean is
    strictly increasing in mu, so brentq finds mu(sigma); along that curve (mean held) the sd is increasing in sigma from 0 towards the
    supremum sqrt(mean(1-mean)), so an outer brentq on sigma matches the sd. Quadrature: Gauss-Hermite (logit_normal_moments)."""
    from scipy.optimize import brentq
    def mu_of(sigma):
        return brentq(lambda mu: logit_normal_moments(mu, sigma)[0] - mean, -40.0, 40.0, xtol=_SOLVE_XTOL, rtol=1e-15)
    def sd_gap(sigma):
        return logit_normal_moments(mu_of(sigma), sigma)[1] - sd
    lo, hi = 1e-6, _SIGMA_MAX
    if sd_gap(lo) > 0.0 or sd_gap(hi) < 0.0:
        raise ValueError(f"no logit-normal with mean {mean}, sd {sd} resolvable on sigma in [{lo}, {hi}]")
    s = brentq(sd_gap, lo, hi, xtol=_SOLVE_XTOL, rtol=1e-15)
    return mu_of(s), s


def owner_ratio_override(mean: float, sd: float, source: str) -> dict:
    """An owner-set RATIO distribution on (0,1). Feasible iff 0 < mean < 1 and sd^2 < mean(1-mean) (the largest variance any distribution
    on (0,1) has: a mathematical bound, not a threshold). Bounds are the 0.999 quantiles of the logit-normal with MATCHED moments, inside (0,1)
    by construction. mean and sd are stored as the owner's values."""
    if not (0.0 < mean < 1.0):
        raise ValueError(f"an owner ratio needs 0 < mean < 1, got {mean}")
    if not (sd > 0.0 and sd * sd < mean * (1.0 - mean)):
        raise ValueError(f"an owner ratio needs 0 < sd and sd^2 < mean(1-mean) = {mean * (1.0 - mean)!r} (the largest variance on (0,1)), got sd {sd}")
    mu, sig = solve_logit_normal(mean, sd)
    z = stats.norm.ppf(BAND_COVERAGE)
    sg = lambda x: 1.0 / (1.0 + math.exp(-x))
    return {"n": 0, "mean": mean, "s": sd, "t_scale": sd, "sd": sd,
            "band_top_999": sg(mu + z * sig), "band_bottom_999": sg(mu - z * sig),
            "logit_mu": mu, "logit_sigma": sig, "from": "owner", "owner_source": source}
