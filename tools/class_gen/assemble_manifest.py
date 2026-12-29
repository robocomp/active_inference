"""Assemble a staged object class: manifest + agent config, from a Gemma skeleton and SOURCED numbers.

  python3 -I tools/class_gen/assemble_manifest.py <skeleton.json> <sources.tsv> --out staging/<cls> [--proto-dims m ...]

Every number in the manifest comes from predictive.numbers_for (cited sources, or the family hyperprior, flagged) or from
a reserved structural constant (draft_structure.RESERVED). A skeleton quantity with neither raises, naming it.
Numbers are written with Python repr(float): point decimals, never the locale.
"""
import argparse
import ast
import json
import operator
import re
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import class_knowledge  # noqa: E402
import predictive  # noqa: E402
from draft_structure import RESERVED, _DIV, validate  # noqa: E402
from scipy import stats  # noqa: E402

REPO = HERE.parents[1]
TEMPLATE_CLASS = "toilet"  # the countable agent's config and the box-model constants are copied from here
TOP = "top"   # a hanging class: the height of its highest point above the floor. Its H is then its own vertical size
ENVELOPE = ("H", "w", "d")  # the fitted box: height, width (local X), depth (local Y)
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def slug(cls: str) -> str:
    """Directory / agent / manifest file / node-name form of a class name: [a-z_] only, runs of anything else become one underscore
    ("potted plant" -> "potted_plant"). The skeleton's own "class" may keep the display name (it is only used here and in prose)."""
    return re.sub(r"[^a-z]+", "_", cls.lower()).strip("_")


class AssembleError(Exception):
    def __init__(self, quantity: str, reason: str):
        super().__init__(f"{quantity}: {reason}")
        self.quantity, self.reason = quantity, reason


def _eval(node, env):
    """Numbers resolved from names; only + - * / and unary minus. Anything else raises."""
    if isinstance(node, ast.Expression):
        return _eval(node.body, env)
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left, env), _eval(node.right, env))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval(node.operand, env)
    raise ValueError(f"unsupported expression element {ast.dump(node)}")


def evaluate(expr: str, env: dict[str, float]) -> float:
    """A part field: '{token}' or an expression of tokens. Tokens become identifiers; never eval()."""
    py = re.sub(r"\{([a-z_]+)\}", r"\1", expr)
    return _eval(ast.parse(py.strip(), mode="eval"), env)


def envelope_names(sk: dict) -> dict[str, str]:
    """Which skeleton quantity IS the envelope width / depth (the footprint) and the height.

    Chosen rule, the simpler of the two: the denominator the parts divide by. Every division in a w_f field has the envelope
    width as its denominator (a part's width as a fraction of it), every division in an h_f field the envelope depth. When the
    skeleton has no such division the envelope quantity is the family quantity `w` / `d` itself (parts then use only
    fractions, nothing to contradict). The height is always `H`, the family quantity (z fractions are ratios, never divisions
    by H). Requiring the skeleton to name w/d/H instead would change Task 2's recorded skeleton format and prompt for no
    gain: the parts already say what they divide by. Two different denominators in one field is a gap: raise."""
    out = {"H": "H"}
    for key, field in (("w", "w_f"), ("d", "h_f")):
        den = {b for part in sk["parts"] for _, b in _DIV.findall(part[field])}
        if len(den) > 1:
            raise AssembleError(f"envelope {key}", f"the parts' {field} divide by different quantities {sorted(den)}: "
                                f"cannot tell which is the envelope")
        out[key] = den.pop() if den else key
    return out


def search_names(sk: dict) -> dict[str, str]:
    """find_sources quantity letters (W, D, H) -> the skeleton's envelope quantity names, for the TSV's `quantity` column."""
    en = envelope_names(sk)
    return {"W": en["w"], "D": en["d"], "H": en["H"]}


OWNER_DIR = HERE / "owner_priors"


def resolve_numbers(sk: dict, sources_tsv, proto_dims, owner_dir: Path | None = None,
                    class_prior: dict[str, dict] | None = None) -> dict[str, dict]:
    """numbers_for plus the quantities the sheets did not cover: the envelope names and any token with a family entry, then the OWNER
    overrides (owner_priors/<slug>.toml), which replace a quantity's derived predictive; the derived one is kept under 'source_derived'."""
    nums = predictive.numbers_for(Path(sources_tsv), sk["class"], sk["family"], list(proto_dims),
                                  aliases={v: k for k, v in envelope_names(sk).items()}, class_prior=class_prior)
    hangs = sk["model"]["support"] == "hangs"
    if hangs and class_prior and "top" in class_prior:   # where it is mounted: no product sheet gives it
        nums[TOP] = {**predictive.knowledge_prior(class_prior[TOP]), "reason": "a mounting height, not a product size", "n_sources": 0,
                     "cited": [], "refused": []}
    ov_path = (owner_dir or OWNER_DIR) / f"{slug(sk['class'])}.toml"
    if ov_path.exists():
        with open(ov_path, "rb") as f:
            ov = tomllib.load(f)
        known = set(envelope_names(sk).values()) | {m["quantity"] for m in sk["measurements"]} | ({TOP} if hangs else set())
        for q, e in ov.items():
            if q not in known:
                raise AssembleError(q, f"owner override in {ov_path.name} names no quantity of the skeleton (known: {sorted(known)})")
            if predictive._is_ratio(q):
                if "mean" in e and "sd" in e:
                    mean, sd = float(e["mean"]), float(e["sd"])
                elif "mean_m" in e and "sd_m" in e:
                    print(f"[owner override] WARNING {q}: a RATIO is unitless, the keys mean_m/sd_m (metres) are read as mean/sd; rename them")
                    mean, sd = float(e["mean_m"]), float(e["sd_m"])
                else:
                    raise AssembleError(q, f"owner override in {ov_path.name} for a RATIO needs the keys mean and sd")
                try:
                    d = predictive.owner_ratio_override(mean, sd, str(e["source"]))
                except ValueError as err:
                    raise AssembleError(q, f"owner override in {ov_path.name}: {err}") from err
                unit = "(ratio)"
            else:
                d = predictive.owner_override(float(e["mean_m"]), float(e["sd_m"]), str(e["source"]))
                unit = "m"
            old = nums.get(q)
            d["cited"], d["refused"] = (old["cited"], old["refused"]) if old else ([], [])
            if old:
                d["source_derived"] = {k: old[k] for k in ("n", "mean", "sd", "band_bottom_999", "band_top_999", "from") if k in old}
            nums[q] = d
            print(f"[owner override] {q}: mean {d['mean']!r} sd {d['sd']!r} {unit} ({d['owner_source']}) replaces the source-derived predictive")
    for q in list(envelope_names(sk).values()) + [m["quantity"] for m in sk["measurements"]]:
        if q in nums:
            continue
        try:
            # own name, else the envelope key ("bathtub_width" -> w), else the uninformative part prior (owner 12-19)
            d = predictive.prior_for(sk["family"], q, {v: k for k, v in envelope_names(sk).items()}, class_prior)
        except ValueError as e:
            raise AssembleError(q, f"no sources in the table and no family hyperprior ({e})") from e
        d.update({"reason": "no rows in the sources table", "n_sources": 0, "cited": [], "refused": []})
        nums[q] = d
    if hangs and TOP not in nums:
        raise AssembleError(TOP, "a hanging class needs the height of its top above the floor: no class knowledge and no owner value")
    if sk["model"]["support"] == "rests_on" and not (class_prior or {}).get("stands_on"):
        raise AssembleError("stands_on", "a resting class needs the shares standing on the floor and on unmodelled surfaces: no class knowledge")
    for q, d in nums.items():
        if d["sd"] is None:
            raise AssembleError(q, "predictive sd is not finite")
    return nums


def height_lower_bound(H: dict) -> float:
    """Lower end of the class's height at the SAME chosen 0.999 coverage as the band top (a CHOSEN level, not derived)."""
    if H["from"] == "hyperprior":
        return H["mean"] - H["sd"] * 3 ** 0.5   # uniform over the family range: its lower bound
    if H["from"] == "class_knowledge":
        return H["band_bottom_999"]             # the lower end of the class's stated range
    # FLAG: the BOUND is the log-space predictive quantile exp(m_log - t*scale_log) (predictive.py), positive by construction; the
    # manifest's mean/sd stay the linear PR1c moments. A linear mean - t*scale went to -0.67 m for a wide sample of plants.
    return H["band_bottom_999"]


def _why(q: str, d: dict) -> str:
    if d["from"] == "owner":
        ev = d.get("source_derived")
        return (f"OWNER-SET, not derived: {q} mean {d['mean']!r} sd {d['sd']!r} ({d['owner_source']}); bounds from the matched-moment {'logit-normal' if 'logit_mu' in d else 'log-normal'}"
                + (f". Evidence kept, NOT used: n={ev['n']} sources, mean {ev['mean']!r}, sd {ev['sd']!r}" if ev else ""))
    if d["from"] == "hyperprior":
        return (f"FLAG: family hyperprior {q}: {d['reason']}; range source: {d['hyperprior_source']}")
    if d["from"] == "class_knowledge":
        cited = f"; evidence cited, not fitted: {'; '.join(d['cited'])}" if d.get("cited") else ""
        lo, hi = d["knowledge_range"]
        return (f"FLAG: class prior from model knowledge (not a measurement) {q}: {d['reason']}; the model's mean {d['mean']!r} and sd "
                f"{d['sd']!r}, 0.999 bounds [{d['band_bottom_999']!r}, {d['band_top_999']!r}] from the matched-moment log-normal (the model's "
                f"stated range {lo!r}..{hi!r} is not used as a bound); {d['knowledge_source']}{cited}")
    return (f"n={d['n']} cited sources, Student-t predictive (mean {d['mean']!r}, sd {d['sd']!r}); "
            + "; ".join(d["cited"]))


def _s(text: str) -> str:
    return json.dumps(text, ensure_ascii=True)  # a TOML basic string


def _f(x: float) -> str:
    return repr(float(x))


def wall_prior(class_prior: dict | None) -> tuple[float, str]:
    """P(the back stands against a wall) and its why. The class's own value from model knowledge (owner 12-19: a sofa often stands
    free; the toilet's 0.95 pulled it to walls), else the toilet's value, flagged."""
    w = (class_prior or {}).get("wall")
    if w:
        return float(w["p"]), f"FLAG: P(against a wall) from model knowledge of the class (not measured): {w['source']}"
    return 0.95, "FLAG: uncited convention copied from toilet: P(against a wall)"


# Uncited conventions of a resting class (spec 2026-12-29): the synthetic test cup's values, the same for every class, not measurements.
UNMODELLED_TOP_M, UNMODELLED_TOP_SD_M = 0.80, 0.40   # the top of a surface no agent models
ROOM_AREA_PRIOR_M2 = 20.0                            # read only while the room publishes no area
SWITCH_HAZARD_PER_S = 0.05                           # required by the loader, read by no engine code
SUPPORT_CONTACT_SIGMA_M = 0.005                      # the bottom face against its support's top (etc/config.toml)


def rests_on_block(H: dict, stands: dict) -> str:
    """[model.rests_on]: what the class usually stands on, and the object's own height (its top minus its base)."""
    on = ", ".join(f'"{c}"' for c in class_knowledge.RESTS_ON)
    why = (f"FLAG: floor and unmodelled shares from model knowledge of the class (not measured): {stands['source']}; the rest is shared by the "
           f"furniture of `on` (owner 2026-12-09). FLAG: uncited conventions, the same for every resting class: the unmodelled surface's height and "
           f"spread, the room area used only when the room has none, the switch hazard (unused by the engine). Own height: {_why('H', H)}")
    return (f'[model.rests_on]\non = [{on}]\nfloor_prior = {_f(stands["floor"])}\nunmodelled_prior = {_f(stands["elsewhere"])}\n'
            f'unmodelled_mean_m = {_f(UNMODELLED_TOP_M)}\nunmodelled_sd_m = {_f(UNMODELLED_TOP_SD_M)}\nown_height_mean_m = {_f(H["mean"])}\n'
            f'own_height_sd_m = {_f(H["sd"])}\nroom_area_prior_m2 = {_f(ROOM_AREA_PRIOR_M2)}\nswitch_hazard_per_s = {_f(SWITCH_HAZARD_PER_S)}\n'
            f'from = "nominal"\nwhy = {_s(why)}\n')


def layer_spread(class_prior: dict | None) -> tuple[list[float], str] | None:
    """[shape].layer_spread_m (cx, cy, H, w, h, yaw) and its source, from model knowledge of the class (owner, 2026-12-27); None without it.
    Conventions of the hand-made cards (toilet, sofa): the centre shifts by half the larger difference, on both room axes because the yaw is
    not class knowledge; H and yaw carry no layering."""
    lay = (class_prior or {}).get("layers")
    if not lay:
        return None
    c = 0.5 * max(lay["w"], lay["d"])
    return [c, c, 0.0, lay["w"], lay["d"], 0.0], f"FLAG: model knowledge of the class (not measured): {lay['source']}"


def permanence_family(sk: dict) -> str:
    """The hyperprior table for how often the object moves. The family follows the support, so it cannot tell a bathtub from a chair."""
    return "built_in" if sk["mobility"] == "built_in" else sk["family"]


def build_manifest(sk: dict, nums: dict[str, dict], family_prior: dict, provenance=None,
                   class_prior: dict | None = None) -> tuple[str, list[dict]]:
    cls, support = slug(sk["class"]), sk["model"]["support"]
    env = {**{k: v["mean"] for k, v in nums.items()}, **RESERVED}
    en = envelope_names(sk)
    H, w, d = nums[en["H"]], nums[en["w"]], nums[en["d"]]
    T, tq = (nums[TOP], TOP) if support == "hangs" else (H, en["H"])   # the engine's H is the top above the floor
    if T.get("band_top_999") is None:
        raise AssembleError(tq, "no band top (n too small for a finite predictive)")
    hmin, hsoft = height_lower_bound(T), T["sd"]
    const = f'why = "box-model constant copied from {TEMPLATE_CLASS}"'
    flagged_conv = "FLAG: uncited convention copied from toilet"
    o = []
    o.append(f"# {cls}.concept.toml — STAGED from a skeleton drafted by {_drafted_by(provenance)} and sourced numbers.\n"
             f"# Every number carries its why/source. 'FLAG:' marks a family hyperprior or an uncited convention.\n"
             f"# OWNER-SET (not derived): {', '.join(q for q, d in nums.items() if d['from'] == 'owner') or 'none'}\n"
             f"# Skeleton drafted by: {_drafted_by(provenance)}.\n")
    o.append(f'[concept]\nname = "{cls}"\ngraph_type = "object"\nsubtype = "{cls}"\nagent_id = @AGENT_ID@\n')
    mdl = sk["model"]
    o.append(f'[model]\nshape = "{mdl["shape"]}"\nsupport = "{support}"\nstate = ["cx", "cy", "H", "w", "h", "yaw"]\n'
             f'symmetry = "{mdl["symmetry"]}"\nopens = "{mdl["opens"]}"\n')
    rests = support == "rests_on"
    if rests:   # no span of the class: the base is the top of whatever the object stands on, a belief of each object
        o.append(f'[model.geometry]\nsupport = "rests_on"\nfrom = "nominal"\nwhy = "the base is the top of the surface it stands on; the own height is in [model.rests_on]"\n')
        o.append(rests_on_block(H, class_prior["stands_on"]))
    else:
        o.append(f'[model.geometry]\nsupport = "{support}"\nz_top_m = {_f(T["mean"])}\nextent_m = {_f(H["mean"])}\n'
             + (f'extent_std_m = {_f(H["sd"])}   # the own height is learned per object from extent_m with this spread; without this line it is a constant of the class\n'
                if support == "hangs" else "")
             + f'from = "nominal"\nwhy = {_s((f"own height {en['H']}: " if support == "hangs" else "") + _why(en["H"], H))}\n')
    o.append(f'[prior.footprint]\nkind = "gaussian"\ndims = ["w", "h"]\nmean_m = {_f(w["mean"])}\nstd_m = {_f(w["sd"])}\n'
             f'depth_mean_m = {_f(d["mean"])}\ndepth_std_m = {_f(d["sd"])}\nfrom = "nominal"\n'
             f'why = {_s("width: " + f"w = skeleton quantity {en['w']}: " + _why(en["w"], w) + f" || depth = skeleton quantity {en['d']}: " + _why(en["d"], d))}\n')
    o.append(f'[prior.height]\nkind = "gaussian"\ndims = ["H"]\nmean_m = {_f(T["mean"])}\nstd_m = {_f(T["sd"])}\n'
             f'band_top_m = {_f(T["band_top_999"])}   # compute band at the CHOSEN 0.999 coverage level\nfrom = "nominal"\n'
             f'why = {_s(_why(tq, T))}\n')
    o.append(f'[prior.depth_observability]\nkind = "conditional_precision"\ndim = "h"\nprecision = 20000.0\nobserved_band_m = 0.10\n'
             f'from = "nominal"\nwhy = "sensor-geometry constant, the same on every box card (toilet, bed, nightstand, refrigerator): '
             f'a view whose cloud spreads less than observed_band_m in depth is ONE flat face, so depth is held at the class prior until a '
             f'view spans it; the band is the cloud flatness, not the object size"\n')
    o.append(f'[prior.top]\nkind = "two_sided_anchor"\ndim = "H"\nprecision = 10000.0\nmargin_m = 0.02\n'
             f'target = "observed_robust_top"\nfrom = "nominal"\n{const}\n')
    att = sk["attachment"]
    if att["kind"] == "wall_flush":
        p_wall, wall_why = wall_prior(class_prior)
        o.append(f'[prior.attachment]\nkind = "wall_flush"\nface = "{att["face"]}"\nprecision = 400.0\nreach_m = 0.25\n'
                 f'no_cross_precision = 2000.0\nclass_prior = {_f(p_wall)}\nfrom = "nominal"\n'
                 f'why = {_s(flagged_conv + ": precision, reach, no-cross precision; no stand-off declared (not in the skeleton). class_prior: " + wall_why)}\n')
    else:
        o.append(f'[prior.attachment]\nkind = "none"\nfrom = "nominal"\nwhy = "skeleton: the class stands free of walls"\n')
    if rests:
        o.append('[prior.alignment]\nkind = "none"\nstd_deg = 0.0\nfrom = "nominal"\n'
                 'why = "an object on furniture stands at any angle to the room"\nsource = "spec 2026-12-29 (owner)"\n')
    else:
        o.append(f'[prior.alignment]\nkind = "room_axis"\nfold = {sk["alignment_fold"]}\nstd_deg = 3.0\nfrom = "nominal"\n'
             f'why = "room_axis is emitted for every class: furniture stands square to the walls. The fold is the skeleton own (4 = the yaw is '
             f'only fixed mod 90 degrees, so it never decides front/back; 2 = mod 180); a c2v skeleton must say 4 (validate)"\n'
             f'source = "uncited convention (WD3 flag): 3 deg copied from the toilet manifest; not measured, no source read."\n')
    if sk["clearance_face"] != "none":
        o.append(f'[prior.clearance]\nkind = "facing_free_space"\nface = "{sk["clearance_face"]}"\ngain_nats = 3.0\nfrom = "nominal"\n'
                 f'why = "{flagged_conv}: the gain; the face comes from the skeleton"\n')
    pm, cp = family_prior["permanence"], family_prior["class"]
    o.append(f'[prior.permanence]\nfrom = "nominal"\nmove_rate_per_day = {_f(pm["move_rate_per_day"])}\n'
             f'move_scale_m = {_f(pm["move_scale_m"])}\nmove_scale_rad = {_f(pm["move_scale_rad"])}\n'
             f'source = {_s("FLAG: family hyperprior " + permanence_family(sk) + ".permanence: " + pm["source"])}\n')
    o.append(f'[prior.identity]\nkind = "shape_log_evidence_ratio"\naspect_scale = 0.15\nsize_scale = 0.12\nalt_size_scale = 0.50\n'
             f'height_min_m = {_f(hmin)}\nheight_soft_m = {_f(hsoft)}\nfrom = "nominal"\n'
             f'why = "aspect/size scales: box-model constants copied from {TEMPLATE_CLASS}. height_min_m = the class height prior lower bound '
             f'exp(mean_log - t_(nu,0.999)*scale_log), the log-space predictive bound, positive by construction (hyperprior: uniform lower bound), at the CHOSEN 0.999 coverage; height_soft_m = the height predictive sd (not copied)"\n')
    o.append(f'[prior.class]\nkind = "label_reliability"\np_label_true = {_f(cp["p_label_true"])}\nfrom = "nominal"\n'
             f'why = {_s("FLAG: family hyperprior " + sk["family"] + ".class: " + cp["source"])}\n')
    o.append(f'[prior.explaining_away]\nkind = "known_surface_mixture"\nsource = "room.walls"\nweight = 0.25\nsigma_m = 0.05\n'
             f'one_sided = true\nfrom = "nominal"\n{const}\n')
    o.append(f'[sensing]\nprimary = "zed.masks:{sk["class"]}"\nsecondary = ["lidar3d.helios", "zed.rgb"]\nperipheral = "ricoh.bearing"\n')
    sym = '\nsymmetry = "c2v"' if mdl["symmetry"] == "c2v" else ""
    o.append(f'[shape]\nfrom = "nominal"\nsolid = "parts"{sym}\nwhy = "the parts are the skeleton\'s, with fractions computed from the sourced means"\n'
             + (f"layer_spread_m = [{', '.join(_f(x) for x in ls[0])}]\nlayer_spread_source = {_s(ls[1])}\n" if (ls := layer_spread(class_prior)) else ""))
    parts = []
    for p in sk["parts"]:
        vals = {f: evaluate(p[f], env) for f in ("x_f", "y_f", "w_f", "h_f", "z0_f", "z1_f")}
        parts.append({"name": p["name"], "expr": {f: p[f] for f in vals}, "value": vals})
        why = "; ".join(f"{f} = {p[f]} = {vals[f]!r}" for f in vals)
        lines = "".join(f"{f} = {_f(v)}\n" for f, v in vals.items())
        o.append(f'[[shape.part]]\nname = "{p["name"]}"\n{lines}why = {_s(why)}\n')
    return "\n".join(o), parts


def next_free_agent_id(repo: Path = REPO) -> int:
    """Smallest id above every id taken in the recipe's registry table or in any */etc/*.toml [Agent] id."""
    taken = set()
    recipe = (repo / "CONCEPT_AGENT_RECIPE.md").read_text(encoding="utf-8")
    start = recipe.index("Agent-ID registry")
    for line in recipe[start:].split("### ★ Node type")[0].splitlines():
        if line.startswith("|"):
            taken.update(int(c) for c in re.findall(r"\|\s*(\d+)\s*(?=\|)", line))
    for cfg in repo.glob("*/etc/*.toml"):
        m = re.search(r"^\s*id\s*=\s*(\d+)", cfg.read_text(encoding="utf-8", errors="replace"), re.M)
        if m:
            taken.add(int(m.group(1)))
    return max(taken) + 1


# [Model] keys whose value is the class's own and was tuned on the toilet (and a few Webots-derived): copied, NOT re-derived.
TOILET_TUNED = ("AspectScale", "SizeScale", "PlausHeightPriorGain", "AI2WallReachM", "BirthMinSepM", "FeRef",
                "SingletonInhibition", "FrontDetectEnabled", "RecallPiMove", "AI2PriorSizeStd", "AI2AngLeverM", "MaxStepM",
                "FootprintMomentPrecision", "ExistenceVerifySurprise", "ExistenceVerifyGain")


def agent_config(cls: str, agent_id: int, tied: dict[str, float], repo: Path = REPO, label: str | None = None) -> str:
    """etc/config.toml: the countable binary's config. A generated class is the ALWAYS-countable kind (nightstand, bed, toilet):
    bin/<agent> links to countable_concept and concept_agents.sh launches it with etc/config.toml; etc/countable.toml is only for
    the COUNTABLE_AGENTS (hood, fridge) that also keep a legacy binary. Keys tied to the manifest are set from it; every other
    class-tuned [Model] key keeps the toilet's value with a comment line above it saying so."""
    text = (repo / f"{TEMPLATE_CLASS}_concept" / "etc" / "config.toml").read_text(encoding="utf-8")
    t = TEMPLATE_CLASS
    subs = [(r'^(id\s*=\s*)\d+', rf"\g<1>{agent_id}"),
            (rf'^(name\s*=\s*)"{t}_concept"', rf'\g<1>"{cls}_concept"'),
            (rf'^(nodes\s*=\s*)\[.*?\]', rf'\g<1>["{cls}_concept {agent_id}", "{cls}_*"]'),
            (rf'^(Class\s*=\s*)"{t}"', rf'\g<1>"{cls}"'),
            (rf'/tmp/round_{t}\.xyz', f"/tmp/round_{cls}.xyz"),
            # off is the toilet's own exception; every other class that births by itself has it on (live 12-28: off = born and removed 93 times)
            (r'^OneQuestion\s*=.*$', "OneQuestion = true   # explain before birth, as in the other classes (spec 2026-12-26 one-question §4.1)")]
    for pat, rep in subs:
        text, n = re.subn(pat, rep, text, count=1, flags=re.M)
        if n != 1:
            raise AssembleError("config.toml", f"template line not found: {pat}")
    out = [f"# {cls}_concept/etc/config.toml — STAGED from {t}_concept/etc/config.toml by assemble_manifest.py.\n"
           f"# Keys marked 'FROM MANIFEST' were rewritten from {cls}.concept.toml; keys marked 'COPIED FROM {t.upper()}' were NOT re-derived.\n"]
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z0-9_]+)\s*=", line)
        key = m.group(1) if m else None
        if key in tied:
            out.append(f"# FROM MANIFEST ({cls}.concept.toml): {key}")
            line = re.sub(r"^([A-Za-z0-9_]+\s*=\s*)\S+", lambda mm: mm.group(1) + _f(tied[key]), line)
            line = re.sub(r"\s+#.*$", "", line)
        elif key in TOILET_TUNED:
            out.append(f"# COPIED FROM {t.upper()}, NOT re-derived for {cls}: {key} (toilet-tuned; the owner reviews it)")
        out.append(line)
        if key == "Class":   # Class is the slug (manifest file, node prefix, subtype); Label is the exact retina mask label the agent claims
            out.append(f'Label = "{label or cls}"   # the retina mask label (display name, with its spaces); Class above is the slug')
    return "\n".join(out) + "\n"


def _drafted_by(prov) -> str:
    prov = prov or {}
    who = prov.get("drafted_by", "gemma4:26b")
    if who == "gemma4:26b" or "gemma_attempts" not in prov:   # drafted directly (Gemma, or Claude with --llm claude)
        return who
    return f"gemma4:26b | {who} (fallback after {prov.get('gemma_attempts', '?')} Gemma attempts)"


def review(sk, nums, parts, agent_id, provenance=None, class_prior=None) -> str:
    L = [f"# REVIEW — staged class `{sk['class']}` (family {sk['family']}, agent id {agent_id})\n",
         f"Structure drafted by: {_drafted_by(provenance)}\n",
         f"Skeleton: support {sk['model']['support']}, shape {sk['model']['shape']}, opens {sk['model']['opens']}, "
         f"attachment {sk['attachment']['kind']}, alignment fold {sk['alignment_fold']}, clearance {sk['clearance_face']}.\n",
         "## Numbers\n", "| quantity | n fitted | sources found | mean | sd | band top | from |", "|---|---|---|---|---|---|---|"]
    label = {"hyperprior": "**FLAG: family hyperprior**", "owner": "**OWNER-SET, not derived**",
             "class_knowledge": "**FLAG: class prior from model knowledge**"}
    for q, d in nums.items():
        top = _f(d["band_top_999"]) if d["band_top_999"] is not None else "-"
        L.append(f"| {q} | {d['n']} | {d.get('n_sources', d['n'])} | {_f(d['mean'])} | {_f(d['sd'])} | {top} | "
                 f"{label.get(d['from'], 'sources')} |")
    if sk["model"]["support"] == "hangs":
        L.append(f"\nHangs on a wall: {TOP} is the height of its highest point above the floor, H its own vertical size. Each object's own height is learned, "
                 "from the typical one and its spread, like its top, width, depth and place.")
    if sk["model"]["support"] == "rests_on":
        st = class_prior["stands_on"]
        L.append(f"\nRests on other objects: H is its own height. Prior share on the floor {_f(st['floor'])}, on a surface no agent models "
                 f"{_f(st['elsewhere'])}, the rest on {', '.join(class_knowledge.RESTS_ON)}; model knowledge, not measured. {st['source']}")
    L.append("\n## Refused sources\n")
    ref = [(q, r) for q, d in nums.items() for r in d["refused"]]
    L += [f"- {q}: {r[0].get('maker')} {r[0].get('product')} — {r[1]}" for q, r in ref] or ["- none"]
    L.append("\n## Parts (fractions of the envelope, from the sourced means)\n")
    for p in parts:
        L.append(f"- {p['name']}: " + ", ".join(f"{f} = {p['expr'][f]} = {v:.4f}" for f, v in p["value"].items()))
    ls = layer_spread(class_prior)
    L.append("\n## Layer spread\n\n" + (f"- [shape].layer_spread_m: model knowledge, not measured: {ls[0]}. {ls[1]}\n" if ls else
                                       "- No [shape].layer_spread_m: the card is refused without it.\n"))
    return "\n".join(L) + "\n"


def notes(sk) -> str:
    """For the developer, kept on this machine: the draft's own words (they may repeat what the picture shows) and the files of this project."""
    return (f"# NOTES — staged class `{sk['class']}`, not sent to the reviewer\n\n## The draft's rationale\n\n{sk['rationale']}\n"
             "\n## Not generated / copied from toilet (owner to review)\n"
             "- No wall stand-off in the manifest (the skeleton has none), the attachment, clearance and alignment numbers are "
             "uncited conventions copied from toilet.\n"
             "- [prior.permanence], [prior.class]: family hyperprior, uncited conventions.\n"
             "- etc/config.toml is the toilet's config renamed (name, id, [Owns], [Concept] Class); only that file is written: a generated class is "
             "always-countable like nightstand/bed/toilet (concept_agents.sh launches bin/<agent> with etc/config.toml; countable.toml is only for "
             "COUNTABLE_AGENTS). etc/object_priors.toml is NOT staged: no code reads it (grep: no reader in countable_concept or the launcher). "
             "Keys tied to the manifest (footprint, height, birth, select band, identity height) are "
             "rewritten, marked 'FROM MANIFEST'. Toilet-tuned keys (SizeScale, AI2WallReachM, BirthMinSepM, ...) are kept and "
             "marked 'COPIED FROM TOILET' on the line above.\n")


def assemble(skeleton, sources_tsv, out_dir, proto_dims=(), agent_id=None, provenance=None, owner_dir=None,
             class_prior: dict[str, dict] | None = None) -> Path:
    sk = validate(skeleton if isinstance(skeleton, dict) else json.loads(Path(skeleton).read_text(encoding="utf-8")))
    nums = resolve_numbers(sk, sources_tsv, proto_dims, owner_dir, class_prior)
    with open(HERE / "family_hyperpriors.toml", "rb") as f:
        hp = tomllib.load(f)
    try:
        family_prior = {"permanence": hp[permanence_family(sk)]["permanence"], "class": hp[sk["family"]]["class"]}
    except KeyError as k:
        raise AssembleError(f"{sk['family']}.{k.args[0]}", "no family prior in family_hyperpriors.toml") from k
    agent_id = next_free_agent_id() if agent_id is None else agent_id
    text, parts = build_manifest(sk, nums, family_prior, provenance, class_prior)
    cls = slug(sk["class"])
    out = Path(out_dir)
    (out / "etc").mkdir(parents=True, exist_ok=True)
    manifest = out / f"{cls}.concept.toml"
    manifest.write_text(text.replace("@AGENT_ID@", str(agent_id)), encoding="utf-8")
    en = envelope_names(sk)
    W, D, H = nums[en["w"]], nums[en["d"]], nums[TOP if sk["model"]["support"] == "hangs" else en["H"]]
    tied = {"AI2PriorFootprintM": W["mean"], "AI2PriorFootprintStd": W["sd"], "AI2PriorDepthM": D["mean"],
            "AI2PriorDepthStd": D["sd"], "AI2PriorHeightM": H["mean"], "AI2PriorHeightStd": H["sd"],
            "BirthWidthM": W["mean"], "BirthDepthM": D["mean"], "BirthHeightM": H["mean"], "SelectBandTopM": H["band_top_999"],
            "HeightPlausibleMin": height_lower_bound(H), "HeightSoft": H["sd"], "RoomAxisStdDeg": 3.0}
    if sk["attachment"]["kind"] == "wall_flush":
        tied["WallFlushPrior"] = wall_prior(class_prior)[0]   # the config value IS the manifest's class_prior
    rests = sk["model"]["support"] == "rests_on"
    if rests:   # two of them stand side by side (cups): the smaller side, below which two bodies overlap, not the toilet's half metre
        tied |= {"RoomAxisStdDeg": 0.0, "BirthMinSepM": min(W["mean"], D["mean"])}
    if rests or sk["model"]["symmetry"] == "c2v":   # no back face: the toilet's wall terms would tell the yaw modes apart (symmetric_config_violation)
        tied |= {"WallFlushPrior": 0.0, "AI2WallPrecision": 0.0, "WallNoCrossPrecision": 0.0}
    config = agent_config(cls, agent_id, tied, label=sk["class"])
    if rests:
        config, n = re.subn(r"^\[Model\][^\n]*\n", lambda m: m.group(0) + f"SupportContactSigmaM = {_f(SUPPORT_CONTACT_SIGMA_M)}   # FLAG: uncited "
                            "convention: the contact between the object's underside and its support's top (m)\n", config, count=1, flags=re.M)
        if n != 1:
            raise AssembleError("config.toml", "no [Model] table for SupportContactSigmaM")
    (out / "etc" / "config.toml").write_text(config, encoding="utf-8")
    # the Webots-refusal (predictive.py: PROTO_TOL_M) runs only when proto dims are passed: record which, so "it ran" is provable
    refusal = {"webots_refusal": {"proto_dims_m": list(proto_dims)} if proto_dims else "not run"}
    (out / "numbers.json").write_text(json.dumps({**refusal, **nums}, indent=2, default=str) + "\n", encoding="utf-8")
    (out / "REVIEW.md").write_text(review(sk, nums, parts, agent_id, provenance, class_prior), encoding="utf-8")
    (out / "NOTES.md").write_text(notes(sk), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("skeleton")
    ap.add_argument("sources")
    ap.add_argument("--out", required=True)
    ap.add_argument("--proto-dims", type=float, nargs="*", default=[])
    ap.add_argument("--agent-id", type=int)
    ap.add_argument("--class-prior", type=Path, help="the class's sizes from model knowledge (class_prior.json, class_knowledge.py)")
    a = ap.parse_args(argv)
    pp = Path(a.skeleton).with_suffix(".provenance.json")  # written by draft_structure's CLI next to the skeleton
    cp = json.loads(a.class_prior.read_text(encoding="utf-8")) if a.class_prior else None
    prov = json.loads(pp.read_text(encoding="utf-8")) if pp.exists() else None
    print(f"wrote {assemble(a.skeleton, a.sources, a.out, a.proto_dims, a.agent_id, prov, class_prior=cp)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssembleError as e:
        print(f"AssembleError {e}", file=sys.stderr)
        sys.exit(2)
