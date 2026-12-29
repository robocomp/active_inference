"""Draft a new class's manifest STRUCTURE (no numbers) with the local Gemma.

Output is a skeleton JSON (skeleton_schema.json). Numbers come later from sourced spec sheets (predictive.py),
never from the model: every part fraction is a placeholder "{quantity}" or a ratio of quantities.
Quantity names that are unitless ratios must contain "_over_" or end in "_ratio" (predictive.py relies on it).
"""
import argparse
import ast
import json
import random
import re
import subprocess
import sys
import tomllib
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMA_PATH = HERE / "skeleton_schema.json"
MANIFEST_DIR = HERE.parents[1] / "common" / "concept_manifest"
CONFIG = HERE.parents[1] / "language_agent" / "etc" / "config.toml"
OLLAMA = "http://localhost:11434"
MODEL = "gemma4:26b"
EXAMPLE_CLASSES = ["toilet", "chair", "bed", "nightstand", "refrigerator", "hood", "table"]
MAX_REPAIRS = 2  # re-asks with the validator's message; a design choice, not a fitted value
RETINA_MIN_AGE_S = 60  # owner GPU-order ruling 12-08: retina loads its models first; Gemma waits for it

# One placeholder token is {name}; an expression combines tokens with + - * / and parentheses. No digits outside braces.
_TOKEN = r"\{[a-z_]+\}"
# An operand may carry ONE unary minus (before a token or a parenthesis); `--{x}` and numerals stay rejected.
_PRE = r"(?:-?\s*\(\s*)*-?\s*"
_EXPR = re.compile(rf"^\s*{_PRE}{_TOKEN}(\s*\))*(\s*[-+*/]\s*{_PRE}{_TOKEN}(\s*\))*)*\s*$")
# Reserved structural tokens: part-field values that are NOT measurable. Task 3 maps them to constants with this table.
# Convention of the manifests ([[shape.part]]): x_f/y_f are the part CENTRE's offset from the envelope centre as a
# fraction of the envelope (toilet.concept.toml: x_f = 0.0 is centred, a back-anchored tank is y_f = 0.5 - h_f/2);
# w_f/h_f are the part's size as a fraction of the envelope; z0_f/z1_f are heights as fractions of the envelope height.
RESERVED: dict[str, float] = {
    "zero": 0.0,    # the envelope floor (z0_f), or no offset
    "full": 1.0,    # the whole envelope extent (w_f, h_f, z1_f = the top)
    "centre": 0.0,  # x_f/y_f: the part is centred on the envelope (offset 0, NOT 0.5)
    "half": 0.5,    # e.g. a back-anchored part: y_f = "{half}*({full}-{tank_d}/{depth})" = 0.5 - h_f/2
}
# Digits are forbidden in every field a script reads (enums, placeholders, quantity identifiers), except alignment_fold.
# Free text ("meaning", "rationale") is never consumed numerically, so digits there are allowed.
_IDENT = re.compile(r"[a-z_]+")
_DIV = re.compile(r"\{([A-Za-z_]+)\}\s*/\s*\{([A-Za-z_]+)\}")
_PART_FIELDS = ("x_f", "y_f", "w_f", "h_f", "z0_f", "z1_f")
# The supports a staged manifest can be LOADED with (countable_config.cpp + what assemble_manifest writes): see validate().
ASSEMBLED_SUPPORTS = ("floor_anchored", "hangs", "rests_on")


class SkeletonError(Exception):
    def __init__(self, field: str, reason: str):
        super().__init__(f"{field}: {reason}")
        self.field, self.reason = field, reason


def _enum(d, key, allowed, path):
    if not isinstance(d, dict) or key not in d:
        raise SkeletonError(f"{path}.{key}", "missing")
    if d[key] not in allowed or isinstance(d[key], bool):
        raise SkeletonError(f"{path}.{key}", f"{d[key]!r} not in {allowed}")


def _no_extra_keys(node, schema: dict, path: str) -> None:
    """Reject keys the schema does not list (skeleton_schema.json is the single source of the allowed keys)."""
    if isinstance(node, dict) and schema.get("type") == "object":
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            for k in node:
                if k not in props:
                    raise SkeletonError(f"{path}.{k}" if path else k, f"unknown key {k!r} (not in skeleton_schema.json)")
        for k, sub in props.items():
            if k in node:
                _no_extra_keys(node[k], sub, f"{path}.{k}" if path else k)
    elif isinstance(node, list) and schema.get("type") == "array":
        for i, item in enumerate(node):
            _no_extra_keys(item, schema.get("items", {}), f"{path}[{i}]")


def validate(sk) -> dict:
    if not isinstance(sk, dict):
        raise SkeletonError("<root>", "not an object")
    _no_extra_keys(sk, json.loads(SCHEMA_PATH.read_text()), "")
    for k in ("class", "family", "mobility", "model", "attachment", "alignment_fold", "clearance_face", "parts",
              "measurements", "rationale"):
        if k not in sk:
            raise SkeletonError(k, "missing")
    if not isinstance(sk["class"], str) or not sk["class"]:
        raise SkeletonError("class", "must be a non-empty string")
    _enum(sk, "family", ["floor_furniture", "on_furniture", "floor_plant", "wall_mounted"], "")
    _enum(sk, "mobility", ["movable", "built_in"], "")
    m = sk["model"]
    _enum(m, "shape", ["solid_box", "hollow_plate"], "model")
    _enum(m, "support", ["floor_anchored", "leg_supported", "hangs", "rests_on", "counter_top", "resolved"], "model")
    if m["support"] not in ASSEMBLED_SUPPORTS:
        # countable_config.cpp refuses at load what it does not model ("countable_concept models floor_anchored, hangs and rests_on
        # only"; counter_top retired by OF1); assemble_manifest writes a loadable manifest for each of the three: hangs on a wall since 12-28
        # ([model.geometry] extent_m below the top), rests_on since 12-29 ([model.rests_on]: what the class usually stands on).
        raise SkeletonError("model.support", f"{m['support']!r}: the countable engine loads floor_anchored, hangs and rests_on only "
                            "(an object whose legs stand on the floor is floor_anchored; "
                            "the parts carry the legs)")
    if (m["support"] == "hangs") != (sk["family"] == "wall_mounted"):
        raise SkeletonError("model.support", "support hangs if and only if family wall_mounted")
    if (m["support"] == "rests_on") != (sk["family"] == "on_furniture"):
        raise SkeletonError("model.support", "support rests_on if and only if family on_furniture")
    _enum(m, "symmetry", ["none", "c2v"], "model")
    _enum(m, "opens", ["front", "none"], "model")
    a = sk["attachment"]
    _enum(a, "kind", ["wall_flush", "none"], "attachment")
    _enum(a, "face", ["back", "none"], "attachment")
    if (a["kind"] == "none") != (a["face"] == "none"):
        raise SkeletonError("attachment", "kind none if and only if face none")
    if m["support"] == "hangs" and a["kind"] != "wall_flush":
        raise SkeletonError("attachment", "a wall_mounted object has its back flush with the wall: wall_flush/back")
    if m["support"] == "rests_on" and a["kind"] != "none":
        raise SkeletonError("attachment", "an object that rests on furniture is not attached to a wall: none/none")
    if type(sk["alignment_fold"]) is not int or sk["alignment_fold"] not in (2, 4):
        raise SkeletonError("alignment_fold", "must be the integer 2 or 4")
    if sk["clearance_face"] not in ("front", "none"):
        raise SkeletonError("clearance_face", "must be front or none")
    if m["symmetry"] == "c2v":
        # countable_config.cpp symmetric_config_violation: a c2v class has no front and no back, so no term may read one
        # (wall flush / stand-off on the +y face, the front cue, the fronted approach). The room-axis term of the engine is
        # 4-fold (countable_belief.h), which is invariant under c2v; a 2-fold alignment is not an engine term at all.
        if a["kind"] != "none":
            raise SkeletonError("attachment", "a c2v class has no back face: attachment must be none/none (symmetric_config_violation)")
        if sk["clearance_face"] != "none" or m["opens"] != "none":
            raise SkeletonError("clearance_face", "a c2v class has no front: clearance_face and opens must be none")
        if sk["alignment_fold"] != 4:
            raise SkeletonError("alignment_fold", "a c2v class must declare alignment_fold 4 (the engine's room-axis term is 4-fold, "
                                "invariant under c2v)")
    if not isinstance(sk["rationale"], str):
        raise SkeletonError("rationale", "must be a string")

    ms = sk["measurements"]
    if not isinstance(ms, list) or not ms:
        raise SkeletonError("measurements", "must be a non-empty list")
    names = set()
    for i, q in enumerate(ms):
        p = f"measurements[{i}]"
        if not isinstance(q, dict):
            raise SkeletonError(p, "not an object")
        for k in ("quantity", "meaning", "used_by"):
            if k not in q:
                raise SkeletonError(f"{p}.{k}", "missing")
        if not isinstance(q["quantity"], str) or not _IDENT.fullmatch(q["quantity"]):
            raise SkeletonError(f"{p}.quantity", "must be an identifier of [a-z_] only (no digits, no braces)")
        if q["quantity"] in RESERVED:
            raise SkeletonError(f"{p}.quantity", f"{q['quantity']!r} is a reserved token")
        if q["quantity"] in names:
            raise SkeletonError(f"{p}.quantity", f"duplicate quantity {q['quantity']!r}")
        if not isinstance(q["meaning"], str):
            raise SkeletonError(f"{p}.meaning", "must be a string")
        if not isinstance(q["used_by"], list) or not all(isinstance(u, str) for u in q["used_by"]):
            raise SkeletonError(f"{p}.used_by", "must be a list of strings")
        names.add(q["quantity"])

    ps = sk["parts"]
    if not isinstance(ps, list) or not ps:
        raise SkeletonError("parts", "must be a non-empty list")
    part_names, used, fraction, absolute = set(), set(), {}, {}
    for i, part in enumerate(ps):
        p = f"parts[{i}]"
        if not isinstance(part, dict):
            raise SkeletonError(p, "not an object")
        if not isinstance(part.get("name"), str) or not _IDENT.fullmatch(part["name"]):
            raise SkeletonError(f"{p}.name", "must be an identifier of [a-z_] only")
        if part["name"] in part_names:
            raise SkeletonError(f"{p}.name", f"duplicate part {part['name']!r}")
        part_names.add(part["name"])
        for f in _PART_FIELDS:
            if f not in part:
                raise SkeletonError(f"{p}.{f}", "missing")
            v = part[f]
            if not isinstance(v, str):
                raise SkeletonError(f"{p}.{f}", f"numbers are not allowed, got {v!r}")
            if not _EXPR.match(v):
                raise SkeletonError(f"{p}.{f}", f"not a placeholder or ratio of placeholders: {v!r}")
            try:  # same path assemble_manifest.evaluate uses: catches unbalanced parentheses the regex lets through
                ast.parse(re.sub(r"\{([a-z_]+)\}", r"\1", v).strip(), mode="eval")
            except SyntaxError as e:
                raise SkeletonError(f"{p}.{f}", f"not a well-formed expression (unbalanced parentheses?): {v!r}") from e
            toks = re.findall(r"\{([^}]*)\}", v)
            for t in toks:
                if t not in names and t not in RESERVED:
                    raise SkeletonError(f"{p}.{f}", f"placeholder {{{t}}} is neither reserved nor in measurements")
                used.add(t)
            # Dimensional rule (predictive.py skips the PROTO match for ratio-named quantities): the two operands of
            # a division are sizes in metres; any other measured token is a fraction of the envelope.
            div = {t for pair in _DIV.findall(v) for t in pair}
            for t in toks:
                if t in RESERVED:
                    continue
                (absolute if t in div else fraction).setdefault(t, f"{p}.{f}")
    for t, where in fraction.items():
        if not (t.endswith("_ratio") or "_over_" in t):
            raise SkeletonError(where, f"{t!r} is a fraction of the envelope, so its name must contain _over_ or end in _ratio")
    for t, where in absolute.items():
        if t.endswith("_ratio") or "_over_" in t:
            raise SkeletonError(where, f"{t!r} is a size in metres (division operand), so its name must not look like a ratio")
    for i, q in enumerate(ms):
        if q["quantity"] not in used:
            raise SkeletonError(f"measurements[{i}].quantity", f"{q['quantity']!r} is never used by a part: delete it from measurements, or use it in a part field")
        for u in q["used_by"]:
            if u not in part_names:
                raise SkeletonError(f"measurements[{i}].used_by", f"{u!r} is not a part")
    if m["symmetry"] == "c2v" and not _parts_invariant_c2v(ps, names):
        raise SkeletonError("model.symmetry", 'c2v but the parts are not invariant under (x,y,w,h) -> (-x,-y,w,h) and (y,-x,h,w) '
                            "(shape_parts.h parts_invariant_c2v): centre every part (x_f and y_f = {centre}) and give every part "
                            "w_f and h_f the SAME expression over ONE envelope quantity (the same placeholder for width and depth)")
    return sk


def eval_fraction(expr: str, env: dict) -> float:
    """A part field with its placeholders replaced by numbers (+ - * / and unary minus only)."""
    def ev(n):
        if isinstance(n, ast.Expression): return ev(n.body)
        if isinstance(n, ast.Name): return env[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub): return -ev(n.operand)
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add): return a + b
            if isinstance(n.op, ast.Sub): return a - b
            if isinstance(n.op, ast.Mult): return a * b
            if isinstance(n.op, ast.Div): return a / b
        raise ValueError("unsupported element")
    return ev(ast.parse(re.sub(r"\{([a-z_]+)\}", r"\1", expr).strip(), mode="eval"))


def _parts_invariant_c2v(parts, measured) -> bool:
    """Mirror of shape_parts.h parts_invariant_c2v: every part's image under r_pi (-x,-y,w,h) and swap∘r_pi/2 (y,-x,h,w) must be
    a part of the set, EXACT equality of the declared fields. The engine compares numbers; here a field is a function of the
    measured quantities, so two fields are equal iff they agree at several independent random assignments (distinct
    placeholders get unrelated values, so 'pot_w/env_w' versus 'pot_w/env_d' correctly differ)."""
    rng = random.Random(0)
    envs = [{**{k: v for k, v in RESERVED.items()}, **{q: rng.uniform(0.3, 2.0) for q in measured}} for _ in range(3)]
    key = lambda part: tuple(tuple(eval_fraction(part[f], e) for f in _PART_FIELDS) for e in envs)
    def img(part, kind):
        out = []
        for row in key(part):
            x, y, w, h, z0, z1 = row
            out.append((-x, -y, w, h, z0, z1) if kind == "r" else (y, -x, h, w, z0, z1))
        return tuple(out)
    # NUMERICAL TOLERANCE (not a model threshold): the engine compares the parsed doubles with ==; here two expressions are compared at
    # random placeholder values, where equal algebra can differ in the last bits (a+b+c vs c+b+a). 1e-9 relative is ~7 orders above
    # double rounding and far below any real difference between distinct expressions.
    close = lambda a, b: all(abs(u - v) <= 1e-9 * max(1.0, abs(u), abs(v)) for ra, rb in zip(a, b) for u, v in zip(ra, rb))
    keys = [key(p) for p in parts]
    return all(any(close(img(p, k), kk) for kk in keys) for p in parts for k in ("r", "s"))


def _structure_only(text: str) -> str:
    """Drop comments and prose keys, mask numeric values: the examples teach structure, not numbers."""
    out = []
    for line in text.splitlines():
        s = line.split("#", 1)[0].rstrip() if not line.lstrip().startswith('"') else line
        if not s.strip():
            continue
        if re.match(r"\s*(why|source|[a-z_]*_source|[a-z_]*_why)\s*=", s):
            continue
        if re.match(r"\s*[A-Za-z_.]+\s*=\s*\[?\s*-?[0-9]", s):
            s = re.sub(r"=\s*\[?.*$", "= <n>", s)
        out.append(s)
    return "\n".join(out)


def build_prompt(cls: str, examples: list[Path], context: str | None = None) -> str:
    schema = SCHEMA_PATH.read_text()
    ex = "\n\n".join(f"### {p.name}\n{_structure_only(p.read_text())}" for p in examples)
    return f"""You design the STRUCTURE of a manifest for a new object class "{cls}" in a robot's countable-object engine.
Output ONE JSON object that follows this JSON schema exactly:
{schema}

Rules:
- Write NO numbers anywhere, except "alignment_fold" (2 or 4).
- Each part describes a box inside the object's envelope as fractions of the envelope. Every x_f, y_f, w_f, h_f, z0_f, z1_f
  is a placeholder string such as "{{bowl_top_over_h}}", or an expression of placeholders such as "{{tank_d}}/{{depth}}".
  Never write a literal number, not even 0 or 1. Structural values that nobody measures use RESERVED tokens, which must NOT
  appear in "measurements": "{{zero}}" = 0 (the envelope floor), "{{full}}" = 1 (the whole extent, the envelope top),
  "{{centre}}" = 0 (x_f / y_f: the part is centred on the envelope), "{{half}}" = 0.5.
  x_f / y_f are the part centre's offset from the envelope centre and are NEGATIVE when the part lies on the negative side of the centre, e.g. forward of it for y_f (write a leading minus, e.g. "-{{half}}*{{part_d}}/{{depth}}"); a part anchored to the back has
  y_f = "{{half}}*({{full}}-{{part_d}}/{{depth}})". w_f, h_f, z0_f, z1_f are fractions of the envelope.
- FIELD MEANINGS (get these right; earlier drafts did not):
  * Envelope = the object's bounding box: width (local x), depth (local y), height (z). Part fields are fractions of it.
  * x_f, y_f = the part CENTRE's offset from the envelope centre, as a fraction of the width / of the depth. +y points toward the
    BACK face, so a part toward the front has NEGATIVE y_f; x_f is the same along the width (local +x), negative on the -x side.
  * w_f = part width / envelope width. h_f = part DEPTH / envelope depth (h_f is NOT a height).
  * z0_f, z1_f = the part's bottom and top heights over the envelope height (0 = floor, 1 = envelope top).
  * model.symmetry: "none" = the object has a front (a back and sides that differ); "c2v" = no front and no labelled sides: the
    object looks the same after a 90 degree and after a 180 degree turn, so the agent folds its yaw (a round pot, a table). A
    "c2v" skeleton must satisfy ALL of: attachment kind and face "none", opens "none", clearance_face "none", alignment_fold 4,
    and every part centred (x_f and y_f = "{{centre}}") with w_f and h_f the SAME expression over ONE envelope quantity (the
    same placeholder for the envelope width and depth, e.g. "{{pot_d}}/{{footprint}}" for both). Otherwise it is rejected.
    alignment_fold = 4 means the yaw is known mod 90 degrees against the room axes; 2 (mod 180) is only for "none".
  * family follows SUPPORT: "floor_furniture" stands on the floor as furniture, "on_furniture" rests on top of other furniture
    (support "rests_on", attachment none/none; its envelope height is its own size, z 0 = its underside),
    "floor_plant" is a plant standing on the floor, "wall_mounted" hangs on a wall with nothing under it (support "hangs", attachment
    wall_flush/back; its envelope height is its own size from its lowest to its highest point, z 0 = its lower edge). Do not pick the family from the object's category alone.
  * mobility: "built_in" = plumbed in, wired in or fixed to the building, so it only moves in a renovation; "movable" = people can
    rearrange it. It decides how often the robot expects the object to have moved.
- Naming: a measured quantity used on its own in a part field is a fraction and its name must contain "_over_" or end in
  "_ratio" (e.g. "bowl_top_over_h"). The two operands of a division are sizes in metres and their names must NOT look like
  ratios. Identifiers use only lowercase letters and underscores (no digits).
- In "measurements", "quantity" is the bare identifier WITHOUT braces (e.g. "tank_d"); only parts use braces.
- Every non-reserved placeholder must appear in "measurements" with its meaning and the parts that use it (used_by names
  real parts), and every measurement must be used by a part.
- Choose family, mobility, support, symmetry, opens, attachment and clearance_face from the object's physical nature.
- Every placeholder keeps its braces: "{{pot_w}}/{{pot_h}}" is valid, "pot_w/pot_h" is not.
- "measurements" lists ONLY quantities that literally appear inside braces in a part field, and every one of them must.
  A size such as the pot width is listed only if some part writes "{{...}}" with exactly that name.
- "rationale": two sentences at most.
""" + (f"""
Context about this object, from an earlier description and reviewer objections (use it to choose the structure; it carries no numbers):
{context}
""" if context else "") + (f"""
Existing manifests, structure only (numbers masked), for reference of the conventions:
{ex}
""" if examples else "")


def _find_num_ctx() -> int:
    return int(tomllib.loads(CONFIG.read_text())["LLM"]["num_ctx"])


def wait_for_retina(run=subprocess.run, sleep=time.sleep) -> None:
    """Never call Gemma while a fleet is starting: wait while `retina` is younger than RETINA_MIN_AGE_S.
    `run` (subprocess.run-like) and `sleep` are injectable for offline tests."""
    while True:
        pids = run(["pgrep", "-x", "retina"], capture_output=True, text=True).stdout.split()
        ages = []
        for pid in pids:
            e = run(["ps", "-o", "etimes=", "-p", pid], capture_output=True, text=True).stdout.strip()
            if e.isdigit():
                ages.append(int(e))
        if not ages or min(ages) >= RETINA_MIN_AGE_S:
            return
        sleep(RETINA_MIN_AGE_S - min(ages) + 1)


def ollama_chat(prompt: str, url: str = OLLAMA, model: str = MODEL) -> str:
    body = {"model": model, "stream": False, # think=False: with thinking on, a 262144-ctx structured call ran past 15 min without a reply.
            "think": False, "format": json.loads(SCHEMA_PATH.read_text()),
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "num_ctx": _find_num_ctx()}}
    req = urllib.request.Request(f"{url}/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())["message"]["content"]


def parse_and_validate(text: str) -> dict:
    try:
        sk = json.loads(text)
    except json.JSONDecodeError as e:
        raise SkeletonError("<json>", f"reply is not JSON: {e}") from e
    return validate(sk)


def draft_structure(cls: str, examples: list[Path] | None = None, chat=None, wait=None, fallback=None,
                    raw_log: Path | None = None, context: str | None = None, objections: list[str] | None = None,
                    ollama_url: str = OLLAMA, model: str = MODEL) -> tuple[dict, dict]:
    """`fallback(prompt, schema) -> str` (shaped like claude_fallback.claude_chat) is called ONCE, with the prompt WITHOUT the description (label + objections only),
    only after 1 + MAX_REPAIRS rejected Gemma attempts; its text goes through the same parse_and_validate. Returns (skeleton, provenance):
    the skeleton is exactly what validate() accepted (strict, no extra keys); provenance is
    {"drafted_by": ..., "gemma_attempts": n} and lives outside it. raw_log: append every attempt's prompt and RAW reply there (JSONL),
    accepted or not, so the model's own words are kept beside the validated skeleton."""
    if examples is None:
        examples = [MANIFEST_DIR / f"{c}.concept.toml" for c in EXAMPLE_CLASSES if c != cls]
    obj_text = "\n".join(f"Reviewer objection (structure): {o}" for o in objections or []) or None
    # PRIVACY (ruling 11): `context` is the VLM's free-text description. It may go to the local Gemma only; the Claude
    # fallback prompt is built from the label and the reviewer objections alone.
    prompt = build_prompt(cls, examples, "\n".join(x for x in (context, obj_text) if x) or None)
    claude_prompt = build_prompt(cls, examples, obj_text)
    if chat is None:
        (wait or wait_for_retina)()
        chat = ollama_chat if (ollama_url, model) == (OLLAMA, MODEL) else (lambda q: ollama_chat(q, ollama_url, model))
    last = prev = None
    for attempt in range(1, 2 + MAX_REPAIRS):
        p = prompt if last is None else (
            prompt + f"\nYour previous answer was:\n{prev}\nIt was rejected: {last}\n"
            "Change ONLY what the rejection names (add the missing measurement, fix the name or the braces) and answer with the whole corrected JSON.")
        try:
            prev = chat(p)
            if raw_log is not None:
                with open(raw_log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"model": model, "attempt": attempt, "prompt": p, "reply": prev}) + "\n")
            sk = parse_and_validate(prev)
            if sk["class"] != cls:
                raise SkeletonError("class", f"{sk['class']!r} != requested {cls!r}")
            return sk, {"drafted_by": model}
        except SkeletonError as e:
            last = e
    if fallback is None:
        raise last
    sk = parse_and_validate(fallback(claude_prompt, json.loads(SCHEMA_PATH.read_text())))
    if sk["class"] != cls:
        raise SkeletonError("class", f"{sk['class']!r} != requested {cls!r}")
    return sk, {"drafted_by": "claude-opus-5-5", "gemma_attempts": 1 + MAX_REPAIRS}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cls")
    ap.add_argument("--out", required=True)
    ap.add_argument("--claude-fallback", action="store_true",
                    help="after the Gemma attempts fail, ask Claude once (needs the anthropic SDK and a credential)")
    ap.add_argument("--no-examples", action="store_true",
                    help="BLIND: feed no existing manifest to the prompt (card bench 12-17: the schema and the rules only)")
    ap.add_argument("--raw-log", default=None, help="append every attempt's prompt and raw reply to this JSONL file")
    ap.add_argument("--context-file", default=None, help="text (a description, reviewer objections) added to the prompt")
    a = ap.parse_args(argv)
    fb = None
    if a.claude_fallback:
        import functools
        sys.path.insert(0, str(HERE))
        import claude_fallback
        fb = functools.partial(claude_fallback.claude_chat,
                               log_path=HERE.parents[1] / "staging" / a.cls / "fallback_log.jsonl")
    sk, prov = draft_structure(a.cls, [] if a.no_examples else None, fallback=fb,
                               raw_log=Path(a.raw_log) if a.raw_log else None,
                               context=Path(a.context_file).read_text(encoding="utf-8") if a.context_file else None)
    if a.no_examples:
        prov["examples"] = "none (--no-examples: blind to the hand manifests)"
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(sk, f, indent=2)
        f.write("\n")
    prov_path = out.with_suffix(".provenance.json")
    prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} and {prov_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SkeletonError as e:
        print(f"SkeletonError {e}", file=sys.stderr)
        sys.exit(2)
