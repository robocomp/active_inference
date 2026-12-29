"""The size prior of a class from model knowledge (owner 12-19): ask Claude for the typical outer size of the class itself.

Used where the cited sources are short of predictive.N_MIN, BEFORE the family hyperprior: a sofa's own typical range beats a
floor-furniture range pooled over wardrobes and bookcases (live 12-19: that pool gave a sofa 1.41 m tall). It is knowledge, not a
measurement; predictive.knowledge_prior turns it into a flagged prior whose spread is its whole stated range.

PRIVACY (ruling 11, as in draft_structure): the prompt carries the class LABEL only, and in a later round the reviewer's objections to the card. The VLM's description of the one object in
front of the robot never reaches Claude, and the prior stays generic to the class (owner: priors generic, not tuned to the graded object).

Cached per staged card (class_prior.json), so every review round reads the same prior until a "numbers" objection reopens the question.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claude_fallback  # noqa: E402

DIM = {"type": "object",
       "properties": {k: {"type": "number"} for k in ("mean", "sd", "min", "max")},
       "required": ["mean", "sd", "min", "max"], "additionalProperties": False}
SCHEMA = {"type": "object",
          "properties": {"width": DIM, "depth": DIM, "height": DIM, "note": {"type": "string"},
                         "p_against_wall": {"type": "number"}, "wall_note": {"type": "string"},
                         "layers": {"type": "object", "properties": {"width": {"type": "number"}, "depth": {"type": "number"},
                                                                     "note": {"type": "string"}},
                                    "required": ["width", "depth", "note"], "additionalProperties": False}},
          "required": ["width", "depth", "height", "note", "p_against_wall", "wall_note", "layers"], "additionalProperties": False}


# The furniture whose agents publish a top the engine can rest an object on (owner, 2026-12-09). A desk is a kind of table (owner, 12-29); the
# engine drops a class without nodes, so its name costs nothing.
RESTS_ON = ("table", "cabinet", "nightstand", "desk")
STANDS = {"type": "object", "properties": {"floor": {"type": "number"}, "elsewhere": {"type": "number"}, "note": {"type": "string"}},
          "required": ["floor", "elsewhere", "note"], "additionalProperties": False}
EXTRA = {"hangs": ("top", DIM), "rests_on": ("stands_on", STANDS)}   # what one support is asked beyond the sizes


def schema(support: str = "floor_anchored") -> dict:
    """A class that hangs on a wall is also asked for the height of its top above the floor (12-28), one that rests on furniture for the share
    of such objects standing on the floor and on a surface no agent models (12-29)."""
    if support not in EXTRA:
        return SCHEMA
    k, v = EXTRA[support]
    return {**SCHEMA, "properties": {**SCHEMA["properties"], k: v}, "required": [*SCHEMA["required"], k]}


# the envelope keys of the family hyperpriors (predictive.ENVELOPE_KEYS)
KEYS = {"width": "w", "depth": "d", "height": "H"}


def prompt(cls: str, objections: list[str] = (), support: str = "floor_anchored") -> str:
    height = ("height = its own vertical size, from its lowest to its highest point (NOT its height above the floor), 'top' = the height of its "
              "highest point above the floor when it is mounted as it normally is" if support == "hangs" else
              "height = its own vertical size, from its underside to its highest point (NOT its height above the floor)" if support == "rests_on" else
              "height = from the floor or supporting surface to its highest point")
    again = ("A reviewer objected to a card built on an earlier answer to this question. Judge each objection, and correct the numbers where it is "
             "right: " + " | ".join(objections) + " ") if objections else ""
    stands = ("Also give 'stands_on': of all objects of this class in homes, the fraction whose support is the floor itself ('floor'), and the "
              f"fraction resting on something that is neither the floor nor a {', '.join(RESTS_ON[:-1])} or {RESTS_ON[-1]} ('elsewhere': shelves, "
              "window sills, appliances, worktops without a cabinet, other furniture). Both are strictly between 0 and 1 and their sum is below 1; "
              "say why in its 'note'. ") if support == "rests_on" else ""
    return (f"A home robot builds a prior over the size of household objects of the class '{cls.replace('_', ' ')}'. "
            "Give the typical overall OUTER dimensions of this class across its common household variants, in metres: "
            "width = the longer horizontal side as it normally stands (for seating, along the back), depth = the other horizontal side "
            f"(front to back), {height}. For each give the mean, the "
            "standard deviation across those variants, and a plausible min-max range (not one particular product). "
            "The robot models the object as ONE rectangular box, so describe only the variants a single box fits; leave out "
            "L-shaped, sectional, corner or attached-extension forms and any piece not normally found in a home. "
            "Use 'note' to say briefly which variants the numbers cover. "
            "Also give p_against_wall: the probability that an object of this class, in the room where it is normally found, stands "
            "with its back flush against a room wall (rather than free-standing in the room), and say why in 'wall_note'. "
            "Last, 'layers': a real object is not exactly its box. Its sides have layers at different distances from the box's faces "
            "(a tank wider than its bowl, a top that overhangs its base, armrests outside a seat). Give in metres the "
            "typical difference in overall width, and in overall depth, between the outermost layer and the innermost one that a "
            "sensor looking at the object from the side or the front would measure as its surface (0 when the side is one flat "
            "face), and name the layers in 'note'. " + stands + again + "JSON only.")


def _line(text) -> str:
    """The whole text on one line: the review reads it, and refused a card whose note was cut (12-28)."""
    return " ".join(str(text).split())


def validate(reply: dict, support: str = "floor_anchored") -> dict[str, dict]:
    out, hangs = {}, support == "hangs"
    for name, key in {**KEYS, **({"top": "top"} if hangs else {})}.items():
        e = reply[name]
        mean, sd, lo, hi = (float(e[k]) for k in ("mean", "sd", "min", "max"))
        if not (0.0 < lo < mean < hi and sd > 0.0):
            raise ValueError(f"class prior {name}: needs 0 < min < mean < max and sd > 0, got {e}")
        out[key] = {"mean": mean, "sd": sd, "min": lo, "max": hi,
                    "source": f"{claude_fallback.CLAUDE_MODEL} asked for the class's typical size by its label alone; "
                              f"note: {_line(reply.get('note', ''))}"}
    if hangs and not out["top"]["mean"] > out["H"]["mean"]:
        raise ValueError(f"class prior top {out['top']['mean']}: a hanging object of height {out['H']['mean']} would reach below the floor")
    p = float(reply["p_against_wall"])
    if not 0.0 < p < 1.0:
        raise ValueError(f"class prior p_against_wall must be in (0, 1), got {p}")
    out["wall"] = {"p": p, "source": f"{claude_fallback.CLAUDE_MODEL} asked by the class label alone; note: "
                                      f"{_line(reply.get('wall_note', ''))}"}
    if support == "rests_on":
        e = reply["stands_on"]
        floor, other = float(e["floor"]), float(e["elsewhere"])
        if not (floor > 0.0 and other > 0.0 and floor + other < 1.0):   # also refuses NaN; a zero would forbid the support for ever
            raise ValueError(f"class prior stands_on: needs floor > 0, elsewhere > 0 and their sum < 1, got {e}")
        out["stands_on"] = {"floor": floor, "elsewhere": other,
                            "source": f"{claude_fallback.CLAUDE_MODEL} asked by the class label alone; note: {_line(e['note'])}"}
    if "layers" in reply:   # absent only in replies older than 2026-12-27: no spread is invented, and the installer refuses the card
        e = reply["layers"]
        lay = {"w": float(e["width"]), "d": float(e["depth"])}
        for k, v in lay.items():
            if not 0.0 <= v < out[k]["mean"]:   # also refuses NaN
                raise ValueError(f"class prior layers {k}: needs 0 <= difference < the mean size {out[k]['mean']}, got {v}")
        out["layers"] = {**lay, "source": f"{claude_fallback.CLAUDE_MODEL} asked by the class label alone; layers: {_line(e['note'])}"}
    return out


def class_size_prior(cls: str, cache: Path | None = None, client=None, log_path=None, objections: list[str] = (),
                     support: str = "floor_anchored") -> dict[str, dict]:
    """{"w"|"d"|"H"[|"top"|"stands_on"]: {mean, sd, min, max, source}}. Reads `cache` if it answers the question, else asks Claude once and writes it."""
    if cache is not None and Path(cache).exists():
        kept = json.loads(Path(cache).read_text(encoding="utf-8"))
        if all((k in kept) == (support == s) for s, (k, _) in EXTRA.items()):   # the draft can change its support between review rounds: "height" then means another thing
            return kept
    out = validate(json.loads(claude_fallback.claude_chat(prompt(cls, objections, support), schema(support), client=client,
                                                          log_path=log_path)), support)
    if cache is not None:
        Path(cache).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(class_size_prior(sys.argv[1]), indent=2))
