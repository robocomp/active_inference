"""The size prior of a class from model knowledge (owner 12-19): ask Claude for the typical outer size of the class itself.

Used where the cited sources are short of predictive.N_MIN, BEFORE the family hyperprior: a sofa's own typical range beats a
floor-furniture range pooled over wardrobes and bookcases (live 12-19: that pool gave a sofa 1.41 m tall). It is knowledge, not a
measurement; predictive.knowledge_prior turns it into a flagged prior whose spread is its whole stated range.

PRIVACY (ruling 11, as in draft_structure): the prompt carries the class LABEL only. The VLM's description of the one object in
front of the robot never reaches Claude, and the prior stays generic to the class (owner: priors generic, not tuned to the graded object).

Cached per staged card (class_prior.json), so every review round reads the same prior.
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
                         "p_against_wall": {"type": "number"}, "wall_note": {"type": "string"}},
          "required": ["width", "depth", "height", "note", "p_against_wall", "wall_note"], "additionalProperties": False}
# the envelope keys of the family hyperpriors (predictive.ENVELOPE_KEYS)
KEYS = {"width": "w", "depth": "d", "height": "H"}


def prompt(cls: str) -> str:
    return (f"A home robot builds a prior over the size of household objects of the class '{cls.replace('_', ' ')}'. "
            "Give the typical overall OUTER dimensions of this class across its common household variants, in metres: "
            "width = the longer horizontal side as it normally stands (for seating, along the back), depth = the other horizontal side "
            "(front to back), height = from the floor or supporting surface to its highest point. For each give the mean, the "
            "standard deviation across those variants, and a plausible min-max range (not one particular product). "
            "The robot models the object as ONE rectangular box, so describe only the variants a single box fits; leave out "
            "L-shaped, sectional, corner or attached-extension forms and any piece not normally found in a home. "
            "Use 'note' to say briefly which variants the numbers cover. "
            "Also give p_against_wall: the probability that an object of this class, in the room where it is normally found, stands "
            "with its back flush against a room wall (rather than free-standing in the room), and say why in 'wall_note'. JSON only.")


def validate(reply: dict) -> dict[str, dict]:
    out = {}
    for name, key in KEYS.items():
        e = reply[name]
        mean, sd, lo, hi = (float(e[k]) for k in ("mean", "sd", "min", "max"))
        if not (0.0 < lo < mean < hi and sd > 0.0):
            raise ValueError(f"class prior {name}: needs 0 < min < mean < max and sd > 0, got {e}")
        out[key] = {"mean": mean, "sd": sd, "min": lo, "max": hi,
                    "source": f"{claude_fallback.CLAUDE_MODEL} asked for the class's typical size by its label alone; "
                              f"note: {str(reply.get('note', ''))[:300]}"}
    p = float(reply["p_against_wall"])
    if not 0.0 < p < 1.0:
        raise ValueError(f"class prior p_against_wall must be in (0, 1), got {p}")
    out["wall"] = {"p": p, "source": f"{claude_fallback.CLAUDE_MODEL} asked by the class label alone; note: "
                                      f"{str(reply.get('wall_note', ''))[:300]}"}
    return out


def class_size_prior(cls: str, cache: Path | None = None, client=None, log_path=None) -> dict[str, dict]:
    """{"w"|"d"|"H": {mean, sd, min, max, source}}. Reads `cache` if it exists, else asks Claude once and writes it."""
    if cache is not None and Path(cache).exists():
        return json.loads(Path(cache).read_text(encoding="utf-8"))
    out = validate(json.loads(claude_fallback.claude_chat(prompt(cls), SCHEMA, client=client, log_path=log_path)))
    if cache is not None:
        Path(cache).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(class_size_prior(sys.argv[1]), indent=2))
