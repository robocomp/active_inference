"""Claude review of a staged concept card: structure, sources, numbers. A doubt about the typical size is kept but does not block.

Sends ONLY the card (<cls>.concept.toml), numbers.json, REVIEW.md and the sources TSV, each labelled by basename.
NOTES.md (the draft's rationale, this project's files), etc/config.toml, other files and absolute paths never leave the machine.
"""
import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claude_fallback import claude_chat  # noqa: E402

STEPS = ("structure", "sources", "numbers", "size")
NOT_BLOCKING = "size"   # owner 2026-12-28: the developer hears it in the validation question and judges it

SCHEMA = {
    "type": "object",
    "properties": {
        "approve": {"type": "boolean"},
        "objections": {"type": "array", "items": {
            "type": "object",
            "properties": {"step": {"type": "string", "enum": list(STEPS)}, "text": {"type": "string"}},
            "required": ["step", "text"], "additionalProperties": False}},
    },
    "required": ["approve", "objections"], "additionalProperties": False,
}

INSTRUCTIONS = """You review a generated object-concept card for a robot's world model. Check three things:
- structure: are the parts and joints plausible for this class of object;
- sources: do the quoted sources actually support the numbers in the card;
- numbers: are the priors other than the typical size physically sane for this class.
A fourth step is only a remark:
- size: you doubt the typical width, depth or height, or its spread. It does not block the card: the developer reads it when the robot
  asks for validation. Write it as one plain sentence for a person, with the size in metres, and no file or field names. A size marked
  OWNER-SET was given by the developer: do not remark on it.
Reply with JSON {approve, objections:[{step, text}]}, step one of structure|sources|numbers|size. Approve only if you
have no objection other than size. Never propose a replacement number; just say what is wrong.
OWNER RULING (12-19): when a class has fewer cited sources than the card needs, a size prior from MODEL KNOWLEDGE of the class (flagged
"class prior from model knowledge" in the card) is an accepted basis. Its lack of citations alone is not an objection; still judge
whether its numbers are physically sane for the class (a doubt about the typical size is step size).
OWNER RULING (2026-12-27): [shape].layer_spread_m may also come from model knowledge, flagged. And when REVIEW.md says the parts were
replaced by one solid box, that is the rule for parts without sourced sizes: do not object to the single box or to the box filling an open volume. Judge the envelope and anything else that is physically wrong for the class.
The files follow."""

@dataclass
class Objection:
    step: str
    text: str


@dataclass
class Review:
    approve: bool
    objections: list[Objection]


def _payload(staged_dir: Path, sources_tsv: Path) -> str:
    cards = sorted(Path(staged_dir).glob("*.concept.toml"))
    if len(cards) != 1:
        raise FileNotFoundError(f"expected exactly one *.concept.toml in the staged dir, found {len(cards)}")
    files = [cards[0], Path(staged_dir) / "numbers.json", Path(staged_dir) / "REVIEW.md", Path(sources_tsv)]
    parts = [INSTRUCTIONS]
    for f in files:
        parts.append(f"=== {f.name} ===\n{f.read_text(encoding='utf-8')}")
    return "\n\n".join(parts)


def review(staged_dir: Path, sources_tsv: Path, client=None, log_path=None) -> Review:
    reply = json.loads(claude_chat(_payload(staged_dir, sources_tsv), SCHEMA, client=client, log_path=log_path))
    objs = []
    for o in reply["objections"]:
        if o["step"] not in STEPS:
            raise ValueError(f"unknown review step {o['step']!r}; expected one of {STEPS}")
        objs.append(Objection(o["step"], o["text"]))
    blocking = [o for o in objs if o.step != NOT_BLOCKING]
    # a refusal whose only reasons are size remarks is an approval; a refusal without any reason is not
    return Review(not blocking and (bool(reply["approve"]) or bool(objs)), objs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("staged_dir", type=Path)
    ap.add_argument("sources_tsv", type=Path)
    ap.add_argument("--log", type=Path)
    a = ap.parse_args(argv)
    r = review(a.staged_dir, a.sources_tsv, log_path=a.log)
    print(json.dumps(asdict(r), indent=2))
    return 0 if r.approve else 1


if __name__ == "__main__":
    sys.exit(main())
