"""Claude review of a staged concept card: structure, sources, numbers.

Sends ONLY the card (<cls>.concept.toml), numbers.json, REVIEW.md and the sources TSV, each labelled by basename.
etc/config.toml, other files and absolute paths never leave the machine.
"""
import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claude_fallback import claude_chat  # noqa: E402

STEPS = ("structure", "sources", "numbers")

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
- numbers: are the priors physically sane for this class.
Reply with JSON {approve, objections:[{step, text}]}, step one of structure|sources|numbers. Approve only if you
have no objection. Never propose a replacement number; just say what is wrong.
OWNER RULING (12-19): when a class has fewer cited sources than the card needs, a size prior from MODEL KNOWLEDGE of the class (flagged
"class prior from model knowledge" in the card) is an accepted basis. Its lack of citations alone is not an objection; still judge
whether its numbers are physically sane for the class. The files follow."""

BOX_ONLY_NOTE = """THIS IS A BOX-ONLY TEST CARD (the owner ran it with --box-only on purpose). Its parts were replaced by ONE solid box
over the whole envelope; the rationale still describes the drafted parts. Do NOT object to the single box, to the parts the
rationale names, or to the solid box filling the seat or any open volume: that is the test. Judge the envelope (width, depth,
height) sources and numbers, and anything else that is physically wrong for the class."""


@dataclass
class Objection:
    step: str
    text: str


@dataclass
class Review:
    approve: bool
    objections: list[Objection]


def _payload(staged_dir: Path, sources_tsv: Path, box_only: bool = False) -> str:
    cards = sorted(Path(staged_dir).glob("*.concept.toml"))
    if len(cards) != 1:
        raise FileNotFoundError(f"expected exactly one *.concept.toml in the staged dir, found {len(cards)}")
    files = [cards[0], Path(staged_dir) / "numbers.json", Path(staged_dir) / "REVIEW.md", Path(sources_tsv)]
    parts = [INSTRUCTIONS] + ([BOX_ONLY_NOTE] if box_only else [])
    for f in files:
        parts.append(f"=== {f.name} ===\n{f.read_text(encoding='utf-8')}")
    return "\n\n".join(parts)


def review(staged_dir: Path, sources_tsv: Path, client=None, log_path=None, box_only: bool = False) -> Review:
    reply = json.loads(claude_chat(_payload(staged_dir, sources_tsv, box_only), SCHEMA, client=client, log_path=log_path))
    objs = []
    for o in reply["objections"]:
        if o["step"] not in STEPS:
            raise ValueError(f"unknown review step {o['step']!r}; expected one of {STEPS}")
        objs.append(Objection(o["step"], o["text"]))
    return Review(bool(reply["approve"]) and not objs, objs)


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
