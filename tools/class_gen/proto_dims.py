"""Print every numeric size/height/radius field value (metres) in a Webots PROTO, for the refusal check.

Usage: python3 -I proto_dims.py <ProtoName>
Searches the Webots asset cache (by content, both versions), $WEBOTS_HOME/projects/** (default /usr/local/webots), ~/.cache/Cyberbotics/** and
webots-shadow/protos/**. Never reads anything under a 'heldout' path.
"""
import ast
import operator
import os
import re
import sys
from pathlib import Path

FIELD = re.compile(r"^[ \t]*(?:field\s+SF\w+\s+)?(size|height|radius)\b[ \t]+(.*)$", re.M)
NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
TEMPLATE = re.compile(r"%<=(.*?)>%")
FIELDREF = re.compile(r"fields\.(\w+)\.value")
# PROTO header:  field SFFloat scale 1   (numeric scalar defaults only)
HDR_FIELD = re.compile(r"^[ \t]*field\s+SF(?:Float|Int32)\s+(\w+)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\b", re.M)
# header comment such as "# A potted tree (0.3 x 0.3 x 1.3 m)."
COMMENT_DIMS = re.compile(r"^#.*\(\s*(\d*\.?\d+(?:\s*[xX\u00d7]\s*\d*\.?\d+)+)\s*m\s*\)", re.M)
COORD = re.compile(r"geometry\s+IndexedFaceSet\s*\{\s*coord\s+Coordinate\s*\{\s*point\s*\[([^\]]*)\]")
# the real PottedTree point list carries trailing junk (values ~ +-1590); only vertices that coordIndex
# references are geometry, so the bounding box is taken over those.
COORD_INDEX = re.compile(r"coordIndex\s*\[([^\]]*)\]")

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _safe_eval(node, env):
    """Only numbers, + - * / and unary +/-. Anything else (incl. ** and names) raises ValueError."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left, env), _safe_eval(node.right, env))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _safe_eval(node.operand, env)
        return -v if isinstance(node.op, ast.USub) else v
    raise ValueError(f"unsupported expression element {ast.dump(node)}")


def _arith(expr: str, defaults: dict[str, float]) -> float:
    """Evaluate a template expression; fields.X.value takes X's declared header default, else ValueError."""
    def sub(m):
        if m.group(1) not in defaults:
            raise ValueError(f"template references field {m.group(1)!r} with no numeric default in the PROTO header")
        return repr(defaults[m.group(1)])
    return _safe_eval(ast.parse(FIELDREF.sub(sub, expr).strip(), mode="eval"), {})


ASSETS = Path.home() / ".cache/Cyberbotics/Webots/assets"  # R2025a: one sha1-named file per EXTERNPROTO url


def roots() -> list[Path]:
    home = Path(os.environ.get("WEBOTS_HOME", "/usr/local/webots"))
    return [home / "projects", Path.home() / ".cache/Cyberbotics",
            Path.home() / "robocomp/components/webots-shadow/protos"]


def find_by_content(name: str, directory: Path) -> list[Path]:
    """Files in directory whose text has a '^PROTO <name>' line (the cache names files by hash)."""
    pat = re.compile(rf"^PROTO\s+{re.escape(name)}\b", re.M)
    if not directory.is_dir():
        return []
    hits = []
    for p in directory.iterdir():
        if p.is_file() and "heldout" not in p.parts and p.stat().st_size < 4_000_000:
            with open(p, "rb") as f:
                head = f.read(4_000_000).decode("utf-8", "replace")
            if pat.search(head):
                hits.append(p)
    return hits


def find(name: str, assets: Path = ASSETS) -> list[Path]:
    hits = find_by_content(name, assets)
    for r in roots():
        if r.is_dir():
            hits += [p for p in r.rglob(f"{name}.proto") if "heldout" not in p.parts]
    return hits


def dims(path: Path) -> list[float]:
    """Field values + header-comment '(A x B x C m)' + IndexedFaceSet bounding-box extents (x scale)."""
    text = path.read_text(errors="replace")
    defaults = {k: float(v) for k, v in HDR_FIELD.findall(text)}
    out = []
    for m in FIELD.finditer(text):
        rest = m.group(2).split("#")[0]
        out += [_arith(t, defaults) for t in TEMPLATE.findall(rest)]
        out += [float(x) for x in NUM.findall(TEMPLATE.sub(" ", rest))]  # float() on point-decimal text
    for m in COMMENT_DIMS.finditer(text):
        out += [float(x) for x in NUM.findall(m.group(1))]
    k = defaults.get("scale", 1.0)  # a PROTO `scale` field multiplies the mesh
    starts = [m.start() for m in COORD.finditer(text)] + [len(text)]
    for m, end in zip(COORD.finditer(text), starts[1:]):
        v = [float(x) for x in NUM.findall(m.group(1))]
        pts = [v[i:i + 3] for i in range(0, len(v) // 3 * 3, 3)]
        ci = COORD_INDEX.search(text, m.end(), end)
        if ci:
            used = {int(x) for x in re.findall(r"\d+", ci.group(1))}
            pts = [pts[i] for i in sorted(used) if i < len(pts)]
        for axis in range(3):
            if pts:
                out.append((max(p[axis] for p in pts) - min(p[axis] for p in pts)) * k)
    return out


if __name__ == "__main__":
    paths = find(sys.argv[1])
    if not paths:
        print(f"no PROTO named {sys.argv[1]} found under {[str(r) for r in roots()]}", file=sys.stderr)
        sys.exit(1)
    for p in paths:
        print(f"# {p}")
    for v in sorted({v for p in paths for v in dims(p)}):
        print(f"{v:.4f}")  # union over all versions
