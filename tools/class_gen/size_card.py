"""A GENERATED class card that supplies only the sourceable SIZE priors (card bench 12-17, owner amendment, option 1).

    python3 -I tools/class_gen/size_card.py HAND_MANIFEST SOURCES.tsv --out CARD.toml [--numbers NUMBERS.json] [--proto-dims m ...]

The language-agent pipeline's skeletons ask for part quantities no spec sheet publishes (leg sections, compartment depths), so the owner
ruled that the generated card supplies only what >= N_MIN web sources give: the overall width (w), depth (d) and height (H), and the
seat-top proportion (seat_top_over_h, a ratio per product) where the hand card declares that [[shape.proportion]]. Every other line is
copied from the hand card unchanged. The numbers are predictive.py's (the PR1c Student-t predictive, the PROTO-equality refusal):
  [prior.footprint] mean_m / std_m = w, depth_mean_m / depth_std_m = d;  [prior.height] mean_m / std_m / band_top_m = H
  (band_top_m = the log-space 0.999 predictive bound, predictive.py); [[shape.proportion]] seat_top lo / hi = mean -+ sqrt(3) sd, the
  uniform with the predictive's mean and variance (shape_parts.h carries a proportion as mean (lo+hi)/2, variance (hi-lo)^2/12).
A quantity with fewer than N_MIN sources is REFUSED (no family-hyperprior fallback: the amendment requires sources).
"""
import argparse
import json
import math
import re
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import predictive  # noqa: E402


class CardError(Exception):
    pass


def _toml(text: str) -> dict:
    return tomllib.loads(text)


def _f(x: float) -> str:
    return repr(float(x))


def _cite(q: str, d: dict) -> str:
    return (f"GENERATED (card bench 12-17, size priors only): {q} n={d['n']} web sources, Student-t predictive mean {d['mean']!r} sd "
            f"{d['sd']!r}; " + "; ".join(d["cited"]))


def numbers(sources_tsv, proto_dims) -> dict:
    rows = predictive._read(Path(sources_tsv))
    by_q: dict[str, dict] = {}
    for _, row, v in rows:
        q = by_q.setdefault(row["quantity"], {"vals": [], "cited": [], "refused": []})
        host = (re.sub(r"^https?://", "", row.get("url", "")).split("/")[0]).lower()
        is_ratio = predictive._is_ratio(row["quantity"])
        if any(h in host for h in predictive.REFUSED_HOSTS):
            q["refused"].append((row["maker"] + " " + row["product"], "url host is cyberbotics/webots"))
        elif not is_ratio and any(abs(v - d) <= predictive.PROTO_TOL_M + 1e-12 for d in proto_dims):
            q["refused"].append((row["maker"] + " " + row["product"], f"value {v} within {predictive.PROTO_TOL_M} m of a Webots PROTO dimension"))
        else:
            q["vals"].append(v)
            q["cited"].append(f"{row['maker']} {row['product']} {row['url']}")
    out = {}
    for quantity, q in by_q.items():
        if len(q["vals"]) < predictive.N_MIN:
            raise CardError(f"{quantity}: {len(q['vals'])} usable sources < N_MIN {predictive.N_MIN} (refused: {q['refused']}); "
                            "the size-only card takes no hyperprior")
        d = predictive.predict(q["vals"], ratio=predictive._is_ratio(quantity))
        d.update(cited=q["cited"], refused=q["refused"], values=q["vals"])
        out[quantity] = d
    for need in ("w", "d", "H"):
        if need not in out:
            raise CardError(f"{need}: no rows in the sources table")
    return out


def _set_block(lines: list[str], header: str, values: dict[str, str], name: str | None = None) -> None:
    """Within the table `header` (the [[array]] entry whose name = `name`, if given), set each key's value (keeping a trailing comment's
    absence: the old comment is dropped, the value changed); a key not present is inserted after the last key line of the block."""
    starts = [i for i, l in enumerate(lines) if l.strip() == header]
    if name is not None:
        starts = [i for i in starts if any(re.match(rf'\s*name\s*=\s*"{re.escape(name)}"', lines[j])
                                           for j in range(i + 1, _end(lines, i)))]
    if len(starts) != 1:
        raise CardError(f"{header}{'' if name is None else ' ' + name}: found {len(starts)} blocks in the hand card")
    i0 = starts[0]
    i1 = _end(lines, i0)
    last_key = i0
    for k, v in values.items():
        hit = [j for j in range(i0 + 1, i1) if re.match(rf"\s*{re.escape(k)}\s*=", lines[j])]
        if len(hit) > 1:
            raise CardError(f"{header}.{k}: declared twice")
        if hit:
            if '"""' in lines[hit[0]]:
                raise CardError(f"{header}.{k}: a multi-line string cannot be replaced")
            lines[hit[0]] = f"{k} = {v}"
            last_key = max(last_key, hit[0])
        else:
            last = max(j for j in range(i0, i1) if j == i0 or re.match(r"\s*[A-Za-z_]+\s*=", lines[j]))
            lines.insert(last + 1, f"{k} = {v}")
            i1 += 1


def _end(lines: list[str], i0: int) -> int:
    for j in range(i0 + 1, len(lines)):
        if lines[j].lstrip().startswith("["):
            return j
    return len(lines)


def build(hand_text: str, sources_tsv, proto_dims=()) -> tuple[str, dict]:
    nums = numbers(sources_tsv, proto_dims)
    lines = hand_text.splitlines()
    w, d, H = nums["w"], nums["d"], nums["H"]
    js = lambda s: json.dumps(s, ensure_ascii=True)
    _set_block(lines, "[prior.footprint]", {"mean_m": _f(w["mean"]), "std_m": _f(w["sd"]), "depth_mean_m": _f(d["mean"]),
                                            "depth_std_m": _f(d["sd"]),
                                            "source": js(_cite("w", w) + " || " + _cite("d", d))})
    _set_block(lines, "[prior.height]", {"mean_m": _f(H["mean"]), "std_m": _f(H["sd"]), "band_top_m": _f(H["band_top_999"]),
                                         "source": js(_cite("H", H) + "; band_top_m = the log-space 0.999 predictive bound (predictive.py)")})
    if "seat_top_over_h" in nums:
        s = nums["seat_top_over_h"]
        lo, hi = s["mean"] - math.sqrt(3) * s["sd"], s["mean"] + math.sqrt(3) * s["sd"]
        _set_block(lines, "[[shape.proportion]]", {"lo": _f(lo), "hi": _f(hi),
                                                    "source": js(_cite("seat_top_over_h", s) + "; lo/hi = mean -+ sqrt(3) sd (the uniform "
                                                                 "with the predictive's mean and variance, shape_parts.h)")},
                   name="seat_top")
    text = ("# GENERATED CARD (card bench 12-17, owner amendment option 1): the hand card with ONLY its size priors ([prior.footprint], "
            "[prior.height]" + (", [[shape.proportion]] seat_top" if "seat_top_over_h" in nums else "")
            + ") replaced from web sources by tools/class_gen/size_card.py. Every other line is the hand card's.\n"
            + "\n".join(lines) + "\n")
    _toml(text)   # it must still parse
    return text, nums


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("hand")
    ap.add_argument("sources")
    ap.add_argument("--out", required=True)
    ap.add_argument("--numbers")
    ap.add_argument("--proto-dims", type=float, nargs="*", default=[])
    a = ap.parse_args(argv)
    text, nums = build(Path(a.hand).read_text(encoding="utf-8"), a.sources, a.proto_dims)
    Path(a.out).write_text(text, encoding="utf-8")
    if a.numbers:
        Path(a.numbers).write_text(json.dumps({"webots_refusal": {"proto_dims_m": a.proto_dims} if a.proto_dims else "no PROTO dims given",
                                               **nums}, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CardError as e:
        print(f"CardError {e}", file=sys.stderr)
        sys.exit(2)
