#!/usr/bin/env python3
"""Archive deduplicated shadow fits.json snapshots and report live health.

Usage:
    python3 human_concept/tools/archive_shadow.py [--dir DIR] [--out FILE] [--interval SEC]
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    default_dir = os.environ.get(
        "CORTEX_HUMAN_SHADOW_DIR",
        str(Path.home() / ".local/state/cortex/human-shadow"),
    )
    parser = argparse.ArgumentParser(
        description="Archive deduplicated shadow fits.json snapshots during a live run."
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path(default_dir),
        help="Shared shadow snapshot directory (default: $CORTEX_HUMAN_SHADOW_DIR).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSONL file (default: <dir>/fits_archive.jsonl).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.2,
        help="Polling interval in seconds (default: 0.2).",
    )
    parser.add_argument(
        "--status-every",
        type=float,
        default=2.0,
        help="Print a status line every N seconds when new records arrive (default: 2.0).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    shadow_dir: Path = args.dir
    fits_path = shadow_dir / "fits.json"
    out_path = args.out or (shadow_dir / "fits_archive.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stop = False

    def _stop(_signum: int, _frame: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    seen: set[tuple[object, object, object, object]] = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as existing:
            for line in existing:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                seen.add((rec.get("node"), rec.get("tracker"), rec.get("frame"), rec.get("stamp")))

    counts = {
        "total": len(seen),
        "valid": 0,
        "depth": 0,
        "multi_layer": 0,
        "nonzero_choice": 0,
        "resolved": 0,
        "dino": 0,
        "foot": 0,
    }
    last_mtime = 0.0
    last_status = time.monotonic()
    last_reported_total = counts["total"]

    print(f"Watching {fits_path} -> {out_path} (pre-seen={len(seen)})", flush=True)

    with out_path.open("a", encoding="utf-8") as out:
        while not stop:
            try:
                stat = fits_path.stat()
            except FileNotFoundError:
                stat = None

            if stat is not None and stat.st_mtime != last_mtime:
                last_mtime = stat.st_mtime
                try:
                    payload = json.loads(fits_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    payload = None

                if isinstance(payload, dict):
                    rows = payload.get("rows") or payload.get("fits") or payload.get("reports") or []
                elif isinstance(payload, list):
                    rows = payload
                else:
                    rows = []

                added = 0
                for rec in rows:
                    if not isinstance(rec, dict):
                        continue
                    key = (rec.get("node"), rec.get("tracker"), rec.get("frame"), rec.get("stamp"))
                    if key in seen:
                        continue
                    seen.add(key)
                    out.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    added += 1
                    counts["total"] += 1
                    if rec.get("valid"):
                        counts["valid"] += 1
                    if rec.get("depth"):
                        counts["depth"] += 1
                    if (rec.get("layers") or 0) > 1:
                        counts["multi_layer"] += 1
                    if (rec.get("choice") or 0) != 0:
                        counts["nonzero_choice"] += 1
                    if rec.get("resolved"):
                        counts["resolved"] += 1
                    if rec.get("dino") is not None:
                        counts["dino"] += 1
                    if rec.get("foot") is not None:
                        counts["foot"] += 1
                if added:
                    out.flush()

            now = time.monotonic()
            if now - last_status >= args.status_every and counts["total"] != last_reported_total:
                age = (time.time() - last_mtime) if last_mtime else -1.0
                print(
                    f"[shadow] total={counts['total']} valid={counts['valid']} "
                    f"depth={counts['depth']} multi_layer={counts['multi_layer']} "
                    f"choice!=0={counts['nonzero_choice']} resolved={counts['resolved']} "
                    f"dino={counts['dino']} foot={counts['foot']} age={age:.2f}s",
                    flush=True,
                )
                last_status = now
                last_reported_total = counts["total"]

            time.sleep(args.interval)

    print(
        f"[shadow] done: total={counts['total']} valid={counts['valid']} "
        f"depth={counts['depth']} multi_layer={counts['multi_layer']} "
        f"choice!=0={counts['nonzero_choice']} resolved={counts['resolved']} "
        f"dino={counts['dino']} foot={counts['foot']} -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
