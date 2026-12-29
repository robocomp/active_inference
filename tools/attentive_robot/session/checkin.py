"""One private stationary pilot. Only the scripted avatar receives the condition."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import secrets
import time

from ..dialogue.transport import AvatarResponder, DialogueTransport
from ..evidence.observer import Adapter, Clock, Episode, Geometry, Tail


def mono():
    return time.monotonic_ns() // 1_000_000


def consider(dialogue, event, now, language):
    """No rig, truth, plan ID, onset timer or expected reply in the decision path."""
    if event.get("kind") != "surprise" or dialogue.active_ask or dialogue.closed:
        return None
    if not 0 <= now - event["capture_ms"] <= 500:
        return None
    delivered = dialogue.deliver_check_in(ms=now, language=language)
    return delivered[0] if delivered else None


def transport(folder=None):
    return DialogueTransport(session_token=secrets.token_hex(8), trial_token=secrets.token_hex(8),
                             trial_dir=folder, reply_close_delay_ms=0, timeout_close_delay_ms=0)


def follow(folder, zero, language, respond):
    clock = Clock(zero)
    geometry = Geometry(not_before_ms=time.time_ns() // 1_000_000 - (mono() - zero))
    observer = Adapter(clock, geometry)
    episode = Episode()
    session = transport(folder)
    readings = Tail(folder / "readings.jsonl")
    shapes = Tail(folder / "geometry.jsonl")
    pending = None
    with (folder / "observations.jsonl").open("x") as out, (folder / "clock.jsonl").open("x") as pairs:
        while mono() - zero < session.end_ms:
            for shape in shapes.poll():
                if not isinstance(shape, dict):
                    raise ValueError("Invalid geometry stream")
                geometry.add(shape)
            rows = readings.poll()
            now = mono()
            pair = dict(epoch_ms=time.time_ns() // 1_000_000, mono_ms=now)
            clock.add(pair)
            print(json.dumps(pair), file=pairs, flush=True)
            events = [e for row in rows for e in observer.feed(row, now)] + observer.advance(now)
            for event in events:
                print(json.dumps(event), file=out, flush=True)
                hit = episode.update(event)
                if hit:
                    print(json.dumps(hit), file=out, flush=True)
                    ask = consider(session, hit, mono() - zero, language)
                    if ask:
                        print("Shadow", ask.text, flush=True)
                        pending = respond(ask)
            elapsed = mono() - zero
            if pending and elapsed >= pending.ms:
                session.receive_reply(replace(pending, ms=elapsed))
                print("Avatar", pending.text, flush=True)
                pending = None
            if session.active_ask and not session.closed and elapsed >= session.active_ask.ms + 8000:
                session.finalize_deadline()
            time.sleep(.015)
    summary = dict(mode="pilot", observations=episode.tally, actions=session.to_stage1_events(),
                   dropped=observer.dropped, outcome=session.terminal_outcome)
    (folder / "pilot.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("zero", type=int)
    p.add_argument("avatar_script")
    p.add_argument("--language", choices=["en", "es"], default="en")
    args = p.parse_args()
    avatar = AvatarResponder()
    follow(args.folder, args.zero, args.language,
           lambda ask: avatar.respond(plan_id_or_condition=args.avatar_script, ask=ask))
