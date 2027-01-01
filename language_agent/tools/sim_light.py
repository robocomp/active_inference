#!/usr/bin/env python3
"""sim_light.py on|off left|right|both [ENDPOINT] — language_agent's switch_lamp tool: ask the simulator's LightControl
(webots-bridge) to switch the bedside lamps. The lamps are picked by the NAME the provider advertises (night_lamp_left /
night_lamp_right; left = as seen from the foot of the bed), because no concept agent holds lamps yet. Waits until the
provider reports the new state. Prints ONE JSON line:
  {"ok": bool, "lamps": ["night_lamp_left"], "error": "..."}
Exit code 0 whenever the JSON was printed (ok false included)."""
import json
import sys
import time
from pathlib import Path

out = {"ok": False}
try:
    import Ice
    Ice.loadSlice(str(Path(__file__).resolve().parent / "LightControl.ice"))
    import RoboCompLightControl as L

    action, which = sys.argv[1], sys.argv[2]
    endpoint = sys.argv[3] if len(sys.argv) > 3 else "lightcontrol:tcp -h localhost -p 10018"
    if action not in ("on", "off") or which not in ("left", "right", "both"):
        raise ValueError(f"usage: on|off left|right|both, not {action!r} {which!r}")
    with Ice.initialize(["sim_light", "--Ice.Default.Timeout=2000"]) as ic:
        p = L.LightControlPrx.checkedCast(ic.stringToProxy(endpoint))
        if p is None:
            raise RuntimeError(f"no LightControl at {endpoint}")
        names = ["night_lamp_left", "night_lamp_right"] if which == "both" else [f"night_lamp_{which}"]
        lamps = {l.name: l.id for l in p.getLights() if l.name in names}
        missing = [n for n in names if n not in lamps]
        if missing:
            raise RuntimeError(f"this world has no switchable {', '.join(missing)}")
        out["lamps"] = names
        for n in names:
            if p.setLight(lamps[n], action == "on") != L.LightRefusal.NoRefusal:
                raise RuntimeError(f"the simulator refused to switch {n}")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not out["ok"]:
            out["ok"] = all(l.on == (action == "on") for l in p.getLights() if l.name in names)
            time.sleep(0.02)
        if not out["ok"]:
            out["error"] = "no confirmation within 3 s (is the simulator paused?)"
except Exception as e:   # one JSON line, always: the chat reports it in words
    out["error"] = f"{type(e).__name__}: {e}"
print(json.dumps(out))
