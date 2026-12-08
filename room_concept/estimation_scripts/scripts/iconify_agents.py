#!/usr/bin/env python3
# iconify_agents.py [--state FILE] <process name>...  — minimise (iconify) every top-level X window whose _NET_WM_PID belongs to one
# of the named processes. Owner 2026-12-08: the concept agents' UIs opened un-minimised in every tour, because the pinned binaries
# (engine-v2, ro*, int*) predate UI1's start_minimized code (main only). This covers every pin whatever its age, from OUTSIDE.
# --state FILE: remember the windows already minimised and leave them alone afterwards, so a window the user restores by hand
# stays restored (warm_start_tour.sh calls it every few seconds with a per-run state file).
import os, subprocess, sys
from Xlib import display, X
from Xlib.protocol import event
args = sys.argv[1:]
state = None
if args[:1] == ["--state"]: state, args = args[1], args[2:]
seen = set(open(state).read().split()) if state and os.path.exists(state) else set()
pids = set()
for n in args:
    pids.update(int(p) for p in subprocess.run(["pgrep", "-x", n[:15]], capture_output=True, text=True).stdout.split())
d = display.Display(); root = d.screen().root
CLIENTS = d.intern_atom("_NET_CLIENT_LIST"); PID = d.intern_atom("_NET_WM_PID"); CHANGE = d.intern_atom("WM_CHANGE_STATE")
prop = root.get_full_property(CLIENTS, X.AnyPropertyType)
new = []
for wid in (prop.value if prop else []):
    w = d.create_resource_object("window", wid)
    p = w.get_full_property(PID, X.AnyPropertyType)
    if not (p and p.value[0] in pids) or hex(wid) in seen: continue
    root.send_event(event.ClientMessage(window=w, client_type=CHANGE, data=(32, [3, 0, 0, 0, 0])),   # 3 = IconicState
                    event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)
    new.append(hex(wid))
d.flush()
if state and new: open(state, "a").write("\n".join(new) + "\n")
print(f"{len(new)} window(s) minimised")
