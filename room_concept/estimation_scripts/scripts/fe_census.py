#!/usr/bin/env python3
"""fe_census.py <out.csv> [seconds] — PASSIVE recorder of every object's free energy (agent id 958, NEVER writes).

Every 1.0 s reads every DSR node carrying `free_energy` OR `obj_exist_prob` and appends one row each:
  t_wall_s (unix seconds), node_id, node_name, node_type, free_energy (EMPTY if the attribute is absent), obj_exist_prob (empty if absent)
The engine agents publish free_energy as the per-update variational free energy in nats, ONLY on the cycle an object updates;
between updates it reads 0 or is absent, so presence is recorded from either attribute and fe_plot.py holds the last value.
Stops after `seconds` (default: until SIGTERM/SIGINT). Flushes every second. Plot with fe_plot.py.
"""
import csv, signal, sys, time
from PySide6.QtCore import QCoreApplication, QTimer
import pydsr

OUT = sys.argv[1]
SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0

app = QCoreApplication(sys.argv)
G = pydsr.DSRGraph(0, "fe_census", 958)
f = open(OUT, "w", newline="")
w = csv.writer(f)
w.writerow(["t_wall_s", "node_id", "node_name", "node_type", "free_energy", "obj_exist_prob"])
f.flush()
t0 = time.time()


def attr(node, name):
    try:
        return node.attrs[name].value if name in node.attrs else None
    except Exception:
        return None


def poll():
    if SECONDS and time.time() - t0 > SECONDS:
        app.quit(); return
    now = time.time()
    try:
        nodes = G.get_nodes()
    except Exception:
        return
    for n in nodes:
        fe = attr(n, "free_energy")
        p = attr(n, "obj_exist_prob")
        if fe is None and p is None:
            continue
        w.writerow([f"{now:.3f}", n.id, n.name, n.type, "" if fe is None else f"{float(fe):.6g}", "" if p is None else f"{float(p):.4f}"])
    f.flush()


signal.signal(signal.SIGTERM, lambda *_: app.quit())
signal.signal(signal.SIGINT, lambda *_: app.quit())
timer = QTimer(); timer.timeout.connect(poll); timer.start(1000)
app.exec()
f.close()
