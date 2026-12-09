#!/usr/bin/env python3
"""CPU SHARE of each process during a run (owner 2026-12-05: measure the concept agents' share before the CPU-homeostasis work).

  cpu_share.py record <out.tsv> [period_s=2]   sample /proc until SIGTERM/SIGINT; one row per (sample, process with CPU > 0)
  cpu_share.py report <out.tsv>                mean cores per process and per group, and each group's share of the busy CPU

Reads only /proc (no psutil). Cores = (utime+stime) ticks per second / CLK_TCK, so 1.0 = one core fully busy.
"""
import os, signal, sys, time
from collections import defaultdict

TCK = os.sysconf("SC_CLK_TCK")
CONCEPT = {"chair_concept", "table_concept", "bottle_concept", "hood_concept", "refrigerator_co", "cabinet_concept",
           "nightstand_conc", "bed_concept", "toilet_concept", "countable_conce", "ltom_agent"}
FLEET = {"room_concept", "controller", "retina", "ltsm_agent", "door_concept", "robot_concept", "residual_concep",
         "language_agent", "human_concept", "nats_agent", "self_calibration"}
SIM = {"webots-bin", "shadow_bridge_d", "webots"}


def group(comm):
    if comm in CONCEPT: return "concept"
    if comm in FLEET or comm.endswith("_concept") or comm.endswith("_agent"): return "fleet"
    if comm in SIM: return "simulator"
    return "other"


def snap():
    out = {}
    for p in os.listdir("/proc"):
        if not p.isdigit(): continue
        try:
            s = open(f"/proc/{p}/stat").read()
        except OSError:
            continue
        r = s.rfind(")")
        comm = s[s.find("(") + 1:r]
        f = s[r + 2:].split()
        out[int(p)] = (comm, int(f[11]) + int(f[12]))  # utime + stime
    return out


def total():
    f = open("/proc/stat").readline().split()[1:]
    v = [int(x) for x in f]
    return sum(v), v[3] + v[4]  # all, idle+iowait


def record(path, period):
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    prev, (pa, pi), pt = snap(), total(), time.time()
    with open(path, "w") as o:
        o.write("t\tpid\tcomm\tgroup\tcores\tmachine_busy_cores\n")
        while not stop:
            time.sleep(period)
            cur, (ca, ci), ct = snap(), total(), time.time()
            dt = ct - pt
            busy = ((ca - pa) - (ci - pi)) / TCK / dt
            for pid, (comm, ticks) in cur.items():
                if pid in prev and prev[pid][0] == comm:
                    c = (ticks - prev[pid][1]) / TCK / dt
                    if c > 0:
                        o.write(f"{ct:.1f}\t{pid}\t{comm}\t{group(comm)}\t{c:.3f}\t{busy:.3f}\n")
            o.flush()
            prev, pa, pi, pt = cur, ca, ci, ct


def report(path):
    proc, grp, busy = defaultdict(float), defaultdict(float), {}
    for line in open(path).readlines()[1:]:
        t, _, comm, g, c, b = line.rstrip("\n").split("\t")
        proc[comm] += float(c); grp[g] += float(c); busy[t] = float(b)
    n = len(busy)
    if not n: print("no samples"); return
    mb = sum(busy.values()) / n
    print(f"{n} samples, machine busy {mb:.2f} of {os.cpu_count()} cores (mean)")
    print("group        cores  share_of_busy")
    for g, c in sorted(grp.items(), key=lambda x: -x[1]):
        print(f"{g:<12} {c / n:5.2f}  {100 * c / n / mb:5.1f} %")
    print("process          cores  group")
    for comm, c in sorted(proc.items(), key=lambda x: -x[1])[:30]:
        print(f"{comm:<16} {c / n:5.2f}  {group(comm)}")


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("record", "report"):
        sys.exit(__doc__)
    record(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 2.0) if sys.argv[1] == "record" else report(sys.argv[2])
