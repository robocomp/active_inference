#!/usr/bin/env python3
"""stall_hazard.py — the controller's stall durations, read from its own [why] log, and their recovery hazard (CD2).

Usage:  python3 -I stall_hazard.py <crossing_root> [--tsv out.tsv]

WHAT A STALL IS HERE (the controller's own signal, not ground truth)
  The controller has no eligible action while the binding [why] cause is one of STALL_CAUSES (motion_verdict.h,
  classes waiting-on-agent / blocked-by-world, minus MISSION WAIT, which is a `wait` step the user asked for).
  The driving bit is ignored: the log shows "MOVING WAITING" <-> "STOPPED WAITING" flicker every few seconds while
  the passage holds (a residual servo command), and the GT-based stall_stats.py would call those the same stall.
  A stall ENDS IN RECOVERY when the cause leaves the set for an action (Driving / Deliberate: orienting, lock-on,
  arrived, dwell, clearing, move order, escape, backing off) or a mission step is satisfied / the mission completes.
  It is CENSORED when the mission fails or is aborted (stop, timeout, superseded, another bounded hold firing),
  or the pipeline goes to an operator / fault cause (halted, disarmed, presence, LiDAR stalled): those end the
  observation without telling us whether the world would have come back.
  This is the same signal controller/src/stall_giveup.h feeds on, so the hazard is estimated on what the rule sees.

DURATIONS come from the log's own clock: "(was X for D)" closes the previous episode; the last episode before a
mission end is known only to its last "still STOPPED ... for D" heartbeat (10 s resolution, a lower bound).
"""
import math, os, re, sys

STALL_CAUSES = {"WAITING", "TARGET REFUSED", "NO TARGET", "NO ROUTE", "POLICY HOLD", "HELD BY RETURNS", "ANCHOR STALE",
                "BLOCKED", "PATH SHORT", "CROSS HANDED BACK", "NO WORLD", "NO POSE"}
ACTION_CAUSES = {"DRIVING", "ORIENTING", "LOCK-ON", "ARRIVED", "DWELL", "CLEARING DOORWAY", "MOVE ORDER", "ESCAPING",
                 "BACKING OFF", "MISSION DONE"}
CENSOR_CAUSES = {"HALTED", "DISARMED", "PRESENCE", "LIDAR STALLED", "MISSION WAIT", "TRACKER ZERO", "UNEXPLAINED"}
ALL = sorted(STALL_CAUSES | ACTION_CAUSES | CENSOR_CAUSES, key=len, reverse=True)
# Stall TYPE for the split: what the controller is waiting on (the passage / no route / the local policy / other).
TYPE_OF = {"WAITING": "WAITING", "ANCHOR STALE": "WAITING", "CROSS HANDED BACK": "WAITING",
           "NO ROUTE": "NO ROUTE", "TARGET REFUSED": "NO ROUTE", "BLOCKED": "NO ROUTE", "PATH SHORT": "NO ROUTE",
           "POLICY HOLD": "POLICY HOLD", "HELD BY RETURNS": "POLICY HOLD",
           "NO TARGET": "NO TARGET", "NO WORLD": "NO TARGET", "NO POSE": "NO TARGET"}

RE_CHANGE = re.compile(r"^\[why\] (MOVING|STOPPED) (.*?) — ")
RE_WAS = re.compile(r"\(was (.+?) for ([0-9hms. ]+)\)\s*$")
RE_STILL = re.compile(r"^\[why\] still STOPPED (.*?) for ([0-9hms. ]+?) — ")
RE_MSTART = re.compile(r"^\[mission\] mission '(.+?)': started")
RE_MEND = re.compile(r"^\[mission\] mission '(.+?)': (completed|failed|aborted)")
RE_STEP_OK = re.compile(r"^\[mission\] step .*: satisfied")


def dur_s(text):
    """'12.3 s' | '4m05s' | '1h02m' -> seconds, or None."""
    text = text.strip()
    if m := re.fullmatch(r"(\d+)\.(\d) s", text): return int(m[1]) + int(m[2]) / 10.0
    if m := re.fullmatch(r"(\d+)m(\d\d)s", text): return int(m[1]) * 60 + int(m[2])
    if m := re.fullmatch(r"(\d+)h(\d\d)m", text): return int(m[1]) * 3600 + int(m[2]) * 60
    return None


def cause_of(s):
    for c in ALL:
        if s.startswith(c): return c
    return None


def leg_status(run_dir):
    st = {}
    p = os.path.join(run_dir, "legs.tsv")
    if not os.path.isfile(p): return st
    with open(p) as f:
        head = f.readline().rstrip("\n").split("\t")
        if "leg" not in head or "status" not in head: return st
        il, ist = head.index("leg"), head.index("status")
        for line in f:
            a = line.rstrip("\n").split("\t")
            if len(a) > max(il, ist): st["leg " + a[il]] = a[ist].strip()
    return st


def stalls_of_log(path):
    """Yield dicts: mission, type, cause, dur_s, event ('recovered'|'censored'), end_reason."""
    out = []
    mission = None          # running mission title
    cur = None              # the cause of the current why episode (whatever its role)
    stall = None            # open stall: {'t': seconds so far (closed episodes), 'open': seconds of current ep, causes}

    def close_stall(event, reason):
        nonlocal stall
        if stall is not None and mission is not None:
            tot = stall["t"] + stall["open"]
            by = max(stall["by"].items(), key=lambda kv: kv[1])[0] if stall["by"] else stall["first"]
            out.append(dict(mission=mission, cause=stall["first"], type=TYPE_OF[stall["first"]],
                            dominant=TYPE_OF[by], dur_s=tot, event=event, end_reason=reason))
        stall = None

    def reopen():
        nonlocal stall
        if stall is None and mission is not None and cur in STALL_CAUSES:
            # opened mid-episode: the episode's "was ... for D" and heartbeats count from ITS start, so skip what passed
            stall = dict(t=0.0, open=0.0, first=cur, by={}, skip=ep_elapsed)

    ep_elapsed = 0.0        # the current episode's age at its last heartbeat (10 s resolution)
    with open(path, errors="replace") as f:
        for line in f:
            if m := RE_MSTART.match(line):
                close_stall("censored", "superseded")
                mission = m[1]
                reopen()
                continue
            if m := RE_MEND.match(line):
                close_stall("recovered" if m[2] == "completed" else "censored", m[2])
                mission = None
                continue
            if RE_STEP_OK.match(line):
                close_stall("recovered", "step satisfied")
                reopen()                                # still no action: a new stall starts at once (as stall_giveup.h)
                continue
            if not line.startswith("[why]"): continue
            if m := RE_STILL.match(line):
                c, d = cause_of(m[1]), dur_s(m[2])
                if d is not None: ep_elapsed = d
                if stall is not None and c in STALL_CAUSES and d is not None: stall["open"] = max(0.0, d - stall["skip"])
                continue
            m = RE_CHANGE.match(line)
            if not m: continue
            c = cause_of(m[2])
            if c is None: continue
            w = RE_WAS.search(line)
            prev_d = dur_s(w[2]) if w else None
            if stall is not None:                       # the previous episode is closed: book its duration
                if prev_d is not None:
                    d = max(0.0, prev_d - stall["skip"])
                    stall["t"] += d
                    stall["by"][cur] = stall["by"].get(cur, 0.0) + d
                stall["open"] = 0.0
                stall["skip"] = 0.0
            cur = c
            ep_elapsed = 0.0
            if c in STALL_CAUSES:
                reopen()
            elif c in ACTION_CAUSES:
                close_stall("recovered", c)
            else:
                close_stall("censored", c)
    close_stall("censored", "log end")
    return out


def collect(root):
    rows = []
    for d in sorted(os.listdir(root)):
        if d.startswith("heldout") or "heldout" in d: continue     # blind by rule
        run = os.path.join(root, d)
        log = os.path.join(run, "logs", "controller.log")
        if not os.path.isfile(log): continue
        st = leg_status(run)
        for r in stalls_of_log(log):
            if not r["mission"].startswith("leg "): continue
            r["run"] = d
            r["leg_status"] = st.get(r["mission"], "?")
            rows.append(r)
    return rows


def km(rows):
    """Kaplan–Meier for the recovery time; returns [(t, n_at_risk, d_events, S_after)]."""
    ts = sorted({r["dur_s"] for r in rows if r["event"] == "recovered"})
    S, out = 1.0, []
    for t in ts:
        n = sum(1 for r in rows if r["dur_s"] >= t)
        d = sum(1 for r in rows if r["dur_s"] == t and r["event"] == "recovered")
        S *= 1.0 - d / n
        out.append((t, n, d, S))
    return out


RES_S = 0.1   # the [why] log's duration resolution: an event at "12.3 s" happened in [12.3, 12.4)


def mixture_fit(rows, useful, K, starts=4):
    """Censored MLE of a K-component exponential mixture  S(t) = sum_i pi_i exp(-t/m_i).
    An EVENT is a recovery that `useful(r)` accepts; every other end is right-censored at its duration. Events are
    interval-censored to the log resolution (a 0.0 s sub-tick stall would otherwise make one component's rate infinite).
    Returns (pi, means_s, nll), components sorted fastest first."""
    import numpy as np
    from scipy.optimize import minimize
    t = np.array([r["dur_s"] for r in rows])
    e = np.array([r["event"] == "recovered" and useful(r) for r in rows])

    def unpack(x):
        a = np.exp(x[:K]); z = np.concatenate([[0.0], x[K:]]); p = np.exp(z - z.max()); return p / p.sum(), a

    def nll(x):
        p, a = unpack(x)
        lo = np.exp(-np.outer(t, a)) @ p
        hi = np.exp(-np.outer(t + RES_S, a)) @ p
        return -np.sum(np.log(np.maximum(np.where(e, lo - hi, lo), 1e-300)))
    best = None
    for k in range(starts):
        rng = np.random.default_rng(k)
        scale = np.array([0.5, 10.0, 100.0, 1000.0][:K]) * rng.uniform(0.5, 2.0, K)
        x0 = np.concatenate([-np.log(scale), rng.normal(0, 1, K - 1)])
        r = minimize(nll, x0, method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000, xatol=1e-6, fatol=1e-6))
        if best is None or r.fun < best.fun: best = r
    p, a = unpack(best.x)
    o = np.argsort(a)[::-1]
    return [float(v) for v in p[o]], [float(1 / v) for v in a[o]], float(best.fun)


def hazard(pi, means, t):
    S = sum(p * math.exp(-t / m) for p, m in zip(pi, means))
    return sum(p / m * math.exp(-t / m) for p, m in zip(pi, means)) / S


def main():
    root = sys.argv[1]
    rows = collect(root)
    if "--tsv" in sys.argv:
        with open(sys.argv[sys.argv.index("--tsv") + 1], "w") as f:
            f.write("run\tmission\ttype\tdominant\tcause\tdur_s\tevent\tend_reason\tleg_status\n")
            for r in rows:
                f.write(f"{r['run']}\t{r['mission']}\t{r['type']}\t{r['dominant']}\t{r['cause']}\t{r['dur_s']:.1f}\t"
                        f"{r['event']}\t{r['end_reason']}\t{r['leg_status']}\n")
    print(f"stalls in 'leg' missions: {len(rows)} from {len({r['run'] for r in rows})} runs; "
          f"recovered {sum(r['event'] == 'recovered' for r in rows)}, censored {sum(r['event'] == 'censored' for r in rows)}")
    # Kaplan–Meier table by type (the split check): at risk / recovered later / censored later / legs OK among them.
    for typ in [None, "WAITING", "NO ROUTE", "POLICY HOLD", "NO TARGET"]:
        sub = [r for r in rows if typ is None or r["type"] == typ]
        if not sub: continue
        K = km(sub)
        print(f"\n== {typ or 'ALL'}: n={len(sub)} recovered={sum(r['event']=='recovered' for r in sub)}")
        print("   t_s  at_risk  rec_later  cens_later   S_KM   legOK_at_risk")
        for t in [1, 10, 30, 60, 120, 300, 600]:
            n = [r for r in sub if r["dur_s"] >= t]
            S = ([s for (tt, _, _, s) in K if tt <= t] or [1.0])[-1]
            print(f" {t:5}  {len(n):7}  {sum(r['event']=='recovered' for r in n):9}  "
                  f"{sum(r['event']=='censored' for r in n):10}  {S:.4f}   {sum(r['leg_status']=='OK' for r in n)}")
    if "--fit" not in sys.argv: return
    # The DECISION hazard: recoveries that ended in an OK leg (cause-specific; other ends censored). Legs of unknown
    # status are left out of this fit.
    known = [r for r in rows if r["leg_status"] in ("OK", "FAILED", "FALSE_OK")]
    print(f"\nmixture fits, event = recovered AND leg OK, n={len(known)} known-status stalls, "
          f"events={sum(r['event']=='recovered' and r['leg_status']=='OK' for r in known)}")
    for K in (1, 2, 3, 4):
        pi, means, nll = mixture_fit(known, lambda r: r["leg_status"] == "OK", K)
        bic = 2 * nll + (2 * K - 1) * math.log(len(known))
        print(f" K={K} BIC={bic:.1f} pi={[float(f"{p:.6g}") for p in pi]} mean_s={[float(f"{m:.6g}") for m in means]}")
        print("     h(t)/s: " + "  ".join(f"{t}s:{hazard(pi, means, t):.2e}" for t in (10, 30, 60, 120, 300, 600)))
    # Opportunity rate of the history (MVT sensitivity, not used by the rule): OK legs per leg-second.
    ok = tot = 0.0
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d, "legs.tsv")
        if not os.path.isfile(p) or not os.path.isfile(os.path.join(root, d, "logs", "controller.log")): continue
        with open(p) as f:
            head = f.readline().rstrip("\n").split("\t")
            if not {"t0_ms", "t1_ms", "status"} <= set(head): continue
            for line in f:
                a = dict(zip(head, line.rstrip("\n").split("\t")))
                if a.get("status", "").strip() not in ("OK", "FAILED", "FALSE_OK"): continue
                try: t0, t1 = int(a["t0_ms"]), int(a["t1_ms"])
                except ValueError: continue
                tot += (t1 - t0) / 1000.0; ok += a["status"].strip() == "OK"
    print(f"\nhistory: {ok:.0f} OK legs in {tot:.0f} leg-seconds = one OK leg per {tot / max(ok, 1):.1f} s")


if __name__ == "__main__":
    main()
