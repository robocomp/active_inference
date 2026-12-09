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
mission end is known only to its last "still STOPPED|MOVING ... for D" heartbeat (10 s resolution, a lower bound).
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
RE_STILL = re.compile(r"^\[why\] still (?:STOPPED|MOVING) (.*?) for ([0-9hms. ]+?) — ")
RE_MSTART = re.compile(r"^\[mission\] mission '(.+?)': started")
RE_MEND = re.compile(r"^\[mission\] mission '(.+?)': (completed|failed|aborted)")
RE_STEP_OK = re.compile(r"^\[mission\] step .*: (satisfied|until|budget)$")   # every way a step ends satisfied
RE_STEP_START = re.compile(r"^\[mission\] step (\d+:(\S+)[^:]*): started")
# The fitted domain (CD2 round 1, C1): the door steps of `leg` missions. An explore's budget expiry is SUCCESS and its
# NO TARGET is idling, not a stall, so explore / go_to / approach / move stalls are not data for this hazard.
DOMAIN_OPS = {"cross", "open", "close"}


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
            out.append(dict(mission=mission, step=stall["step"], op=stall["op"], cause=stall["first"], type=TYPE_OF[stall["first"]],
                            dominant=TYPE_OF[by], dur_s=tot, event=event, end_reason=reason))
        stall = None

    def reopen():
        nonlocal stall
        if stall is None and mission is not None and step[0] and cur in STALL_CAUSES:
            # opened mid-episode: the episode's "was ... for D" and heartbeats count from ITS start, so skip what passed
            stall = dict(t=0.0, open=0.0, first=cur, by={}, skip=ep_elapsed, step=step[0], op=step[1])

    ep_elapsed = 0.0        # the current episode's age at its last heartbeat (10 s resolution)
    step = ("", "")         # (label "2:cross room_2", op "cross") of the running step: StallClock's notion of progress
    with open(path, errors="replace") as f:
        for line in f:
            if m := RE_MSTART.match(line):
                close_stall("censored", "superseded")
                mission = m[1]
                step = ("", "")
                continue
            if m := RE_STEP_START.match(line):
                # A NEW STEP LABEL restarts the clock (as StallClock): after a satisfied step the stall was already closed
                # as a recovery; after a failure with an on_fail fallback it is closed here, censored (review M2).
                if stall is not None and stall["step"] != m[1]: close_stall("censored", "step change")
                step = (m[1], m[2])
                reopen()
                continue
            if m := RE_MEND.match(line):
                close_stall("recovered" if m[2] == "completed" else "censored", m[2])
                mission = None
                continue
            if RE_STEP_OK.match(line):
                close_stall("recovered", "step satisfied")   # the next step's `started` reopens it if still no action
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


def collect(root, domain=True):
    """Stalls of `leg` missions; with domain=True only those in their cross/open/close steps (the rule's domain)."""
    rows = []
    for d in sorted(os.listdir(root)):
        if d.startswith("heldout") or "heldout" in d: continue     # blind by rule
        run = os.path.join(root, d)
        log = os.path.join(run, "logs", "controller.log")
        if not os.path.isfile(log): continue
        st = leg_status(run)
        for r in stalls_of_log(log):
            if not r["mission"].startswith("leg "): continue
            if domain and r["op"] not in DOMAIN_OPS: continue
            r["run"] = d
            r["leg_status"] = st.get(r["mission"], "?")
            rows.append(r)
    return rows


def leg_rates(root):
    """Per run: (OK legs, leg-seconds) from legs.tsv, for runs with a controller.log — the replan alternative's rate."""
    out = {}
    for d in sorted(os.listdir(root)):
        if "heldout" in d: continue
        p = os.path.join(root, d, "legs.tsv")
        if not os.path.isfile(p) or not os.path.isfile(os.path.join(root, d, "logs", "controller.log")): continue
        ok = tot = 0.0
        with open(p) as f:
            head = f.readline().rstrip("\n").split("\t")
            if not {"t0_ms", "t1_ms", "status"} <= set(head): continue
            for line in f:
                a = dict(zip(head, line.rstrip("\n").split("\t")))
                if a.get("status", "").strip() not in ("OK", "FAILED", "FALSE_OK"): continue
                try: t0, t1 = int(a["t0_ms"]), int(a["t1_ms"])
                except ValueError: continue
                tot += (t1 - t0) / 1000.0
                ok += a["status"].strip() == "OK"
        out[d] = (ok, tot)
    return out


def write_legs(root, path):
    """Every leg of every run with a controller.log, in tour order: "run  mission  status" — so a replay can count the
    LATER legs a give-up would cut off (the runners end the tour on a failed leg; re-review N4)."""
    with open(path, "w") as out:
        out.write("run\tmission\tstatus\n")
        for d in sorted(os.listdir(root)):
            if "heldout" in d: continue
            p = os.path.join(root, d, "legs.tsv")
            if not os.path.isfile(p) or not os.path.isfile(os.path.join(root, d, "logs", "controller.log")): continue
            with open(p) as f:
                head = f.readline().rstrip("\n").split("\t")
                if not {"leg", "status"} <= set(head): continue
                for line in f:
                    a = dict(zip(head, line.rstrip("\n").split("\t")))
                    out.write(f"{d}\tleg {a['leg'].strip()}\t{a.get('status', '').strip()}\n")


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
V_LEG_S = 600.0   # ⚑ the runners' leg timeout, read as the leg's worth (stall_giveup.h kDefaultValueS)


def ok_event(r):
    return r["event"] == "recovered" and r["leg_status"] == "OK"


def known(rows):
    return [r for r in rows if r["leg_status"] in ("OK", "FAILED", "FALSE_OK")]


def mixture_fit(rows, useful, K, starts=4, x0=None, maxfev=20000):
    """Censored MLE of a K-component exponential mixture  S(t) = sum_i pi_i exp(-t/m_i).
    An EVENT is a recovery that `useful(r)` accepts; every other end is right-censored at its duration. Events are
    interval-censored to the log resolution (a 0.0 s sub-tick stall would otherwise make one component's rate infinite).
    Returns (pi, means_s, nll, x), components sorted fastest first; x warm-starts a refit (bootstrap)."""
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
    inits = [np.asarray(x0)] if x0 is not None else []
    for k in range(starts if x0 is None else 0):
        rng = np.random.default_rng(k)
        scale = np.array([0.5, 10.0, 100.0, 1000.0][:K]) * rng.uniform(0.5, 2.0, K)
        inits.append(np.concatenate([-np.log(scale), rng.normal(0, 1, K - 1)]))
    for x in inits:
        r = minimize(nll, x, method="Nelder-Mead", options=dict(maxiter=maxfev, maxfev=maxfev, xatol=1e-6, fatol=1e-6))
        if best is None or r.fun < best.fun: best = r
    p, a = unpack(best.x)
    o = np.argsort(a)[::-1]
    return [float(v) for v in p[o]], [float(1 / v) for v in a[o]], float(best.fun), best.x


def hazard(pi, means, t):
    m = max(means)
    w = [p * math.exp(-t / mm + t / m) for p, mm in zip(pi, means)]
    return sum(x / mm for x, mm in zip(w, means)) / sum(w)


def t_star(pi, means, worth_s, limit=3600.0):
    """First age with h(t)·worth < 1 (the mixture is DFR, so this is the optimal stopping age); inf if none."""
    t = 0.0
    while t <= limit:
        if hazard(pi, means, t) * worth_s < 1.0: return t
        t += 0.1
    return math.inf


def worth_of(rho=None):
    """V - G of stall_giveup.h, robot-seconds. rho=None: the caller does not replan (today's runners end the tour on a
    failed leg), G = 0, stake = V. rho given: a replanning caller, G = V - 1/rho, stake = min(V, 1/rho)."""
    return V_LEG_S if rho is None else min(V_LEG_S, 1.0 / rho)


def piecewise(rows, cuts=(60, 120, 300, 600)):
    """Piecewise-constant hazard of OK recoveries over [a,b): events / exposure, exact Poisson 95 % CI."""
    from scipy.stats import chi2
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        ev = sum(1 for r in rows if ok_event(r) and a <= r["dur_s"] < b)
        ex = sum(max(0.0, min(r["dur_s"], b) - a) for r in rows if r["dur_s"] > a)
        lo = chi2.ppf(0.025, 2 * ev) / 2 / ex if ev > 0 else 0.0
        hi = chi2.ppf(0.975, 2 * ev + 2) / 2 / ex
        out.append((a, b, ev, ex, ev / ex if ex > 0 else math.nan, lo, hi))
    return out


def write_tsv(rows, path):
    with open(path, "w") as f:
        f.write("run\tmission\ttype\tdominant\tcause\tdur_s\tevent\tend_reason\tleg_status\tstep\top\n")
        for r in rows:
            f.write(f"{r['run']}\t{r['mission']}\t{r['type']}\t{r['dominant']}\t{r['cause']}\t{r['dur_s']:.1f}\t"
                    f"{r['event']}\t{r['end_reason']}\t{r['leg_status']}\t{r['step']}\t{r['op']}\n")


def main():
    root = sys.argv[1]
    arg = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    rows = collect(root)
    if arg("--tsv"): write_tsv(rows, arg("--tsv"))
    if arg("--legs"): write_legs(root, arg("--legs"))
    print(f"stalls in the door steps (cross/open/close) of 'leg' missions: {len(rows)} from "
          f"{len({r['run'] for r in rows})} runs; recovered {sum(r['event'] == 'recovered' for r in rows)}, "
          f"censored {sum(r['event'] == 'censored' for r in rows)}")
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
    rates = leg_rates(root)
    ok, tot = sum(v[0] for v in rates.values()), sum(v[1] for v in rates.values())
    rho = ok / tot
    print(f"\nreplan alternative: {ok:.0f} OK legs in {tot:.0f} leg-seconds = one OK leg per {1 / rho:.2f} s "
          f"-> a replanning caller's V - G = min({V_LEG_S:.0f}, {1 / rho:.2f}) = {worth_of(rho):.2f} s; today's callers "
          f"(no replan) V - G = {worth_of():.0f} s")
    kn = known(rows)
    print("\npiecewise-constant hazard of OK recoveries (events / exposure, exact Poisson 95 % CI), and the rule's test "
          "h·(V-G) for G = 0 and for a replanning caller:")
    for a, b, ev, ex, h, lo, hi in piecewise(kn):
        print(f"  [{a:3},{b:3}) s: {ev:3} events / {ex:8.0f} s = {h:.2e}/s  [{lo:.2e}, {hi:.2e}]   G=0: {h * worth_of():.2f}"
              f" [{lo * worth_of():.2f}, {hi * worth_of():.2f}]   replan: {h * worth_of(rho):.2f}"
              f" [{lo * worth_of(rho):.2f}, {hi * worth_of(rho):.2f}]")
    if "--fit" in sys.argv:
        print(f"\nmixture fits, event = recovered AND leg OK, n={len(kn)} known-status stalls, "
              f"events={sum(ok_event(r) for r in kn)}")
        for K in (1, 2, 3, 4):
            pi, means, nll, x = mixture_fit(kn, lambda r: r["leg_status"] == "OK", K)
            bic = 2 * nll + (2 * K - 1) * math.log(len(kn))
            print(f" K={K} BIC={bic:.1f} pi={pi!r} mean_s={means!r}")
            print(f"     x0={[float(v) for v in x]!r}")
            print("     h(t)/s: " + "  ".join(f"{t}s:{hazard(pi, means, t):.2e}" for t in (10, 30, 60, 90, 120, 300, 600)))
            for label, w in (("G=0", worth_of()), ("replan", worth_of(rho))):
                ts = t_star(pi, means, w)
                tail_inf = t_star(pi, means[:-1] + [1e12], w)
                no_tail = t_star([p / (1 - pi[-1]) for p in pi[:-1]], means[:-1], w) if K > 1 else math.nan
                print(f"     {label:6} V-G={w:6.1f} s: t* = {ts:.1f} s;  slowest mean -> inf: {tail_inf:.1f} s;  "
                      f"slowest component removed: {no_tail:.1f} s")
    if arg("--boot"):
        # Cluster bootstrap over RUNS (stalls of one run are not independent): refit the K=4 mixture and rho on each
        # resample (warm start from the full-data fit --x0; with --restarts R also R random starts, best likelihood
        # wins) and write "seed  t*(G=0)  t*(replan, G=V-1/rho)  rho  slow_mean" to --out (TRUNCATED unless --append).
        import random
        x0 = [float(v) for v in arg("--x0").split(",")]
        n, seed0, restarts = int(arg("--boot")), int(arg("--seed", "0")), int(arg("--restarts", "0"))
        byrun = {}
        for r in kn: byrun.setdefault(r["run"], []).append(r)
        runs = sorted(set(byrun) | set(rates))
        with open(arg("--out"), "a" if "--append" in sys.argv else "w") as f:
            for b in range(seed0, seed0 + n):
                rng = random.Random(b)
                pick = [rng.choice(runs) for _ in runs]
                sub = [r for u in pick for r in byrun.get(u, [])]
                okb = sum(rates.get(u, (0, 0))[0] for u in pick); totb = sum(rates.get(u, (0, 0))[1] for u in pick)
                fit = mixture_fit(sub, lambda r: r["leg_status"] == "OK", 4, x0=x0, maxfev=6000)
                if restarts:
                    alt = mixture_fit(sub, lambda r: r["leg_status"] == "OK", 4, starts=restarts)
                    if alt[2] < fit[2] - 1e-6:
                        print(f"  resample {b}: random restarts beat the warm start by {fit[2] - alt[2]:.3f} nats")
                        fit = alt
                pi, means = fit[0], fit[1]
                rhob = okb / totb
                f.write(f"{b}\t{t_star(pi, means, worth_of()):.1f}\t{t_star(pi, means, worth_of(rhob)):.1f}\t{rhob:.6f}"
                        f"\t{means[-1]:.1f}\n")
                f.flush()
    if arg("--summary"):
        # Percentile intervals of a --boot file.
        cols = list(zip(*[[float(x) for x in line.split()] for line in open(arg("--summary"))]))
        q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
        for name, i in (("t*(G=0)", 1), ("t*(replan)", 2), ("1/rho", 3), ("slow mean", 4)):
            v = [1.0 / x for x in cols[i]] if name == "1/rho" else list(cols[i])
            print(f"  {name:11} n={len(v)} median {q(v, .5):.1f}  95 % [{q(v, .025):.1f}, {q(v, .975):.1f}]")


if __name__ == "__main__":
    main()
