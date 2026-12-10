#!/usr/bin/env python3
"""fe_plot.py <run_dir> -- free energy of all objects over a tour. Reads <run_dir>/fe_census.csv (+ legs.tsv, logs/controller.log),
writes fe_total.png, fe_total.csv (t, total, n_objects, cum_total) and fe_spikes.txt (top-5 per-update values).

UNITS: the engine agents (chair, table, hood, refrigerator, cabinet, countable, ...) publish `free_energy` as the PER-UPDATE
variational free energy in NATS, only on the cycle an object updates; between updates it reads 0 or is absent. So:
  panel 1: each object contributes its LAST published (non-zero) value until it updates again or its node disappears;
           the stack is the global FE of the scene now (sum over objects).
  panel 2: cumulative sum over updates of each object's per-update FE; the black line is the sum over objects AND time.
An UPDATE is a non-zero sample that follows a 0/absent sample or differs from the previous non-zero one (the census polls at
1 Hz, so two updates inside one poll count once: the cumulative is a lower bound on update count).
Doors (node names starting with "door") are EXCLUDED from every total: their free_energy is still the old per-point quantity.
"""
import csv, os, re, sys, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXCLUDED_TYPES = {"door", "person", "human", "bottle", "residual", "obstacle"}
MAX_NAMED = 12

run = sys.argv[1]
rows = []
with open(os.path.join(run, "fe_census.csv"), newline="") as fh:
    for r in csv.DictReader(fh):
        try:
            fe = float(r["free_energy"]) if r["free_energy"] not in ("", None) else None   # absent = no update
            rows.append((float(r["t_wall_s"]), r["node_name"], r["node_type"], fe))
        except (ValueError, KeyError):
            pass
if not rows:
    sys.exit("fe_plot: fe_census.csv has no rows")
t0 = min(r[0] for r in rows)
is_door = lambda r: r[1].startswith("door")
excluded = sorted({r[2] for r in rows if r[2] in EXCLUDED_TYPES} | ({"door*"} if any(is_door(r) for r in rows) else set()))
kept = [r for r in rows if r[2] not in EXCLUDED_TYPES and not is_door(r)]
if not kept:
    sys.exit("fe_plot: only excluded types present: %s" % excluded)

# per object, in time order: classify each sample, hold the last non-zero value, collect the updates
series = collections.defaultdict(dict)        # name -> {bin: held value (None before the first update)}
upd_bin = collections.defaultdict(lambda: collections.defaultdict(float))   # name -> {bin: sum of per-update FE}
updates = []                                  # (t, name, fe)
otype = {}
by_name = collections.defaultdict(list)
for t, name, typ, fe in kept:
    by_name[name].append((t, fe)); otype[name] = typ
for name, v in by_name.items():
    v.sort()
    held, prev = None, None
    for t, fe in v:
        b = int(round(t - t0))
        isval = fe is not None and fe != 0.0
        if isval and (prev is None or fe != prev):
            updates.append((t, name, fe)); upd_bin[name][b] += fe
        if isval: held, prev = fe, fe
        else: prev = None                     # a 0 / absent sample: the next non-zero one is a new update
        series[name][b] = held                # the value held at this sample (None until the first update)
tmax = max(max(d) for d in series.values())
ts = list(range(tmax + 1))
def dense(d):
    out, last = [], None
    for b in ts:
        if b in d: last = d[b]
        out.append(last)
    return out
dense_s = {n: dense(d) for n, d in series.items()}
# presence: an object counts while it is still being sampled (within 3 s of its last row)
last_seen = {n: max(d) for n, d in series.items()}
for n, v in dense_s.items():
    for i, b in enumerate(ts):
        if b > last_seen[n] + 2: v[i] = None
total = [sum(v[i] for v in dense_s.values() if v[i] is not None) for i in range(len(ts))]
count = [sum(1 for n, v in dense_s.items() if v[i] is not None) for i in range(len(ts))]
cum_s = {}
for n in dense_s:
    c, acc = [], 0.0
    for b in ts:
        acc += upd_bin[n].get(b, 0.0); c.append(acc)
    cum_s[n] = c
cum_total = [sum(c[i] for c in cum_s.values()) for i in range(len(ts))]
with open(os.path.join(run, "fe_total.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["t", "total", "n_objects", "cum_total"])
    for b, tot, c, ct in zip(ts, total, count, cum_total): w.writerow([b, f"{tot:.6g}", c, f"{ct:.6g}"])
with open(os.path.join(run, "fe_spikes.txt"), "w") as fh:
    fh.write(f"# top-5 per-update free energies (nats) in {os.path.basename(os.path.abspath(run))}; doors excluded; "
             f"t_rel = s since first census sample ({t0:.3f} unix)\n# {len(updates)} updates over {len(dense_s)} objects\n")
    for t, name, fe in sorted(updates, key=lambda u: u[2], reverse=True)[:5]:
        fh.write(f"{name}\tt_rel={t - t0:.1f}s\tt_wall={t:.3f}\tfe={fe:.6g}\n")

# top objects by mean contribution, rest -> "other"
mean_c = {n: sum(x for x in v if x is not None) / len(ts) for n, v in dense_s.items()}
top = sorted(mean_c, key=mean_c.get, reverse=True)[:MAX_NAMED]
types = sorted(set(otype.values()))
cmap = plt.get_cmap("tab10")
tcol = {ty: cmap(i % 10) for i, ty in enumerate(types)}
layers, labels, colors = [], [], []
for n in top:
    layers.append([max(x, 0.0) if x is not None else 0.0 for x in dense_s[n]]); labels.append(f"{n} ({otype[n]})")
    shade = 0.55 + 0.45 * (top.index(n) % 3) / 2
    c = tcol[otype[n]]; colors.append((c[0] * shade, c[1] * shade, c[2] * shade))
rest = [n for n in dense_s if n not in top]
if rest:
    layers.append([sum(max(dense_s[n][i] or 0.0, 0.0) for n in rest) for i in range(len(ts))])
    labels.append(f"other ({len(rest)} objects)"); colors.append((0.75, 0.75, 0.75))

# markers
legs = []
lp = os.path.join(run, "legs.tsv")
if os.path.exists(lp):
    with open(lp, newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            try: legs.append(((float(r["t0_ms"]) / 1000 - t0, float(r["t1_ms"]) / 1000 - t0, r["leg"], r["status"])))
            except (ValueError, KeyError): pass
aff = []
cp = os.path.join(run, "logs", "controller.log")
if os.path.exists(cp):
    # timestamps: controller.log lines carry no clock in the tour format; accept an optional leading epoch/ISO if present
    pat = re.compile(r"^\[?(\d{9,10}(?:\.\d+)?)\]?.*\[aff-select\]\s*->\s*'([^']+)'")
    with open(cp, errors="replace") as fh:
        for line in fh:
            m = pat.search(line)
            if m: aff.append((float(m.group(1)) - t0, m.group(2)))

fig, ax = plt.subplots(4, 1, figsize=(13, 12), sharex=True, gridspec_kw={"height_ratios": [4, 4, 1.2, 1.6]})
ax[0].stackplot(ts, layers, labels=labels, colors=colors, linewidth=0)
ax[0].plot(ts, total, color="k", lw=1.5, label="total")
ax[0].set_ylabel("held per-update FE (nats)")
ax[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)
ax[0].set_title(os.path.basename(os.path.abspath(run)) + " -- free energy (nats), per-update FE held between updates; doors (old per-point FE) excluded from totals")
for n in top: ax[1].plot(ts, cum_s[n], lw=0.8, label=n)
ax[1].plot(ts, cum_total, color="k", lw=1.8, label="sum over objects and time")
ax[1].set_ylabel("cumulative sum over updates (nats)")
ax[1].set_title("cumulative per-update FE (sum over objects and time; doors excluded)", fontsize=9)
ax[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7, frameon=False)
ax[2].step(ts, count, where="post", color="0.2"); ax[2].set_ylabel("objects")
ax[2].set_ylim(0, max(count) + 1)
for a in ax[:3]:
    for (a0, a1, lg, st) in legs: a.axvline(a0, color="tab:red", lw=0.6, alpha=0.5)
ax[3].set_yticks([]); ax[3].set_ylabel("events")
for (a0, a1, lg, st) in legs:
    ax[3].axvspan(a0, a1, ymin=0.55, ymax=0.95, color="tab:red" if st.lower() not in ("ok", "done", "success") else "tab:green", alpha=0.35)
    ax[3].text(a0, 0.6, f"leg {lg}", fontsize=7, va="bottom", rotation=90, transform=ax[3].get_xaxis_transform())
for (a0, nm) in aff:
    ax[3].plot([a0], [0.25], marker="v", color="tab:blue", ms=5, transform=ax[3].get_xaxis_transform())
if not legs and not aff:
    ax[3].text(0.5, 0.5, "no legs.tsv / timestamped [aff-select] lines", ha="center", transform=ax[3].transAxes, color="0.5")
ax[3].set_xlabel("time since first sample (s)")
if excluded:
    fig.text(0.01, 0.005, "Excluded from totals (different FE units / estimators): " + ", ".join(excluded) +
             ".  Summed: per-update variational FE in nats.", fontsize=8, color="0.3")
fig.tight_layout(rect=(0, 0.02, 0.84, 1))
fig.savefig(os.path.join(run, "fe_total.png"), dpi=120)
print("wrote", os.path.join(run, "fe_total.png"), "objects:", len(dense_s), "excluded types:", excluded)
