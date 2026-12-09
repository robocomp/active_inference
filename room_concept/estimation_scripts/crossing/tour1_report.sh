#!/bin/bash
# tour1 post-run report (acceptance checks as GREPS and tables; NO thresholds: every number is printed with the quantity it is judged against).
# usage: bash tour1_report.sh [pass1_dir=tour1_p1] [pass2_dir=tour1w_p2] [base_dir=store3w_p2]     (dirs under crossing/)
# Doors come from the door_concept log + the world file; LTOM positions from the room frame -> world fitted from each run's gt_error.csv.
set -u
B=/home/pbustos/robocomp/components/active_inference; X=$B/room_concept/estimation_scripts/crossing; W=$B.worktrees; MS=$B/room_concept/estimation_scripts/scripts
P1=${1:-tour1_p1}; P2=${2:-tour1w_p2}; BASE=${3:-store3w_p2}
R1=${P1%_p1}; R2=${P2%_p2}   # memory dirs: tour1/tour1w, tour2/tour2w
hr() { echo; echo "=== $*"; }
hr "bin hashes (pins re-verified now; tour1_pins.txt = what the runner froze)"
for d in main-dc0d44d du1-0edea72 int6-db963bc; do (cd $W/live-bins/$d && sha256sum -c SHA256SUMS 2>&1 | sed "s#^#$d: #"); done
[ -f $X/tour1_pins.txt ] && cat $X/tour1_pins.txt
for r in $P1 $P2; do [ -f $X/$r/agents.txt ] && { echo "-- $r agents.txt (agent, exe, commit, real exe)"; cut -f1,2 $X/$r/agents.txt | sed "s#$X/##"; }; done

hr "4/4 legs per pass + landing gate"
for r in $R1:tour_p1.txt $R2:tour_p2.txt; do d=${r%%:*}; f=${r##*:}
  echo "-- $d"; grep -a "^=== \|^leg \|landing\|VOID" $X/$d/$f 2>/dev/null || echo "  (no $f)"; done
for r in $P1 $P2; do echo "-- $r legs.tsv"; [ -f $X/$r/legs.tsv ] && cut -f1-6 $X/$r/legs.tsv; echo "   $(cat $X/$r/landing.txt 2>/dev/null)"; done

hr "fps (controller [CTRL]) p10 / median, and agent cycle rates (gt_pose.tsv counters / elapsed s)"
for r in $P1 $P2 $BASE; do f=$X/$r/logs/controller.log
  [ -f $f ] && echo "$r [CTRL] fps $(grep -a "\[CTRL\] fps" $f | sed 's/.*fps=\([0-9.]*\).*/\1/' | sort -n | awk '{a[NR]=$1} END{if(NR) print "min",a[1],"p10",a[int(NR*.1)+1],"median",a[int(NR/2)+1]}')"
  g=$X/$r/gt_pose.tsv; [ -f $g ] && awk -F'\t' -v r=$r 'NR==2{t0=$1;a=$5;b=$6;c=$7;d=$8} NR>1{t1=$1;a1=$5;b1=$6;c1=$7;d1=$8} END{s=(t1-t0)/1000; if(s>0) printf "%s cycles/s: room_concept %.1f  ltsm_agent %.1f  door_concept %.1f  controller %.1f  (over %.0f s)\n", r,(a1-a)/s,(b1-b)/s,(c1-c)/s,(d1-d)/s,s}' $g
done
echo "(door step time vs base: compare door_concept cycles/s above with the $BASE row; the agent logs no per-step ms, so the mean period = 1/rate)"

hr "DU1: manifest line (must print: permanence 5.5e-05 moves/day) and config refusals"
for r in $P1 $P2; do echo "-- $r"; grep -a "\[manifest\] door" $X/$r/logs/door_concept.log | head -2; grep -a -i "REJECTED\|retired\|PERMANENCE NOT LOADED" $X/$r/logs/door_concept.log | head -3; done

hr "DU1/duplicates: doors listed from door_concept.log (NOT door_identities.csv / door_world_registration.csv: stale, no writer / operator-pick only); leaf side + hinge judged against the world file"
python3 -I - $X $P1 $P2 $B/../webots-shadow/worlds/piso/threerooms-piso-living.wbt <<'PY'
import csv, math, re, sys, os
X, runs, wbt = sys.argv[1], sys.argv[2:4], sys.argv[4]
# ---- world truth: DOOR_n pose from the .wbt, leaf hinge/swing from protos/Door.proto (jointAtLeft default TRUE => mirrorFactor -1:
# hinge at local (0.5*size.x+frameSize.x, -(0.5*size.y-0.5*frameSize.y)); the leaf opens toward local +x). Rooms either side from the layout (checked earlier).
SIDES = {'DOOR_0': ('y', {-1: 'room_1', 1: 'room_3'}), 'DOOR_1': ('y', {-1: 'room_1', 1: 'room_2'}), 'DOOR_2': ('x', {-1: 'room_2', 1: 'room_3'})}
txt = open(wbt).read().splitlines(); WD = {}
for i, l in enumerate(txt):
    m = re.match(r'\s*DEF (DOOR_\d) Door \{', l)
    if not m: continue
    blk = txt[i:i + 40]; blk = blk[:next((k for k, b in enumerate(blk) if k and re.match(r'\s*DEF ', b)), len(blk))]
    tr = next(re.match(r'\s*translation (\S+) (\S+)', b) for b in blk if re.match(r'\s*translation ', b))
    ro = next(re.match(r'\s*rotation (\S+) (\S+) (\S+) (\S+)', b) for b in blk if re.match(r'\s*rotation ', b))
    sz = next(re.match(r'\s*size (\S+) (\S+) (\S+)', b) for b in blk if re.match(r'\s*size ', b))
    left = [b for b in blk if 'jointAtLeft' in b]
    a = float(ro.group(3)) * float(ro.group(4)); c, s = math.cos(a), math.sin(a); R = lambda x, y: (c * x - s * y, s * x + c * y)
    cx, cy = float(tr.group(1)), float(tr.group(2)); hx, hy = R(0.5 * float(sz.group(1)) + 0.05, -(0.5 * float(sz.group(2)) - 0.025))
    sw = R(1, 0); axis, rooms = SIDES[m.group(1)]; comp = sw[1] if axis == 'y' else sw[0]
    WD[m.group(1)] = dict(c=(cx, cy), hinge=(cx + hx, cy + hy), into=rooms[1 if comp > 0 else -1], rooms=rooms, left=left)
for k, v in sorted(WD.items()):
    print(f"  world {k}: centre ({v['c'][0]:+.3f},{v['c'][1]:+.3f}) hinge ({v['hinge'][0]:+.3f},{v['hinge'][1]:+.3f}) leaf opens INTO {v['into']} (rooms {sorted(v['rooms'].values())}){'  [jointAtLeft overridden: CHECK]' if v['left'] else ''}")

def room1_fit(d):
    """world<-room_1 from gt_error.csv: est_* is the robot in the room_1 frame (continuous across the whole tour, no jump at any crossing),
    gt_*_world is the same robot in world. Rigid 2-D Procrustes over the rows where the robot is in room_1 (gt_y_world < 7.0)."""
    R = list(csv.DictReader(open(os.path.join(d, 'gt_error.csv'))))
    P = [(float(r['est_x']), float(r['est_y']), float(r['gt_x_world']), float(r['gt_y_world'])) for r in R if float(r['gt_y_world']) < 7.0]
    n = len(P); ex = sum(p[0] for p in P) / n; ey = sum(p[1] for p in P) / n; gx = sum(p[2] for p in P) / n; gy = sum(p[3] for p in P) / n
    sxx = sum((p[0] - ex) * (p[2] - gx) + (p[1] - ey) * (p[3] - gy) for p in P); sxy = sum((p[0] - ex) * (p[3] - gy) - (p[1] - ey) * (p[2] - gx) for p in P)
    th = math.atan2(sxy, sxx); c, s = math.cos(th), math.sin(th); tx, ty = gx - (c * ex - s * ey), gy - (s * ex + c * ey)
    res = sorted(math.hypot(p[2] - (c * p[0] - s * p[1] + tx), p[3] - (s * p[0] + c * p[1] + ty)) for p in P)
    return dict(th=th, t=(tx, ty), n=n, med=res[len(res) // 2], mx=res[-1]), (lambda x, y: (c * x - s * y + tx, s * x + c * y + ty)), (lambda x, y: (c * x - s * y, s * x + c * y))

PROTO = re.compile(r"\[proto\] entry mirror '(\w+)' .*? under room '(\w+)' \(t=\(([-\d.]+),([-\d.]+),[-\d.]+\) yaw=([-\d.]+)\)")
REST = re.compile(r"\[restore\] '(\w+)' RESTORED in remembered '(\w+)' at \(([-\d.]+),([-\d.]+)\) yaw=([-\d.]+) w=([\d.]+)")
LEAF = re.compile(r"\[(\w+)\] leaf side (inherited from the other room|from the graph).*?(?:P\(into\)=([\d.]+) P\(hinge \+x\)=([\d.]+) -> )?swing ([-+]\d)")
ACT = re.compile(r"\[actuator\] (?:OPEN|CLOSE) (\w+) -> provider door '(DOOR_\d)' .*?our door at world \(([-\d.]+), ([-\d.]+)\) m \[sim witness")
for run in runs:
    d = os.path.join(X, run); log = os.path.join(d, 'logs', 'door_concept.log')
    print(f"-- {run}: doors listed from {os.path.basename(log)} (proto/restore, leaf-side, actuator lines); world pose = sim-witness actuator line when the door was actuated, else room_1 frame -> world")
    if not os.path.exists(log) or not os.path.exists(os.path.join(d, 'gt_error.csv')): print("   missing log or gt_error.csv"); continue
    fit, W1, R1 = room1_fit(d)
    print(f"   room_1 -> world transform FITTED from {run}/gt_error.csv ({fit['n']} rows with the robot in room_1): yaw {fit['th']:+.4f} rad, t ({fit['t'][0]:+.3f},{fit['t'][1]:+.3f}); fit residual median {fit['med']:.3f} m, max {fit['mx']:.3f} m (the transform for room_2 / room_3 is not recoverable: est_* never leaves the room_1 frame)")
    room = '?'; visit = 0; D = {}
    for line in open(log, errors='replace'):
        if m := PROTO.search(line):
            visit += room != m.group(2); room = m.group(2); e = D.setdefault((room, visit, m.group(1)), {}); e.setdefault('pose', (float(m.group(3)), float(m.group(4)), float(m.group(5)))); e['mirror'] = True
        elif m := REST.search(line):
            visit += room != m.group(2); room = m.group(2); e = D.setdefault((room, visit, m.group(1)), {}); e['pose'] = (float(m.group(3)), float(m.group(4)), float(m.group(5))); e['w'] = float(m.group(6)); e['mirror'] = False
        elif m := LEAF.search(line):
            e = D.setdefault((room, visit, m.group(1)), {}); e['leaf'] = (m.group(2), m.group(3), m.group(4), int(m.group(5)))
        elif m := ACT.search(line):
            e = D.setdefault((room, visit, m.group(1)), {}); e['act'] = (m.group(2), float(m.group(3)), float(m.group(4)))
    print(f"   {len(D)} (room visit, door) entries (a visit = a stay in one room; room_1 is visited at the start and again at the end):")
    for (rm, vi, nm), e in sorted(D.items(), key=lambda kv: (kv[0][1], kv[0][2])):
        if 'pose' not in e: print(f"   {rm}#{vi}/{nm}: no proto/restore line (leaf/actuator lines only), skipped"); continue
        x, y, yaw = e['pose']; tag = 'entry mirror' if e['mirror'] else f"restored w={e['w']:.2f}"
        wpos = prov = None
        if 'act' in e: prov, wpos, src = e['act'][0], (e['act'][1], e['act'][2]), 'sim witness'
        elif rm == 'room_1': wpos = W1(x, y); src = f"room_1 fit (nearest DOOR_n by place: {min(WD, key=lambda k: math.dist(WD[k]['c'], wpos))}, {min(math.dist(WD[k]['c'], wpos) for k in WD):.2f} m)"; prov = min(WD, key=lambda k: math.dist(WD[k]['c'], wpos))
        head = f"   {rm}#{vi}/{nm} ({tag}) room-frame ({x:+.2f},{y:+.2f}) yaw {yaw:+.2f}"
        if prov is None: print(f"{head}: room frame, not comparable (no actuator line, and no world transform for {rm}); leaf statement {('swing %+d (%s)' % (e['leaf'][3], e['leaf'][0])) if 'leaf' in e else 'none'}"); continue
        wd = WD[prov]; dd = math.dist(wd['c'], wpos)
        out = f"{head} -> world ({wpos[0]:+.2f},{wpos[1]:+.2f}) via {src}; {prov} centre {dd:.2f} m away;"
        if 'leaf' not in e: print(out + " no leaf-side statement in the log"); continue
        how, pi, ph, sw = e['leaf']
        other = [r for r in wd['rooms'].values() if r != rm]
        if rm not in wd['rooms'].values(): print(out + f" {rm} is not a side of {prov} (sides {sorted(wd['rooms'].values())}), leaf not gradable"); continue
        claim = rm if sw > 0 else other[0]
        out += f"\n       leaf: log says swing {sw:+d} ({how}" + (f", P(into)={pi}" if pi else '') + f") = opens INTO {claim}; world {prov} opens INTO {wd['into']} -> {'MATCH' if claim == wd['into'] else 'MISMATCH'}"
        if ph is not None and rm == 'room_1':
            sgn = 1 if float(ph) >= 0.5 else -1; ax = R1(math.cos(yaw), math.sin(yaw)); hv = (sgn * ax[0], sgn * ax[1])
            tv = (wd['hinge'][0] - wd['c'][0], wd['hinge'][1] - wd['c'][1]); nt = math.hypot(*tv)
            dot = (hv[0] * tv[0] + hv[1] * tv[1]) / nt
            out += f"\n       hinge: P(hinge +x)={ph} -> hinge on the {'+x' if sgn > 0 else '-x'} jamb, world direction from centre ({hv[0]:+.2f},{hv[1]:+.2f}); world hinge direction ({tv[0]/nt:+.2f},{tv[1]/nt:+.2f}), dot {dot:+.2f} -> {'MATCH' if dot > 0 else 'MISMATCH'}"
        else:
            out += f"\n       hinge: P(hinge +x)={ph}: " + ("not stated at this line (inherited), not graded" if ph is None else "room frame, not comparable (orientation of this room's frame in world not recoverable)")
        print(out)
    ds = sorted(D.items(), key=lambda kv: (kv[0][1], kv[0][2]))
    print(f"   same-visit pairs, centre distance in the room frame (a duplicate door would sit at ~0; widths where restored):")
    for (a, ea), (b, eb) in [(p, q) for i, p in enumerate(ds) for q in ds[i + 1:]]:
        if a[:2] == b[:2] and 'pose' in ea and 'pose' in eb:
            print(f"      {a[0]}#{a[1]}: {a[2]} / {b[2]}  {math.hypot(ea['pose'][0]-eb['pose'][0], ea['pose'][1]-eb['pose'][1]):.2f} m apart (widths {ea.get('w', 'n/a')}, {eb.get('w', 'n/a')})")
PY

hr "DU1: sigma_s / sigma_w / sigma_h / sigma_recess while a door is UNSEEN (ai2_log.csv rows with npts==0; first, last, max per door) ; P(moved)"
python3 -I - $X/$P2/ai2_log.csv <<'PY'
import csv, sys, collections
try: R = list(csv.DictReader(open(sys.argv[1])))
except OSError: print("  no ai2_log.csv"); sys.exit()
by = collections.defaultdict(list)
for r in R: by[r['node']].append(r)
print(f"  {len(R)} rows, {len(by)} door nodes; columns std_s,std_w,std_h,std_recess")
for n, rs in sorted(by.items()):
    un = [r for r in rs if float(r['npts'] or 0) == 0]
    if not un: print(f"  {n}: {len(rs)} rows, none with npts==0 (this log only has rows while the door is measured)"); continue
    for k in ('std_s', 'std_w', 'std_h', 'std_recess'):
        v = [float(r[k]) for r in un if r.get(k) not in (None, '')]
        if v: print(f"  {n} {k}: unseen rows {len(un)}: first {v[0]:.4g} last {v[-1]:.4g} max {max(v):.4g}")
PY
echo "P(moved): door_concept at 0edea72f writes no P(moved) column or log line (grep found none); the posterior mixture is internal. std_* growth above is the observable."

hr "restores"
for r in $P2; do echo "restores:"; grep -a -c "RESTORED in remembered" $X/$r/logs/door_concept.log; done

hr "AP1: aff_<name>_approach per countable object (no agent prints an offer line; counts are from logs/events, objects from the repertory)"
for r in $P1 $P2; do echo "-- $r"; cat $X/$r/logs/*.log $X/$r/events.jsonl 2>/dev/null | grep -a -o "aff_[A-Za-z0-9_]*_approach" | sort | uniq -c | sort -rn | head -20; done
python3 -I - $X/$R2/repertory_after_p2.json <<'PY'
import json, sys, collections
try: d = json.load(open(sys.argv[1]))
except OSError: print("  no repertory_after_p2.json"); sys.exit()
c = collections.Counter(e['cls'] for e in d['entries']); print("  objects in ltom after pass 2:", dict(sorted(c.items())), "-> an approach node is expected per live object; confirm in the viewer/graph (aff_option_names on each aff_*_approach)")
PY

hr "LTOM recall (ltom_recall_report.py: $R2/report.txt)"
python3 -I $MS/ltom_recall_report.py $X/$R2 2>&1 | head -40
hr "LTOM stored positions vs the LIVING world's ground truth (newest keyframe, room frame -> world; nearest GT, no cutoff)"
F=$X/fixtures/three_rooms_objects_tour1
python3 -I - $F/gt_objects.tsv $X/$R1/repertory_after_p1.json $X/$P1/gt_error.csv $X/$R2/repertory_after_p2.json $X/$P2/gt_error.csv <<'PY'
import csv, json, math, sys
# ltom keyframes {x,y,yaw,room_key} are in the ROOM frame of room_key (repertory.h:78); gt_objects.tsv is WORLD.
# The only room->world transform a run has is room_1's: gt_error.csv pairs est_* (robot in the room_1 frame; continuous across every crossing)
# with gt_*_world, so it is FITTED here (rigid 2-D Procrustes over the rows with the robot in room_1, gt_y_world < 7.0). room_key 1 == room_1 is
# not assumed blindly: the nearest-GT distances below are the check (a wrong key would not land on a GT object).
try: gt = [l.split() for l in open(sys.argv[1]) if l.strip()]
except OSError: print("  fixture gt_objects.tsv missing"); sys.exit()
gt = [(g[0], float(g[1]), float(g[2])) for g in gt if len(g) >= 3]
unk = [g[0] for g in gt if g[1] == 0.0 and g[2] == 0.0]; gt = [g for g in gt if not (g[1] == 0.0 and g[2] == 0.0)]
print(f"  living GT objects with a pose: {len(gt)} (not placed in the file, skipped: {', '.join(unk) or 'none'})")
PREF = {'refrigerator': 'FRIDGE'}
def fit(path):
    R = list(csv.DictReader(open(path)))
    P = [(float(r['est_x']), float(r['est_y']), float(r['gt_x_world']), float(r['gt_y_world'])) for r in R if float(r['gt_y_world']) < 7.0]
    n = len(P); ex = sum(p[0] for p in P) / n; ey = sum(p[1] for p in P) / n; gx = sum(p[2] for p in P) / n; gy = sum(p[3] for p in P) / n
    sxx = sum((p[0]-ex)*(p[2]-gx) + (p[1]-ey)*(p[3]-gy) for p in P); sxy = sum((p[0]-ex)*(p[3]-gy) - (p[1]-ey)*(p[2]-gx) for p in P)
    th = math.atan2(sxy, sxx); c, s = math.cos(th), math.sin(th); tx, ty = gx - (c*ex - s*ey), gy - (s*ex + c*ey)
    res = sorted(math.hypot(p[2]-(c*p[0]-s*p[1]+tx), p[3]-(s*p[0]+c*p[1]+ty)) for p in P)
    return (lambda x, y: (c*x - s*y + tx, s*x + c*y + ty)), f"fitted room_1->world from {path.split('/')[-2]}/gt_error.csv ({n} rows): yaw {th:+.4f} rad, t ({tx:+.3f},{ty:+.3f}), fit residual median {res[len(res)//2]:.3f} m max {res[-1]:.3f} m"
for rep, errcsv in ((sys.argv[2], sys.argv[3]), (sys.argv[4], sys.argv[5])):
    try: E = json.load(open(rep))['entries']; W1, desc = fit(errcsv)
    except (OSError, KeyError) as ex: print(f"  {rep}: unreadable ({ex})"); continue
    print(f"  {rep.split('/')[-2]}/{rep.split('/')[-1]}: {len(E)} stored entries; {desc}")
    for e in sorted(E, key=lambda e: e['name']):
        k = max(e.get('keyframes') or [], key=lambda k: k['t_ms'], default=None)
        if k is None: print(f"   {e['name']:<16} no keyframe stored"); continue
        if k['room_key'] != 1: print(f"   {e['name']:<16} room frame, not comparable (room_key {k['room_key']}: no room->world transform for that room in this run; keyframe ({k['x']:+.2f},{k['y']:+.2f}))"); continue
        x, y = W1(k['x'], k['y']); n = min(gt, key=lambda g: math.hypot(g[1]-x, g[2]-y)); pre = PREF.get(e['cls'], e['cls'].upper())
        sc = [g for g in gt if g[0].startswith(pre)]; ns = min(sc, key=lambda g: math.hypot(g[1]-x, g[2]-y)) if sc else None
        print(f"   {e['name']:<16} room_1 ({k['x']:+.2f},{k['y']:+.2f}) -> world ({x:+.2f},{y:+.2f}); nearest GT {n[0]:<12} {math.hypot(n[1]-x, n[2]-y):.2f} m" + (f"; nearest {pre}* GT {ns[0]} {math.hypot(ns[1]-x, ns[2]-y):.2f} m" if ns else f"; no {pre}* GT object"))
PY
echo; echo "REPORT DONE"
