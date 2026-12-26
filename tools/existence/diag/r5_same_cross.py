import sys; sys.path.insert(0,"/home/pbustos/robocomp/components/active_inference.worktrees/view-information")
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tools.existence import envelope_ab as E
CROSS="/home/pbustos/robocomp/components/active_inference/room_concept/estimation_scripts/crossing"
TOURS=["tourEN","tourEO","tourEP","tourEQ"]; CLS=["table","sofa","chair","bed"]
ctx_of=E.real_ctx_factory(CROSS)
real=lambda s: bool(s) and not s.startswith("?")
res=defaultdict(Counter); pairs=defaultdict(Counter); unr=defaultdict(Counter)
for arm in ("off","on"):
  for t in TOURS:
    ctx=ctx_of(t); d=Path(f"/tmp/envelope_ab/{arm}/{t}")
    for c in CLS:
      g=E.read_csv(d/f"gate_{c}.csv"); dets=E.read_csv(d/f"dets_{c}.csv")
      if g is None or dets is None or len(g)==0: continue
      g=g[g.assigned_replay==1]
      m=g.merge(dets[["stamp_ms","cycle","det","x","y"]].drop_duplicates(["stamp_ms","cycle","det"]),on=["stamp_ms","cycle","det"],how="left")
      cs=dict(zip(dets.cycle.astype(int),dets.stamp_ms.astype(int)))
      gt={}
      for cy,x,y,i in E.read_births(d/f"tracker_{c}.log"): gt[i]=E.match_birth(ctx,f"{c}_concept",E.nearest_stamp(cs,cy),x,y)
      for cy,x,y,i in E.read_births(d/f"tracker_{c}.log","live"):
        if i not in gt: gt[i]=E.match_birth(ctx,f"{c}_concept",E.nearest_stamp(cs,cy),x,y)
      for r in m.itertuples():
        band="far" if r.e_raw_m>0.5 else "near"
        if r.x!=r.x: k="UNRESOLVED"; why="nodet"; dg=ng=None
        else:
          dg=E.match_birth(ctx,f"{c}_concept",int(r.stamp_ms),r.x,r.y); ng=gt.get(str(r.track_id),"?nobirth")
          if real(dg) and real(ng): k="SAME" if dg==ng else "CROSS"
          else: k="UNRESOLVED"; why=f"det:{dg or 'phantom'}|node:{ng or 'phantom'}"
        res[(arm,c,band)][k]+=1; res[(arm,c,band,t)][k]+=1
        if k=="CROSS" and band=="far": pairs[(arm,c)][(dg,ng)]+=1
        if k=="UNRESOLVED": unr[(arm,c,band)][why]+=1
L=[]
for c in CLS:
  for arm in ("off","on"):
    for band in ("far","near"):
      r=res[(arm,c,band)]; L.append(f"{c:6}{arm:4}{band:5} SAME={r['SAME']:5} CROSS={r['CROSS']:5} UNRES={r['UNRESOLVED']:5}")
L.append("\nper tour (far)")
for c in CLS:
  for arm in ("off","on"):
    for t in TOURS:
      r=res[(arm,c,"far",t)]; L.append(f"{c} {arm} {t} S={r['SAME']} C={r['CROSS']} U={r['UNRESOLVED']}")
L.append("\nCROSS pairs far (det_gt -> node_gt)")
for (arm,c),p in sorted(pairs.items()):
  L.append(f"{c} {arm}: "+"; ".join(f"{a}->{b}:{n}" for (a,b),n in p.most_common(8)))
  if c=="sofa": L.append(f"   armchair-involved: {sum(n for (a,b),n in p.items() if 'ARMCHAIR' in str(a).upper() or 'ARMCHAIR' in str(b).upper())} of {sum(p.values())}")
L.append("\nUNRESOLVED reasons")
for k,v in sorted(unr.items()): L.append(f"{k}: "+"; ".join(f"{w}:{n}" for w,n in v.most_common(4)))
open("/tmp/r5diag/r5_same_cross.txt","w").write("\n".join(L)+"\n"); print("\n".join(L))
