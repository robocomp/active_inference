import sys; sys.path.insert(0,"/home/pbustos/robocomp/components/active_inference.worktrees/view-information")
import math, statistics as S
from collections import Counter, defaultdict
from pathlib import Path
from tools.existence import envelope_ab as E
CROSS="/home/pbustos/robocomp/components/active_inference/room_concept/estimation_scripts/crossing"
ctx_of=E.real_ctx_factory(CROSS); real=lambda s: bool(s) and not s.startswith("?")
c="chair"; out=[]; rows=[]
for t in ["tourEN","tourEO","tourEP","tourEQ"]:
  ctx=ctx_of(t); d=Path(f"/tmp/envelope_ab/on/{t}")
  g=E.read_csv(d/"gate_chair.csv"); dets=E.read_csv(d/"dets_chair.csv")
  cs=dict(zip(dets.cycle.astype(int),dets.stamp_ms.astype(int)))
  gt={}; born={}
  for who in("replay","live"):
    for cy,x,y,i in E.read_births(d/"tracker_chair.log",who):
      if i not in gt: gt[i]=E.match_birth(ctx,"chair_concept",E.nearest_stamp(cs,cy),x,y); born[i]=cy
  gg=g[g.assigned_replay==1].merge(dets[["stamp_ms","cycle","det","x","y"]].drop_duplicates(["stamp_ms","cycle","det"]),on=["stamp_ms","cycle","det"],how="left")
  gg["ngt"]=gg.track_id.map(lambda i: gt.get(str(i),"?nobirth"))
  gg["dgt"]=[E.match_birth(ctx,"chair_concept",int(s),x,y) if x==x else "?nodet" for s,x,y in zip(gg.stamp_ms,gg.x,gg.y)]
  cands={o.name:o for o in ctx.candidates("chair_concept")} if False else {o.name:o for o in ctx.candidates("chair_concept")}
  for r in gg[gg.e_raw_m<=0.5].itertuples():
    if real(r.dgt) and real(r.ngt) and r.dgt!=r.ngt: k="CROSS"
    elif not(real(r.dgt) and real(r.ngt)): k="UNRES"
    else: continue
    same=gg[(gg.cycle==r.cycle)&(gg.ngt==r.dgt)&(gg.det!=r.det)] if real(r.dgt) else gg.iloc[0:0]
    exist=any(gt[i]==r.dgt and born[i]<=r.cycle for i in gt) if real(r.dgt) else None
    rows.append((t,k,r.dgt,r.ngt,r.e_raw_m,r.m2_centre,r.shape_t,(r.stamp_ms,r.cycle,r.det),len(same)>0,exist))
  # GT dist
  w=lambda o:(o.x,o.y)
  out.append((t,cands))
L=[]
for k in("CROSS","UNRES"):
  R=[r for r in rows if r[1]==k]
  L.append(f"== {k} n={len(R)} distinct dets={len({r[7] for r in R})} med e_raw={S.median(r[4] for r in R):.3f} m2_centre={S.median(r[5] for r in R):.2f} shape_t={S.median(r[6] for r in R):.2f}")
  for t in ["tourEN","tourEO","tourEP","tourEQ"]:
    Rt=[r for r in R if r[0]==t]
    if Rt: L.append(f" {t} n={len(Rt)}: "+"; ".join(f"{a}->{b}:{n}" for (a,b),n in Counter((r[2] or 'phantom',r[3]) for r in Rt).most_common(6)))
  Rr=[r for r in R if r[2] and real(r[2])]
  dd={r[7] for r in Rr}; dd2={r[7] for r in Rr if r[8]}; dd3={r[7] for r in Rr if r[9]}
  L.append(f" real-det_gt dets={len(dd)}; right node took another mask same cycle: {len(dd2)}; right node already born: {len(dd3)}")
cd={}
for t,cands in out: cd[t]=cands
for (a,b),n in Counter((r[2],r[3]) for r in rows if r[1]=="CROSS").most_common(6):
  ds=[]
  for t,cands in out:
    if a in cands and b in cands: ds.append(math.hypot(cands[a].x-cands[b].x,cands[a].y-cands[b].y))
  L.append(f" GT dist {a}->{b} (n={n}): "+(f"{ds[0]:.2f} m" if ds else "n/a"))
open("r5_chair_near.txt","w").write("\n".join(L)+"\n"); print("\n".join(L))
