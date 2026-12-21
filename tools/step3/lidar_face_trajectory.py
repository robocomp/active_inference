import csv,glob,sys
T={'sofa_11':(1.8,.92),'sofa_12':(1.8,.92),'sofa_17':(1.8,.92),'sofa_25':(1.8,.92),'sofa_13':(1.1,1.),'sofa_16':(1.1,1.)}
import numpy as np
from concurrent.futures import ProcessPoolExecutor
def one(a):
    t,arm=a
    R=[r for r in csv.DictReader(open(glob.glob(f'/home/pbustos/replay_tapes/lidar_face/out_a3/{t}_*_{arm}.csv')[0]))]
    g=T[t];o=[]
    for u in (0,2,10,50,200,len(R)-1):
        if u>=len(R):continue
        r=R[u];w,d,sw,sd=[float(r[k]) for k in('w','h','std_w','std_h')]
        if abs(w-g[0])+abs(d-g[1])>abs(d-g[0])+abs(w-g[1]):w,d,sw,sd=d,w,sd,sw
        o.append(f'{u}: {w:.2f}±{sw:.3f} x {d:.2f}±{sd:.3f} z({(w-g[0])/sw:+.0f},{(d-g[1])/sd:+.0f})')
    return t,arm,o
if __name__=='__main__':
    with ProcessPoolExecutor(8) as p:
        for t,arm,o in p.map(one,[(t,a) for t in T for a in('base','lf')]): print(t,arm,'\n   '+'\n   '.join(o))
