import pandas as pd, numpy as np
from math import log
from scipy.special import gammaln
from scipy.optimize import minimize_scalar
def ll(nu,x,k): return np.sum(gammaln((k+nu)/2)-gammaln(k/2)-gammaln(nu/2)+k/2*np.log(k/nu)+(k/2-1)*np.log(x)-(k+nu)/2*np.log1p(k*x/nu))
print("class          n     T/k: p10   p50   p90   p99     nu   s: p10   p50   p90   p99   mean_log_s  frac_s<1")
for a in "bed chair hood nightstand refrigerator table toilet".split():
    P=[]
    for t in ("tourET","tourES","tourER"):
        g=pd.read_csv(f"/tmp/pone50/{t}_{a}.csv",dtype={"track_id":str}); g=g[(g.has_cov==1)&(g.z_rejected==0)]
        as_=g[g.assigned_replay==1]
        done=set(zip(as_.cycle,as_.det)); un=g[[z not in done for z in zip(g.cycle,g.det)]]
        un=un.dropna(subset=["p_one_seed"]); un=un.loc[un.groupby(["cycle","det"]).p_one_seed.idxmax()] if len(un) else un
        P+= [as_, un[un.p_one_seed>0.5]]
    d=pd.concat(P); ap=d.shape_applied==1
    T=(d.m2_centre+np.where(ap,d.shape_t,0)).to_numpy(float); k=(2+np.where(ap,d.shape_k,0)).astype(float)
    x=np.maximum(T/k,1e-9)
    r=minimize_scalar(lambda u:-(ll(np.exp(u),x,k)-u),bounds=(log(2),log(1e6)),method="bounded"); nu=np.exp(r.x)
    s=(nu+T)/(nu+k); q=lambda v:"".join(f"{z:7.2f}" for z in np.percentile(v,[10,50,90,99]))
    print(f"{a:13s}{len(d):5d} {q(x)} {nu:9.2f} {q(s)}   {np.log(s).mean():8.3f}  {np.mean(s<1):.2f}")
