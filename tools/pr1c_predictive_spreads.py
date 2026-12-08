import math, statistics as st
from scipy import stats
def pred(vals, name):
    n=len(vals); m=st.mean(vals); s=st.stdev(vals); nu=n-1
    scale=s*math.sqrt(1+1/n); sd_t=scale*math.sqrt(nu/(nu-2)) if nu>2 else float('nan')
    q999=m+stats.t.ppf(0.999,nu)*scale
    print(f"{name:28s} n={n:2d} mean {m:.4f} s {s:.4f} t-scale {scale:.4f} t-sd {sd_t:.4f} q999 {q999:.3f}")
    return m,s,scale,sd_t,q999
H=[.905,.813,.857,.826,.851,.74,.75,.80,.813,.74,.711]
pred(H,'chair H')
seat=[.495,.451,.451,.483,.470,.46,.46,.460,.508,.44,.480]
q=[s/h for s,h in zip(seat,H)]
pred(q,'chair seat_top/H')
# overall footprint numbers, order unknown except Fenri (W .53, D .465)
nums=[.53,.465,.405,.455,.457,.521,.55,.48]
pred(nums,'overall footprint (pooled 8)')
# n_eff=4 chairs
m=st.mean(nums); s=st.stdev(nums); n=4; nu=3
print('pooled, n_eff=4: scale',s*math.sqrt(1+1/n),'t-sd',s*math.sqrt(1+1/n)*math.sqrt(nu/(nu-2)))
# toilet
depth=[.710-.030,.710-.020,.725-.025,.706-.022,.730-.015,.765,.756]
pred(depth,'toilet body depth (5 TOTO/Gerber/FGI front-gap + 2 Kohler)')
tankw=[.494,.524,.512,.445,.540,.460]
pred(tankw,'toilet tank width (4+2 Kohler)')
Hl=[.775,.814,.781,.729,.790,.794,.794]
pred(Hl,'toilet lid H (5+2)')
gap=[.030,.020,.025,.022,.015]
pred(gap,'toilet gap')
bowlw=[.355,.368,.355,.370,.356]
pred(bowlw,'bowl w')
tankd=[.185,.205,.205,.219,.219]
pred(tankd,'tank depth (3 TOTO/FGI + 2 Kohler)')
