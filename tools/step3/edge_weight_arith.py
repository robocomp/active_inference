# t of the candidate for the true sofa (1.80 x 0.92), sensor in front of it, wall `gap` behind the back. As written: d = diagonal.
# Alternative: d = how far the box itself reaches along THAT ray beyond r_in (its exit range), for a box hypothesis wider than the truth.
import math
Phi = lambda z: .5*(1+math.erf(z/math.sqrt(2)))
sr, step = .02, math.radians(.39979723)
def exit_range(phi, W, D, y0):      # ray from origin at bearing phi off the depth axis; box x in [-W/2,W/2], y in [y0,y0+D]
    s, c = math.sin(phi), math.cos(phi)
    y = min(y0+D, (W/2)*c/s if s > 0 else 1e9)
    return y/c if y >= y0 else None
print('dist gap | r_in r_out step | t as written (diagonal) | t with own chord, box width 1.9 / 2.2 / 2.6')
for y0 in (1.2, 2.0, 3.0):
    for gap in (.05, .2, .5):
        e = math.atan2(.90, y0); k = math.floor(e/step); pin, pout = k*step, (k+1)*step
        rin = y0/math.cos(pin); rout = (y0+.92+gap)/math.cos(pout)
        d = math.hypot(1.80, .92); t0 = Phi((rout-rin-d)/(sr*math.sqrt(2)))
        ts = []
        for W in (1.9, 2.2, 2.6):
            x = exit_range(pout, W, .92, y0); ts.append(Phi((rout-x)/(sr*math.sqrt(2))) if x else 1.)
        print(f'{y0:.1f} {gap:.2f} | {rin:.2f} {rout:.2f} {rout-rin:+.2f} | {t0:.1e} | ' + ' '.join(f'{t:.2f}' for t in ts))
