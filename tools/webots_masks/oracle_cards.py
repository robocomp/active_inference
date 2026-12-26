"""Writes the sofa and armchair cards with the TRUE Webots part fractions (spec 2026-12-21-oracle-proportions). usage: oracle_cards.py SOFA_CARD ARMCHAIR_CARD OUT_DIR"""
import re, sys
def shape(arm, back, seat_top, arm_top):
    hf = 1 - back
    return dict(seat=dict(x_f=0.0, y_f=-0.5 + hf/2, w_f=1 - 2*arm, h_f=hf, z0_f=0.0, z1_f=seat_top), back=dict(x_f=0.0, y_f=0.5 - back/2, w_f=1.0, h_f=back, z0_f=0.0, z1_f=1.0),
                arm_left=dict(x_f=-(0.5 - arm/2), y_f=0.0, w_f=arm, h_f=1.0, z0_f=0.0, z1_f=arm_top), arm_right=dict(x_f=0.5 - arm/2, y_f=0.0, w_f=arm, h_f=1.0, z0_f=0.0, z1_f=arm_top))
def write(src, dst, arm_m, W):
    t = open(src).read(); P = shape(arm_m/W, 0.25, 0.45/0.805, 0.70/0.805)
    for name, kv in P.items():
        i = t.index(f'name = "{name}"'); j = t.find("[[shape.part]]", i); j = len(t) if j < 0 else j; blk = t[i:j]; nb = blk
        for k, v in kv.items(): nb, n = re.subn(rf"^{k} = [-0-9.]+", f"{k} = {v:.4f}", nb, flags=re.M); assert n == 1, (name, k)
        t = t[:i] + nb + t[j:]
    t, n = re.subn(r"^layer_spread_m = \[.*\]", "layer_spread_m = [0.125, 0.125, 0.0, 0.40, 0.25, 0.0]   # ORACLE: true parts, same formula", t, flags=re.M); assert n == 1
    open(dst, "w").write(t)
write(sys.argv[1], f"{sys.argv[3]}/sofa.oracle.concept.toml", 0.20, 1.80)
write(sys.argv[2], f"{sys.argv[3]}/armchair.oracle.concept.toml", 0.20, 1.10)
print("ok")
