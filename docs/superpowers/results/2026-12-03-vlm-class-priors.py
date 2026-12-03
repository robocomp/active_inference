#!/usr/bin/env python3 -I
"""VL1: class-level prior elicitation from a local text-only LLM (ollama). Offline, generic prompts.
Run: python3 -I 2026-12-03-vlm-class-priors.py   (writes the .json next to this file; the .md is built by --md)
Reproducible modulo sampling: sample k of parameter p uses seed = 1000*idx(p)+k, temperature 0.8."""
import json, sys, os, statistics as st, urllib.request, datetime, re

MODEL = "gemma4:12b"; URL = "http://localhost:11434"; K = 5; TEMP = 0.8
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "2026-12-03-vlm-class-priors.json")

# (class, key, description, unit) -- descriptions are generic; no world, robot, product.
P = {
 "bed": [("width", "overall width of the mattress of an adult bed (single, double, queen and king all included)"),
  ("length", "overall length of the mattress of an adult bed"),
  ("mattress_top_height", "height of the top surface of the mattress above the floor"),
  ("mattress_thickness", "thickness of the mattress itself"),
  ("frame_extra_width", "how much wider the bed frame is than the mattress, in total over both sides together"),
  ("headboard_top_height", "height of the top edge of the headboard above the floor (0 if there is none)"),
  ("footboard_top_height", "height of the top edge of the footboard above the floor (0 if there is none)"),
  ("bedding_thickness", "thickness of the bedding (duvet or blanket) lying on top of the mattress"),
  ("wall_standoff", "gap between the back of the headboard and the wall when a bed stands with its head against a wall")],
 "nightstand": [("width", "width (left to right) of a bedside table"), ("depth", "depth (front to back) of a bedside table"),
  ("height", "height of a bedside table above the floor"),
  ("wall_standoff", "gap between the back of a bedside table and the wall behind it")],
 "toilet": [("bowl_width", "maximum width of a floor-standing toilet"),
  ("total_depth", "depth of a floor-standing toilet with cistern, from the back of the cistern to the front of the bowl"),
  ("rim_height", "height of the top of the seat rim above the floor"),
  ("total_height", "total height of a toilet including the cistern, above the floor"),
  ("wall_standoff", "gap between the back of the cistern and the finished wall behind it")],
 "chair": [("seat_width", "width of the seat of a dining or office chair"), ("seat_depth", "front-to-back depth of the seat of a dining chair"),
  ("seat_height", "height of the top of the seat above the floor"),
  ("back_height", "height of the backrest above the seat surface (top of backrest minus seat height)"),
  ("seat_thickness", "thickness of the seat slab or cushion"),
  ("leg_width", "cross-section width of one chair leg"),
  ("wall_gap", "gap between the chair and the wall when it is pushed against a wall")],
 "refrigerator": [("width", "width of a freestanding household refrigerator or fridge-freezer"),
  ("depth", "depth of a freestanding household refrigerator, door handle excluded"),
  ("height", "height of a freestanding household refrigerator or fridge-freezer"),
  ("wall_standoff", "gap between the back of a household refrigerator and the wall behind it, for ventilation")],
 "hood": [("width", "width along the wall of a kitchen extractor hood (cooker hood)"),
  ("depth", "depth out from the wall of a kitchen extractor hood canopy"),
  ("body_height", "vertical height of the body of a kitchen extractor hood canopy"),
  ("lower_edge_height", "height of the lower edge of a wall-mounted kitchen extractor hood above the floor"),
  ("wall_standoff", "gap between the back of a wall-mounted kitchen extractor hood and the wall")],
 "table": [("width", "length of the longer side of a dining table top, small to large tables"),
  ("depth", "length of the shorter side of a dining table top"),
  ("height", "height of the top surface of a dining table above the floor"),
  ("top_thickness", "thickness of a dining table top slab"),
  ("leg_width", "cross-section width of one dining table leg")],
}
UNIT = "metres"
def prompt(cls, desc):
    return (f"You are a furniture-dimensions reference. Consider real {cls}s found in homes in Europe. "
            f"Quantity: {desc}. Give your estimate of the 5th percentile, the median (50th) and the 95th percentile "
            f"of this quantity over the real population of such furniture, in {UNIT}. "
            'Answer with strict JSON only, exactly: {"p05": <number>, "p50": <number>, "p95": <number>} with numbers in metres (for example 0.45).')

def ask(p, seed):
    body = {"model": MODEL, "stream": False, "think": False, "format": "json",
            "messages": [{"role": "user", "content": p}],
            "options": {"temperature": TEMP, "seed": seed, "num_predict": 200}}
    r = urllib.request.Request(URL + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))["message"]["content"]

def parse(txt):
    try:
        d = json.loads(txt); v = [float(d["p05"]), float(d["p50"]), float(d["p95"])]
        return v if v[0] <= v[1] <= v[2] else None
    except Exception:
        return None

def main():
    tags = json.load(urllib.request.urlopen(URL + "/api/tags"))["models"]
    digest = next(m["digest"] for m in tags if m["name"] == MODEL)
    res = {"model": MODEL, "digest": digest, "date": str(datetime.date.today()), "K": K, "temperature": TEMP, "unit": UNIT,
           "prompt_template": prompt("<class>", "<description>"), "classes": {}}
    i = 0
    for cls, ps in P.items():
        res["classes"][cls] = {}
        for key, desc in ps:
            i += 1; pr = prompt(cls, desc); samples = []; raw = []
            for k in range(K):
                t = ask(pr, 1000 * i + k); raw.append(t); samples.append(parse(t))
            ok = [s for s in samples if s]
            e = {"description": desc, "prompt": pr, "seeds": [1000 * i + k for k in range(K)], "raw": raw, "samples": samples, "n_ok": len(ok)}
            if ok:
                e["median_p05"] = st.median(s[0] for s in ok); e["median_p50"] = st.median(s[1] for s in ok)
                e["median_p95"] = st.median(s[2] for s in ok)
                e["wide_p05"] = min(s[0] for s in ok); e["wide_p95"] = max(s[2] for s in ok)
                e["p50_min"] = min(s[1] for s in ok); e["p50_max"] = max(s[1] for s in ok)
            res["classes"][cls][key] = e
            print(cls, key, e.get("median_p05"), e.get("median_p50"), e.get("median_p95"), "ok", len(ok), flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
# Cited conventions (typical range lo,hi in metres; from general knowledge, approximate; None = no source).
C = {
 ("bed","width"):((0.80,1.80),"EN 1957 / common sizes 90,140,160,180 cm"),
 ("bed","length"):((1.90,2.00),"EN 1957 / common sizes 190-200 cm"),
 ("bed","mattress_thickness"):((0.15,0.30),"retail convention, no standard"),
 ("nightstand","width"):((0.40,0.60),"brief convention 40-60 cm"),
 ("nightstand","height"):((0.45,0.65),"convention: level with mattress top"),
 ("toilet","rim_height"):((0.38,0.46),"EN 997 / EN 33 WC pans, approx. from memory"),
 ("chair","seat_height"):((0.43,0.47),"dining convention; EN 1335 office 0.40-0.52"),
 ("chair","seat_depth"):((0.38,0.48),"dining convention, no standard cited"),
 ("refrigerator","width"):((0.55,0.60),"kitchen modular grid 0.60 m / 0.56 niche"),
 ("refrigerator","depth"):((0.60,0.65),"kitchen modular grid depth 0.60 m"),
 ("refrigerator","height"):((0.85,2.00),"undercounter 0.85 to tall 1.85-2.00 (EN 62552 is performance only)"),
 ("hood","width"):((0.60,0.90),"hob-matched 60/90 cm convention"),
 ("hood","lower_edge_height"):((1.55,1.65),"hob 0.90 m + >=0.65 m clearance (EN 60335-2-31 / maker convention)"),
 ("table","height"):((0.72,0.76),"dining table convention"),
 ("table","depth"):((0.80,0.90),"dining table convention"),
}
def flags(e, c):
    f = []
    if e["n_ok"] < K: f.append(f"malformed {K-e['n_ok']}/{K}")
    if e["n_ok"] and (e["p50_max"]-e["p50_min"]) > 0.5*max(e["median_p50"],1e-9): f.append("samples disagree")
    if c:
        lo, hi = c; a, b = e["median_p05"], e["median_p95"]; m = e["median_p50"]
        if hi < a or lo > b: f.append("DISAGREE (cited range outside VLM 5-95)")
        elif not (lo <= m <= hi): f.append("VLM median outside cited range")
        else: f.append("agree")
    return "; ".join(f) or "-"
def md():
    r = json.load(open(OUT)); L = [f"# VLM class priors ({r['model']}, digest {r['digest'][:12]}, {r['date']})", "",
      f"Text-only, K={r['K']} fresh samples per parameter, temperature {r['temperature']}, metres. Combined = median of per-sample p05/p50/p95 (spread = min-max of sample medians). "
      "Cited ranges are general-knowledge conventions, approximate; 'no source' where none is known. A cross-check, never a point value.", ""]
    for cls, ps in r["classes"].items():
        L += [f"## {cls}", "", "| parameter | VLM 5 / 50 / 95 | wide 5-95 | p50 spread | cited | flag |", "|---|---|---|---|---|---|"]
        for k, e in ps.items():
            c = C.get((cls, k)); cs = f"{c[0][0]}-{c[0][1]} ({c[1]})" if c else "no source"
            if e["n_ok"]:
                L.append(f"| {k} | {e['median_p05']:.3g} / {e['median_p50']:.3g} / {e['median_p95']:.3g} | {e['wide_p05']:.3g}-{e['wide_p95']:.3g} | {e['p50_min']:.3g}-{e['p50_max']:.3g} | {cs} | {flags(e, c[0] if c else None)} |")
            else: L.append(f"| {k} | all malformed | | | {cs} | malformed |")
        L.append("")
    open(os.path.join(HERE, "2026-12-03-vlm-class-priors.md"), "w").write("\n".join(L))
if "--md" in sys.argv: md()
else: main(); md()
