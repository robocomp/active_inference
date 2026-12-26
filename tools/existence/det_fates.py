#!/usr/bin/env python3
"""Detection fates per class and tour: do the detector's masks exist but fail to be assigned to the tracked node, or is there nothing?

usage: python3 -I tools/existence/det_fates.py CENSUS_DIR tour...
reads <CENSUS_DIR>/<tour>/dets_<class>.csv (tracker_replay --dets-csv) and tracker_<class>.csv (--existence-csv).
Ids are 17-digit integers: kept as strings.
"""
import csv, glob, math, os, sys


def quart(v):
    if not v:
        return "n/a"
    v = sorted(v)
    q = lambda p: v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))]
    return f"{q(0.25):.2f}/{q(0.5):.2f}/{q(0.75):.2f}"


def main(root, tours):
    for tour in tours:
        print(f"== {tour}")
        print(f"{'class':13} {'maskfrm':>7} {'detfrm':>6} {'dets':>6} {'assigned':>8} {'cand':>6} {'neither':>7} {'unassigned: n':>13} {'nearest q1/med/q3 m':>20} {'<=0.5m':>7} {'<=1.0m':>7} {'no node':>7}")
        for dpath in sorted(glob.glob(os.path.join(root, tour, "dets_*.csv"))):
            cls = os.path.basename(dpath)[5:-4]
            mask_frames = set()
            xpath = os.path.join(root, tour, f"tracker_{cls}.csv")
            if os.path.exists(xpath):
                with open(xpath, newline="") as f:
                    for r in csv.DictReader(f):
                        if r["looked"] == "1" and r.get("stamp_ms"):
                            mask_frames.add(r["stamp_ms"])
            det_frames, n, na, nc, nn = set(), 0, 0, 0, 0
            near, nonode, unassigned = [], 0, 0
            with open(dpath, newline="") as f:
                for r in csv.DictReader(f):
                    n += 1
                    det_frames.add(r["stamp_ms"])
                    if r["assigned_id"] != "0":
                        na += 1
                        continue
                    unassigned += 1
                    if r["cand_id"] != "0":
                        nc += 1
                    else:
                        nn += 1
                    m = float(r["nearest_m"])
                    if math.isnan(m):
                        nonode += 1
                    else:
                        near.append(m)
            p5 = f"{100.0 * sum(m <= 0.5 for m in near) / len(near):.0f}%" if near else "n/a"
            p10 = f"{100.0 * sum(m <= 1.0 for m in near) / len(near):.0f}%" if near else "n/a"
            print(f"{cls:13} {len(mask_frames):7d} {len(det_frames):6d} {n:6d} {na:8d} {nc:6d} {nn:7d} {unassigned:13d} {quart(near):>20} {p5:>7} {p10:>7} {nonode:7d}")
        print()
    print("cand = unassigned but fed a birth candidate; neither = unassigned and fed none; shares are of unassigned dets with a node alive")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
