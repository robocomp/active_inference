"""TB1: the table's swap-mixture size prior, per furniture TYPE, as Student-t predictives (the PR1c procedure).

Reproduce: python3 -I tools/tb1_table_size_mixture.py   (scipy). Writes nothing; prints the per-type predictives, the 8-component
mixture the manifest carries ([[prior.size_mixture]] in common/concept_manifest/table.concept.toml) and its overall moments (the
countable config's AI2PriorFootprint*/AI2PriorDepth*/AI2PriorHeight* keys, which the loader requires to equal them).

Every number is a printed product dimension; none is from a Webots world. Sources (see the results note
docs/superpowers/results/2026-12-08-tb1-table-size-mixture.md):
  [IKEA-T]  IKEA US "Buying guide: Tables" (tables_dec_2020.pdf, ikea.com/us/en/files/pdf/2b/eb/2bebb482/tables_dec_2020.pdf), read
            (pdftotext). Fixed tables at their size; extendable tables at their CLOSED size; bar tables, wall-mounted, gateleg and
            drop-leaf tables, and entries printing no width (BJURSTA 45 1/4-65 3/8, INGATORP 43 1/4-61) are left out.
  [MFR]     docs/superpowers/results/2026-12-05-manufacturer-sizes.md "Table" (Lowe's/Hanover/Gabby/Masaya/Restoration Hardware
            dining sheets; Canyon Lane, Vitra, Louis Osier, Herman Miller coffee sheets), read 12-05.
  [IKEA-C]  IKEA GB coffee tables category page (ikea.com/gb/en/cat/coffee-tables-10716/), read 12-08: product names with W x D.
  [IKEA-D]  IKEA Turkey "What are the standard desk dimensions?" (ikea.com.tr/en/ideas/ideal-desk-dimensions), read 12-08: the
            adult desk products it links (W x D in the product slugs) and "the desk height is usually ... 70-75 cm".
"""
import math, statistics as st
from scipy import stats

IN = 0.0254
def inch(x): return round(x * IN, 4)

def pred(vals, name):
    n = len(vals); m = st.mean(vals); s = st.stdev(vals); nu = n - 1
    scale = s * math.sqrt(1 + 1 / n); sd_t = scale * math.sqrt(nu / (nu - 2))
    print(f"  {name:6s} n={n:2d} mean {m:.4f} s {s:.4f} t-scale {scale:.4f} engine sd {sd_t:.4f}")
    return m, sd_t

# ── dining, RECTANGULAR: (L, S) ─────────────────────────────────────────────────────────────────────────────────────────────
dining_rect = [  # [IKEA-T]
    (inch(63), inch(35 + 3/8)),        # BARKARBY (closed)
    (inch(47.25), inch(31.5)),         # EKEDALEN 47 1/4 x 31 1/2 (closed)
    (inch(70 + 7/8), inch(35 + 3/8)),  # EKEDALEN 70 7/8 x 35 3/8 (closed)
    (inch(61), inch(34.25)),           # INGATORP 61 x 34 1/4 (closed)
    (inch(47.25), inch(29.5)),         # INGO
    (inch(46.5), inch(29 + 1/8)),      # JOKKMOKK
    (inch(51 + 1/8), inch(31.5)),      # LANEBERG (closed)
    (inch(46.5), inch(29 + 1/8)),      # LERHAMN
    (inch(55 + 1/8), inch(30.75)),     # LISABO
    (inch(49.25), inch(29.5)),         # MELLTORP
    (inch(92.5), inch(39 + 3/8)),      # MÖCKELBY
    (inch(55 + 1/8), inch(33.5)),      # MÖRBYLÅNGA small
    (inch(86 + 5/8), inch(39 + 3/8)),  # MÖRBYLÅNGA large
    (inch(59 + 7/8), inch(37 + 3/8)),  # NORDVIKEN (closed)
    (inch(82 + 5/8), inch(41 + 3/8)),  # NORDVIKEN large (closed)
    (inch(49.25), inch(29 + 1/8)),     # NORRÅKER
    (inch(92.5), inch(39 + 3/8)),      # SKOGSTA
    (inch(70 + 7/8), inch(35 + 3/8)),  # TINGBY
    (inch(51 + 1/8), inch(27.5)),      # TOMMARYD
    (inch(53 + 1/8), inch(33.5)),      # TORSBY
    (inch(43.25), inch(26 + 3/8)),     # TÄRENDÖ
    (inch(47.25), inch(31.5)),         # VANGSTA (closed)
    (inch(63), inch(37 + 3/8)),        # VEDBO
    (inch(66 + 7/8), inch(30.75)),     # VÄSTANBY
    (inch(78.75), inch(35 + 3/8)),     # YPPERLIG
    (inch(59), inch(30.75)),           # ÖVRARYD
] + [  # [MFR] dining (closed / smallest size of each family as printed)
    (1.55, 1.067), (2.007, 0.991), (2.286, 1.067), (1.676, 0.94), (2.134, 0.94), (1.83, 0.94), (1.52, 0.914),
]
# ── dining, SQUARE or ROUND: one side / the diameter D ─────────────────────────────────────────────────────────────────────
dining_sq = [inch(41 + 3/8), inch(33.5), inch(29 + 1/8), inch(29.5), inch(57 + 1/8), inch(29 + 1/8), inch(27 + 3/8), inch(27.5)] \
    + [1.524, 1.22, 1.52]   # [IKEA-T] DOCKSTA, GAMLARED, LERHAMN sq, MELLTORP sq, MÖRBYLÅNGA round, NORRÅKER sq, STENSELE Ø/sq; [MFR] Adams, French Urn x2
# dining height: [MFR] 7 values + [IKEA-T] VEDBO H 29 1/2 (the only height the guide prints)
dining_H = [0.762, 0.787, 0.787, 0.775, 0.762, 0.787, 0.762, inch(29.5)]

# ── coffee: (L, S); round = (D, D) ──────────────────────────────────────────────────────────────────────────────────────────
coffee = [(0.90, 0.55), (1.18, 0.78), (0.75, 0.75), (1.80, 0.59), (0.70, 0.70), (0.88, 0.88), (0.98, 0.59), (1.07, 0.55),
          (1.10, 0.68), (1.30, 0.65), (1.14, 0.72), (0.88, 0.88), (0.84, 0.82), (0.75, 0.48), (0.80, 0.80), (0.90, 0.90),
          (0.90, 0.55)] \
    + [(1.10, 0.50), (0.76, 0.76), (0.889, 0.889), (1.143, 0.762), (0.92, 0.565)]   # [IKEA-C] 17 listed with sizes; [MFR] 5
coffee_H = [0.465, 0.385, 0.330, 0.387, 0.350]   # [MFR] (3 read + 2 snippet, as in manufacturer-sizes.md)

# ── desk: (L, S) ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
desk = [(1.20, 0.47), (1.55, 0.65), (1.40, 0.70), (0.65, 0.40), (1.10, 0.54), (1.20, 0.70), (1.20, 0.70), (1.60, 0.80),
        (0.66, 0.50), (1.05, 0.50), (1.20, 0.60)]   # [IKEA-D] adult desks, one per (product, size): TONSTAD, GULLABERG, RIDSPO,
                                                     # TORALD, FRYKSÅS, TRAVSPORT, TROTTEN, MITTZON 160, MITTZON 66, MICKE, ALEX
# desk height: [IKEA-D] "usually in the range of approximately 70-75 cm" — a RANGE, not a sample: uniform moments
desk_H = (0.725, 0.05 / math.sqrt(12))

types = []
print("dining (rectangular)")
types.append(("dining_rect", pred([l for l, s in dining_rect], "L"), pred([s for l, s in dining_rect], "S"), pred(dining_H, "H")))
print("dining (square / round)")
d = pred(dining_sq, "D")
types.append(("dining_square_round", d, d, pred(dining_H, "H")))
print("coffee")
types.append(("coffee", pred([l for l, s in coffee], "L"), pred([s for l, s in coffee], "S"), pred(coffee_H, "H")))
print("desk")
print(f"  H      range 0.70-0.75 uniform: mean {desk_H[0]:.4f} sd {desk_H[1]:.4f}")
types.append(("desk", pred([l for l, s in desk], "L"), pred([s for l, s in desk], "S"), desk_H))

# the swap mixture, equal type weights (no market-share source): component (w, h, H) and its swap image
K = len(types)
comps = []
for name, L, S, H in types:
    comps.append((1 / (2 * K), L, S, H)); comps.append((1 / (2 * K), S, L, H))
def moment(i):
    m = sum(c[0] * c[1 + i][0] for c in comps)
    v = sum(c[0] * (c[1 + i][1] ** 2 + (c[1 + i][0] - m) ** 2) for c in comps)
    return m, math.sqrt(v)
(mw, sw), (mh, sh), (mH, sH) = moment(0), moment(1), moment(2)
print(f"\nmixture moments: w = h: {mw:.4f} +- {sw:.4f}   H: {mH:.4f} +- {sH:.4f}")
print("\nmanifest rows:")
for name, L, S, H in types:
    print(f"[[prior.size_mixture]]\nname = \"{name}\"\nweight = {1 / K:.4f}\nlong_mean_m = {L[0]:.4f}\nlong_std_m = {L[1]:.4f}\n"
          f"short_mean_m = {S[0]:.4f}\nshort_std_m = {S[1]:.4f}\nheight_mean_m = {H[0]:.4f}\nheight_std_m = {H[1]:.4f}\n")
