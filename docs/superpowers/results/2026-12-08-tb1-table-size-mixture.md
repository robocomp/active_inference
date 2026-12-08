# TB1 — the table's size prior as a type × swap mixture (2026-12-08)

Reproduce: `python3 -I tools/tb1_table_size_mixture.py` (scipy). Every number is a printed product dimension from the sources
below; none was measured on a Webots world, and none was tuned against the TB1 tests.

## Sources
- **[IKEA-T]** IKEA US "Buying guide: Tables" (tables_dec_2020.pdf): dining tables, fixed size or CLOSED size of extendables;
  bar, wall-mounted, gateleg and drop-leaf tables left out.
- **[MFR]** `docs/superpowers/results/2026-12-05-manufacturer-sizes.md`, "Table" (dining and coffee manufacturer sheets).
- **[IKEA-C]** IKEA GB coffee-tables category page (W × D in the product names), read 2026-12-08.
- **[IKEA-D]** IKEA Turkey "What are the standard desk dimensions?" (desk W × D; "desk height usually 70–75 cm"), read 2026-12-08.
- **[IKEA-P]** (round 1, review I2) the ikea.com product pages of 21 of the [IKEA-T] dining tables, height read 2026-12-08 — the
  dining HEIGHT sample is now those products plus the 7 [MFR] sheets (n = 28), the same products as dining L and S (no height
  found for BARKARBY, TINGBY, VANGSTA).
- **Type weights** (round 1, review Q2; the owner's choice): household ownership shares — dining 0.87 (Harris Poll UK: 87% of UK
  households have a dining table or a table used as one), coffee 0.925 (Statista, Denmark 2018: roughly 90–95% have couch, coffee
  table and TV in the living room; midpoint), desk 0.33 (PROXY — CIN consumer research 2023: 33% of surveyed people work from a
  dedicated home office; no desk-ownership statistic found; understates bedroom and children's desks). Normalised 0.409 / 0.435 /
  0.155. Three surveys of different country, year and definition: order-of-magnitude weights, not precise.

## Procedure (as PR1c)
Per type and per axis, the Student-t posterior predictive of the sample: sd = s·√(1 + 1/n)·√(ν/(ν − 2)), ν = n − 1. The desk
height has no sample, only the printed 70–75 cm range: its uniform moments (0.725 ± 0.0144). For the c2v table each type enters
with its w ↔ h swap at half weight (8 components). Type weights: the ownership shares above; dining's is split EQUALLY between
rectangular and square/round — an uncited convention (no source found for that split).

## Output
```
dining (rectangular)
  L      n=33 mean 1.6176 s 0.3804 t-scale 0.3861 engine sd 0.3988
  S      n=33 mean 0.8729 s 0.1113 t-scale 0.1130 engine sd 0.1167
  H      n=28 mean 0.7519 s 0.0155 t-scale 0.0158 engine sd 0.0164
dining (square / round)
  D      n=11 mean 1.0218 s 0.3462 t-scale 0.3616 engine sd 0.4042
  H      n=28 mean 0.7519 s 0.0155 t-scale 0.0158 engine sd 0.0164
coffee
  L      n=22 mean 0.9855 s 0.2429 t-scale 0.2483 engine sd 0.2611
  S      n=22 mean 0.6975 s 0.1350 t-scale 0.1380 engine sd 0.1451
  H      n= 5 mean 0.3834 s 0.0516 t-scale 0.0565 engine sd 0.0799
desk
  H      range 0.70-0.75 uniform: mean 0.7250 sd 0.0144
  L      n=11 mean 1.1645 s 0.3058 t-scale 0.3194 engine sd 0.3571
  S      n=11 mean 0.5964 s 0.1236 t-scale 0.1291 engine sd 0.1444

mixture moments: w = h: 0.967115 +- 0.395574   H: 0.587299 +- 0.187216

```
The overall moments are the engine's Gaussian class prior (AI2PriorFootprint*/AI2PriorDepth*/AI2PriorHeight*). Since round 1
(review Q5) the loader DERIVES them from the manifest rows; a config that still sets one of those keys is refused.

## Not covered
- TV stands / low media units (one of the threerooms "Table" protos) are not in the sample; the coffee type (H 0.38 ± 0.08) is
  the nearest.
- Round tables are covered in SIZE (dining square/round) but the countable model's solid is a box, so a round top is fitted as
  its bounding square. Round 0 recorded it as a known failure; since round 1 (camera free space) `tb1_table_test` scene (b)
  passes its NEES bound and asserts it.
