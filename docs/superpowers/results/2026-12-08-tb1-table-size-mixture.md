# TB1 — the table's size prior as a type × swap mixture (2026-12-08)

Reproduce: `python3 -I tools/tb1_table_size_mixture.py` (scipy). Every number is a printed product dimension from the sources
below; none was measured on a Webots world, and none was tuned against the TB1 tests.

## Sources
- **[IKEA-T]** IKEA US "Buying guide: Tables" (tables_dec_2020.pdf): dining tables, fixed size or CLOSED size of extendables;
  bar, wall-mounted, gateleg and drop-leaf tables left out.
- **[MFR]** `docs/superpowers/results/2026-12-05-manufacturer-sizes.md`, "Table" (dining and coffee manufacturer sheets).
- **[IKEA-C]** IKEA GB coffee-tables category page (W × D in the product names), read 2026-12-08.
- **[IKEA-D]** IKEA Turkey "What are the standard desk dimensions?" (desk W × D; "desk height usually 70–75 cm"), read 2026-12-08.

## Procedure (as PR1c)
Per type and per axis, the Student-t posterior predictive of the sample: sd = s·√(1 + 1/n)·√(ν/(ν − 2)), ν = n − 1. The desk
height has no sample, only the printed 70–75 cm range: its uniform moments (0.725 ± 0.0144). For the c2v table each type enters
with its w ↔ h swap at half weight (8 components). Type weights are EQUAL (0.25): a convention, not a measured frequency — no
source gives the share of dining / coffee / desk tables in homes.

## Output
```
dining (rectangular)
  L      n=33 mean 1.6176 s 0.3804 t-scale 0.3861 engine sd 0.3988
  S      n=33 mean 0.8729 s 0.1113 t-scale 0.1130 engine sd 0.1167
  H      n= 8 mean 0.7714 s 0.0146 t-scale 0.0155 engine sd 0.0183
dining (square / round)
  D      n=11 mean 1.0218 s 0.3462 t-scale 0.3616 engine sd 0.4042
  H      n= 8 mean 0.7714 s 0.0146 t-scale 0.0155 engine sd 0.0183
coffee
  L      n=22 mean 0.9855 s 0.2429 t-scale 0.2483 engine sd 0.2611
  S      n=22 mean 0.6975 s 0.1350 t-scale 0.1380 engine sd 0.1451
  H      n= 5 mean 0.3834 s 0.0516 t-scale 0.0565 engine sd 0.0799
desk
  H      range 0.70-0.75 uniform: mean 0.7250 sd 0.0144
  L      n=11 mean 1.1645 s 0.3058 t-scale 0.3194 engine sd 0.3571
  S      n=11 mean 0.5964 s 0.1236 t-scale 0.1291 engine sd 0.1444

mixture moments: w = h: 0.9972 +- 0.4209   H: 0.6628 +- 0.1679

```
The overall moments are what `table_concept/etc/countable.toml` carries as AI2PriorFootprint*/AI2PriorDepth*/AI2PriorHeight*
(the loader refuses a config whose keys differ from them by more than 5e-4).

## Not covered
- TV stands / low media units (one of the threerooms "Table" protos) are not in the sample; the coffee type (H 0.38 ± 0.08) is
  the nearest.
- Round tables are covered in SIZE (dining square/round) but the countable model's solid is a box, so a round top is fitted as
  its bounding square; see `tb1_table_known_failure_round`.
