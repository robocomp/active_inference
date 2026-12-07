# PR1c: the Student-t predictive spreads (round 1)

Why. A class prior built from n products is used for the NEXT product. If the class mean and variance are unknown, the predictive for a
new instance is a Student-t with nu = n - 1 degrees of freedom, location the sample mean and scale s*sqrt(1 + 1/n). The engine carries a
Gaussian, so it needs a variance: the t's own, s*sqrt(1 + 1/n)*sqrt(nu/(nu - 2)) (finite for nu > 2). Where a range or a band is used, the
t quantile enters: the select band is mean + t_{nu,0.999} * scale. Every number follows from n except the 0.999 coverage level of the select-band top, which is a CHOSEN level. The samples are
non-random products, so these are a LOWER bound on the honest spread of the class.

Reproduce: `python3 -I tools/pr1c_predictive_spreads.py` (scipy). Inputs: chair-part-dims.md and manufacturer-sizes.md tables, and the Kohler K-3519 / K-3979
lengths, widths, heights and tank depths cited in toilet.concept.toml (765/756 mm long, 540/460 wide, 794 high, tank 219 deep).

| quantity | n | mean | s | t scale | engine sd (t variance) | 0.999 band |
|---|---|---|---|---|---|---|
| chair H | 11 | 0.8005 | 0.0596 | 0.0622 | 0.0696 | 1.058 |
| chair seat_top / H | 11 | 0.5881 | 0.0434 | 0.0453 | 0.0507 | - |
| chair overall footprint (8 numbers pooled for w AND h; n_eff = 4 chairs) | 4 | 0.4829 | 0.0478 | 0.0535 | 0.0926 | - |
| toilet body depth (front-from-wall MINUS gap, 5; + 2 Kohler lengths) | 7 | 0.7129 | 0.0346 | 0.0370 | 0.0453 | - |
| toilet tank width (4 + 2 Kohler) | 6 | 0.4958 | 0.0371 | 0.0401 | 0.0517 | - |
| toilet lid height (5 + 2 Kohler) | 7 | 0.7824 | 0.0266 | 0.0284 | 0.0348 | 0.930 |
| toilet tank-to-wall gap | 5 | 0.0224 | 0.0056 | 0.0061 | 0.0087 | - |
| toilet tank depth (3 + 2 Kohler) | 5 | 0.2066 | 0.0140 | 0.0153 | 0.0216 | - |

Chair overall width / depth. The W x D order of Domino (0.405 x 0.455), Casale (0.457 x 0.521) and CH33T (0.55 x 0.48) is not labelled in the
source and the PDFs are not in the repo; only Fenri is labelled (W 0.53 x D 0.465). The order is treated as UNKNOWN: all eight numbers
serve both w and h. Reading it either way moves the depth sd from 0.011 to 0.048 and flips the sign of W - D, so a prior that commits to one order
claims a footprint aspect the source does not support. (Cost: the footprint carries no aspect information; facing is decided by the parts.)

Toilet depth. The TOTO/Gerber/FGI column is the bowl front measured FROM THE WALL and the tank stands 0.022 OFF that wall, so the body is
0.716 - 0.022 = 0.694 (per product: 0.680, 0.690, 0.700, 0.684, 0.715). The first PR1c commit ADDED the gap (0.738). The Kohler lengths (0.765, 0.756) are
product lengths, tank back to bowl front; pooled with the five the body depth is 0.713 +- 0.045, which covers both families.
Scope: every toilet here is a North-American close-coupled pan. Wall-hung and back-to-wall pans are not in the sample; the predictive does not widen for a
population nobody measured.
