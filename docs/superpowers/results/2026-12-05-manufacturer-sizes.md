# Manufacturer-sourced size priors (continuation of 2026-12-05-sourced-class-priors.md)

Owner decision 12-05: source size priors from manufacturer dimension tables, several brands per class. Nothing under `worlds/heldout/` was read. No manifest was edited.

## How the sources were read (and what that limits)

- **READ** = I downloaded the PDF/HTML myself (curl) and extracted its text with `pdftotext`; where a drawing carried unlabeled numbers I rendered the page and looked at it. This is stronger than the earlier note, which relied on a summariser that could not open PDFs.
- **SNIPPET** = a search-result summary or retailer listing I did not open. Marked and kept out of the means unless stated.
- IKEA product pages (HEMNES, MALM, BRIMNES, ...) are JavaScript-rendered: `curl` returned a generic page or navigation only, in four countries. **IKEA remains unread.** Replaced by other brands.
- The sample is mostly US/UK retail. n is 3-7 per class, products not drawn at random, so "spread" is the spread **across the products I found**, not a market distribution. SD is the sample SD (n-1). Marked sources are in `/tmp` only while this session lives; URLs below are the durable reference.
- Unit: metres unless stated. 1 in = 25.4 mm.
- **Mixture weights from market share: not found** for bed sizes and fridge types (no source with shares was located). Components below are given with sample counts only, which are NOT market weights.

## Toilet

TOTO spec sheets (READ; the Drake drawing was rendered and each callout checked, the Nexus/Dartmouth callouts were assigned by analogy to the same drawing layout), Gerber and FGI/Easley sheets (READ, callouts partly inferred from the dimension block).

| product | brand | URL | bowl width | bowl front from wall | tank width | tank-top height | bowl rim height | tank depth | tank-to-wall gap |
|---|---|---|---|---|---|---|---|---|---|
| CST744SL Drake | TOTO | https://cdn11.bigcommerce.com/s-h7xitcpvze/content/products/specifications/TOTOST743SR01.pdf | 0.355 (14") | 0.710 (28") | 0.494 (19.5") | 0.775 (30.5") | 0.420 (16.5") | - | 0.030 (1.25") |
| CST794EF Nexus | TOTO | https://www.terrylove.com/pdf/cst794ef.pdf | 0.368 (14.5") | 0.710 (28") | - | 0.814 (32") | 0.410 (16.1") | 0.185 (7.25") | 0.020 (0.75") |
| CST754EF Dartmouth | TOTO | https://www.terrylove.com/pdf/cst754ef.pdf | 0.355 (14") | 0.725 (28.5") | 0.524 (20.6") | 0.781 (30.75") | 0.410 (16.1") | 0.205 (8.1") | 0.025 (1.1") |
| G0020311 (GUF21372 + G0028385) | Gerber | https://s3.amazonaws.com/s3.supplyhouse.com/product_files/Gerber_G0028385_Specification_Sheet.pdf | 0.370 (14.6") | 0.706 (27.75") | 0.512 (20.1") | 0.729 (28.75") | - (15" printed, label ambiguous) | - | 0.022 (0.875") |
| TL-5800AFH-EW Easley | FGI | https://pdf.lowes.com/productdocuments/560003b3-b230-4093-a61c-549afaa04218/67184399.pdf | 0.356 (14") | 0.730 (28.75") | 0.445 (17.5") | 0.790 (31.1") | 0.432 (17") | 0.205 (8") | 0.015 (0.6") |
| **Derived (mean +- SD, n)** | | | **0.361 +- 0.008 (5)** | **0.716 +- 0.011 (5)** | **0.494 +- 0.035 (4)** | **0.778 +- 0.031 (5)** | **0.418 +- 0.010 (4)** | **0.201 +- 0.011 (4)** | **0.022 +- 0.006 (5)** |

Derivation: arithmetic mean and sample SD of the column. Notes:
- Overall plan footprint is bowl width 0.36 by bowl-front 0.72 plus the tank-to-wall gap, i.e. **0.36 x 0.74**; the tank is wider (0.49) than the bowl. This contradicts the manifest's 0.58 x 0.73 (width too large) and agrees with the earlier Duravit 0.355 x 0.65.
- Height with tank lid 0.78 +- 0.03, not 0.90 +- 0.15. Rim 0.42 +- 0.01 (the ADA 17-19 in is seat top, which is rim + seat).
- Wall stand-off: the tank sits **0.022 +- 0.006 m** off a finished wall by the drawings' own gap callout, rough-in 12" (0.305 m) for four of five. Plan-view labels for 5.5" (0.14 m) are not tank depth (appears in all drawings; probably bolt/trap offset) and were not used.
- All five are North-American close-coupled pans. European wall-hung/back-to-wall types are not covered (Duravit D-Code in the prior note: 0.355 x 0.65). Confidence M.

## Nightstand

All READ. Brand is stated only where the sheet states it; the three Shopify-CDN sheets are one supplier's catalogue (items 119277, 120277, 119898), the other two a second supplier (Elsa, Lustro).

| product | brand/source | URL | W | D | H |
|---|---|---|---|---|---|
| Colston, oak veneer | supplier item 119277 | https://cdn.shopify.com/s/files/1/0924/4380/3993/files/119277_pds_en.pdf | 0.66 | 0.46 | 0.605 |
| ArtDeco, oak veneer | item 120277 | https://cdn.shopify.com/s/files/1/0924/4380/3993/files/120277_pds_en.pdf | 0.58 | 0.425 | 0.57 |
| Cabana S, oak veneer | item 119898 | https://cdn.shopify.com/s/files/1/0924/4380/3993/files/119898_pds_en.pdf | 0.50 | 0.49 | 0.63 |
| Elsa | spec sheet (Shopify store 0999/6782) | https://cdn.shopify.com/s/files/1/0999/6782/files/Elsa_nightstand_2137eda5-94f9-4533-afa4-4be28f524ab0.pdf | 0.40 | 0.39 | 0.50 |
| Lustro | same | https://cdn.shopify.com/s/files/1/0999/6782/files/lustro_nightstand_acd8b6c1-7bfc-4f41-8ce0-26e6d7fd1ddc.pdf | 0.52 | 0.45 | 0.48 |
| 5580340COM, Andover Oak | retailer PDF (Home Depot) | https://images.homedepot-static.com/catalog/pdfImages/ce/ce9f5a62-874c-4955-9193-943fa8bcd313.pdf | 0.602 | 0.418 | 0.648 |
| 5923216COM | Meriwood Industries (Dorel) | https://images.homedepot-static.com/catalog/pdfImages/5f/5f08362c-8644-4282-8165-438f28b56375.pdf | 0.50 | 0.396 | 0.616 |
| **Derived (n=7)** | | | **0.537 +- 0.085** | **0.433 +- 0.036** | **0.578 +- 0.065** |

Not square: W/D = 1.24. The manifest's 0.51 square, H 0.62 +- 0.10 is inside the spread for H and D but too deep (0.51 vs 0.43 +- 0.04). Confidence M. **Wall stand-off for nightstand: not found** (no manufacturer sheet states a gap).

## Bed

READ: Four Hands spec sheets, Vant spec sheet, Hanover (Home Depot) sheets, ComfortSleep sheet. Not found: any sheet giving a standard mattress-top height directly; frame excess is derived against the nominal US queen mattress 60 x 80 in (the Four Hands sheets give interior 60.7-60.8 x 80.5 in).

| product | brand | URL | overall W x L (m) | excess over mattress W / L (m) | headboard H | footboard H | floor-to-slat | other |
|---|---|---|---|---|---|---|---|---|
| 106113-010 upholstered | Four Hands | https://content.abt.com/documents/176928/four-hands-bed-106113-010-specification-sheet.pdf | 1.651 x 2.229 | 0.127 / 0.197 | 1.397 | 0.330 | 0.275 | side rail 0.178; mattress well depth 0.056 |
| 249200-001 solid oak | Four Hands | https://content.abt.com/documents/177027/four-hands-bed-frame-249200-001-specs.pdf | 1.784 x 2.400 | 0.260 / 0.368 | 1.385 | 0.660 | 0.261 | side rail 0.171 |
| Queen platform | Vant | https://cdn.shopify.com/s/files/1/0269/0970/4271/files/vant-bed-spec-sheet_6.pdf | 1.575 x 2.083 | 0.051 / 0.051 | none (H 0.356 total) | - | - | total H 0.356 |
| Hyde Park metal | Hanover | https://images.homedepot-static.com/catalog/pdfImages/ab/ab9e8c6c-b9dc-4036-8814-0ab7ea6b1520.pdf | 1.598 x 2.108 | 0.074 / 0.076 | 1.029 | - | - | |
| Mayfair metal | Hanover | https://images.homedepot-static.com/catalog/pdfImages/3b/3b9576f1-a5c9-4c29-be7a-f858bca0aad8.pdf | 1.598 x 2.108 | 0.074 / 0.076 | 1.029 | - | - | |
| Athens linen | Hanover | https://images.homedepot-static.com/catalog/pdfImages/a9/a97a23fc-66ed-42a4-8250-ac43fe4b309b.pdf | 1.588 x 2.057 | 0.064 / 0.025 | 1.226 | - | - | |
| Hampton hybrid mattress | ComfortSleep | https://ch3j39t5.media.zestyio.com/100038011_ComfortSleep_Hampton_Specs.pdf | - | - | - | - | - | mattress thickness 0.337 (13.25") |

| parameter | derived prior | derivation |
|---|---|---|
| frame excess, width | **median 0.074, mean 0.108 +- 0.079 (n=6)** | heavy-tailed: tight platform beds +0.05 to +0.07, headboard-and-footboard beds +0.13 to +0.26. Model as a mixture, not one Gaussian: ~4 of 6 products near 0.065 +- 0.012, 2 of 6 near 0.19 (counts, not market weights). |
| frame excess, length | median 0.076, mean 0.132 +- 0.130 (n=6) | same mixture: 4 of 6 near 0.055 +- 0.025; 2 near 0.28. |
| headboard height (products that have one) | **1.21 +- 0.18 (n=5)** | mean/SD of 1.397, 1.385, 1.029, 1.029, 1.226. One headboard-less platform (0.356 total) is a separate component. Manifest's 1.25 is inside this. |
| footboard height | 0.33 and 0.66 only (n=2) | no spread estimable. |
| floor to slat top | 0.268 +- 0.010 (n=2) | |
| mattress thickness | 0.337 (n=1 READ); 0.31 +- 0.03 (n=7 SNIPPET: retailer listings Beautyrest 13", 12", 13", Sealy 12.75", Snooze 13", Wayfair 12", generic 10", not opened) | |
| **mattress-top height** | **~0.58, range 0.56-0.61** | floor-to-slat 0.268 + mattress thickness 0.31 (listings) to 0.337 (read) = 0.58-0.605. This is derived from two frames; the manifest's 0.65 +- 0.10 is higher than both. Confidence L-M. |

Mattress sizes: Wikipedia "Bed size" (earlier note) is the only source for the size mixture; **no market-share source found** for weights. Wall stand-off for bed: **not found.**

## Hood

READ: Bosch (EU and US sheets), Fisher & Paykel (UK/US quick-reference guides).

| product | brand | URL | canopy depth | body (no chimney) | chimney / total height (min-max) | min height above hob |
|---|---|---|---|---|---|---|
| DWB099752B 90 cm | Bosch | https://media3.bsh-group.com/Documents/specsheet/en-IE/DWB099752B.pdf | not on sheet | 0.073 | chimney 0.687; total 0.760 | 0.55 elec / 0.65 gas |
| DWW09D650B 90 cm | Bosch | https://media3.bosch-home.com/Documents/specsheet/en-IE/DWW09D650B.pdf | 0.500 | 0.090 | chimney 0.582-0.864 (-0.974); total 0.672-1.064 | 0.55 / 0.65 |
| DKE906HIN 90 cm | Bosch | https://media3.bosch-home.com/Documents/specsheet/en-IN/DKE906HIN.pdf | 0.505 | - | total 0.600-0.840 (a second line on the sheet prints 0.890) | - |
| HCP36651UC 36" | Bosch US | (local copy of Bosch US sheet, 07/18) | 0.500 (19 11/16") | - | total 0.624-0.985 (ducted) | 0.61 / 0.76 (24" / 30") |
| 90cm Series 7 Box Chimney 50203 | Fisher & Paykel | https://www.fisherpaykel.com/on/demandware.static/-/Sites-fpa-master-catalog/default/dwd2eb08bd/QRG/UK/QRG-UK-50203.pdf | 0.500 | - | total 0.635-1.035 | - |
| 36" Series 7 Pyramid HC36PCW1 | Fisher & Paykel | (F&P quick reference guide, 2026) | 0.500 | - | total 0.535-0.975 | - |
| 90cm Series 7 Tilt Chimney 50124 | Fisher & Paykel | https://www.fisherpaykel.com/on/demandware.static/-/Sites-fpa-master-catalog/default/dw566b8bdc/QRG/UK/QRG-UK-50124.pdf | 0.380 | - | total 0.800-1.140 | - |

Not on a sheet (DEE928BSG: dimensions printed as an image; not read).

| parameter | derived prior | derivation |
|---|---|---|
| canopy depth | **0.50 +- 0.002 for 5 of 6; one tilt model 0.38** (all six: 0.481 +- 0.049) | the 0.50 m depth is a near-constant for chimney hoods; the tilt/slim type is a second component. The manifest's 0.50 +- 0.15 is far wider than the data. |
| canopy body thickness | 0.073 and 0.090 (n=2) | |
| total height, adjustable range midpoint | 0.82 +- 0.08 (n=7) | midpoints 0.835, 0.755, 0.970, 0.720, 0.805, 0.868 (0.672-1.064), 0.760 (DWB 0.687+0.073) |
| chimney length visible | ~0.70 +- 0.02 (n=3: 0.687, 0.723 mid, 0.679 mid of 0.497-0.861) | the chimney is telescopic; the range is 0.5-0.97 so the live value depends on ceiling. |
| lower-edge clearance above hob | 0.55-0.65 EU; 0.61-0.76 US | agrees with the earlier Miele (0.60/0.65). |

Wall stand-off: hood back is flush to the wall by construction (wall-mounted); **no sheet gives a gap**. Not found.

## Refrigerator

Heights are per type, not one Gaussian. READ: Bosch spec sheets, Samsung and Whirlpool/Frigidaire/F&P dimension sheets. The Bosch KGN39 rows are variants of one series, counted as five products but they are not independent.

| type | product | brand | URL | H | W | D |
|---|---|---|---|---|---|---|
| under-counter | KTR15NWEA | Bosch | https://media3.bsh-group.com/Documents/specsheet/nl-BE/KTR15NWEA.pdf | 0.850 | 0.560 | 0.580 |
| under-counter | KTL15NWEA | Bosch | https://media3.bosch-home.com/Documents/specsheet/no-NO/KTL15NWEA.pdf | 0.850 | 0.560 | 0.580 |
| under-counter | Rdgd 1400 (freestanding) | Liebherr | https://www.liebherr.com/en-gb/fridges-freezers/under-counter/appliances-3590879 | 0.850 | 0.550 | 0.607 |
| under-counter, integrated (aperture) | SUFNd 365i | Liebherr | same page | 0.82-0.88 | 0.60 | 0.56 |
| under-counter, integrated | K 31222 Ui | Miele | https://us.mieleusa.com/MieleMedia/docs/products/specs/pdf/cooling/K31222Ui.pdf | 0.82-0.88 | 0.597 | 0.550 |
| full-height (EU) | KGN39VW35G | Bosch | https://media3.bosch-home.com/Documents/specsheet/en-GB/KGN39VW35G.pdf | 2.03 | 0.60 | 0.66 |
| full-height (EU) | KGN39AIAT | Bosch | https://media3.bosch-home.com/Documents/specsheet/en-IE/KGN39AIAT.pdf | 2.03 | 0.60 | 0.665 |
| full-height (EU) | KGN39HIEP | Bosch | https://media3.bosch-home.com/Documents/specsheet/en-GB/KGN39HIEP.pdf | 2.04 | 0.60 | 0.66 |
| full-height (EU) | KGN39NW20 | Bosch | https://media3.bosch-home.com/Documents/specsheet/en-GB/KGN39NW20.pdf | 2.01 | 0.60 | 0.65 |
| full-height (EU) | KGN39AW32G | Bosch | https://media3.bosch-home.com/Documents/specsheet/en-GB/KGN39AW32G.pdf | 2.00 | 0.60 | 0.60 |
| full-height (US) | 17.5 cu ft Series 5 | Fisher & Paykel | https://www.fisherpaykel.com/on/demandware.static/-/Sites-fpa-master-catalog/default/dwaf69fcfd/QRG/US/QRG-US-26451.pdf | 1.715 (67.5") | 0.791 (31.1") | 0.695 (27.4") |
| full-height (US) | WRF540CWHZ 36" counter-depth | Whirlpool | https://www.canadianappliance.ca/pdf/whirlpool/refrigerator/WRF540CWHZ_quick-specs.pdf | 1.781 | 0.905 | 0.746 |
| full-height (US) | FGHF2367TD 36" | Frigidaire | https://frigidaire.bynder.com/m/28cab02aae2840ce/original/FGHF2367T_0517_CN-pdf.pdf | 1.775 | 0.914 | 0.724 |
| built-in tall (US) | BRF365200 | Samsung | https://image-us.samsung.com/SamsungUS/willitfit-pdfs/WillitFit_BRF365200.pdf | 2.118 (83 3/8") | 0.908 | 0.565 (22.25", no door) |

| parameter | derived prior | derivation |
|---|---|---|
| under-counter height | **0.85, spread ~0** (n=5; 0.82-0.88 is the slot adjustability) | all five state 85 cm or the 82-88 range; width 0.57 +- 0.02, depth 0.575 +- 0.022 |
| full-height EU height | **2.02 +- 0.016 (n=5)**, W 0.60, D 0.647 +- 0.027 | one brand, one series; treat as M-L |
| full-height US height | **1.76 +- 0.03 (n=3 read + F&P = 4)** | 1.715, 1.781, 1.775 and the Samsung/Dacor 1.778 SNIPPET; W 0.79-0.91, D 0.70-0.75 |
| single "height 1.90 +- 0.30" | the manifest value spans three modes (0.85 / 1.76 / 2.02) | a mixture with those centres; **component weights: no market-share source found.** |

Wall stand-off (rear air gap), READ: Samsung WillItFit 1" min rear (0.025), F&P 1 3/16" rear and sides, 2" top (0.030 rear), GE support page 1-2" rear (0.025-0.051; mid 0.038), Bosch KGN39 sheet: distance holders add about 3.5 cm of depth (0.035). **Mean 0.032 +- 0.006 (n=4)**; SNIPPET only: Samsung UK 25 mm, LG 50 mm, Liebherr 38 mm rear shaft and 13 mm hinge side. The manifest's 0.05 +- 0.02 is higher than the readable minima (they are minimum clearances, so the typical placed distance is plausibly larger; the sheets do not say).

## Table

READ unless noted.

**Dining** (height 0.77, depth/length per size):

| product | brand | URL | L (or dia) x D x H (m) |
|---|---|---|---|
| Bramble Hill expandable | Lowe's set PDF | https://pdf.lowes.com/productdocuments/eb927ad6-5b4a-4cbe-aed4-84430f9ffeb9/49698287.pdf | 1.55-1.98 x 1.067 x 0.762 |
| Porto acacia (6/8 seat) | Hanover | https://pdf.lowes.com/productdocuments/546079b4-4a69-48cc-a86d-aec6af81c1ca/65187708.pdf | 2.007 x 0.991 x 0.787; 2.286 x 1.067 x 0.787 |
| Adams round | Gabby | https://cdn.shopify.com/s/files/1/0679/0620/7985/files/ADAMS_ROUND_DINING_TABLE_-_GREY.pdf | dia 1.524 x 0.775 |
| AP dining (6/8 seat) | Masaya & Co | https://cdn.shopify.com/s/files/1/0643/8921/8498/files/2103_APDiningTable_B2B_Tearsheet_20250826_MasayaCo.pdf | 1.676 x 0.94 x 0.762; 2.134 x 0.94 x 0.762 |
| French Urn pedestal | Restoration Hardware | https://images.restorationhardware.com/content/catalog/tearsheets/DiningTables_FrenchUrnPedestal.pdf | 1.83-3.05 x 0.94-0.99 x 0.787; round 1.22/1.52 dia x 0.762 |
| Drifted Oak Parsons | Restoration Hardware | https://images.restorationhardware.com/content/catalog/tearsheets/DiningTables_DriftedOak_Parsons.pdf | 1.52-3.05 x 0.914-1.067 x 0.762 |

Derived: **height 0.771 +- 0.012 (n=7 sizes/families)**; rectangular six-seat depth **0.97 +- 0.06 (n=5)**; six-seat length 1.86 +- 0.13; round six-seater dia 1.52. All US retail catalogues; no European maker found. Confidence M.

**Coffee / side** (n small, separate classes):

| type | product | brand | URL | W x D x H (m) |
|---|---|---|---|---|
| coffee | Canyon Lane | (Shopify sheet) | https://cdn.shopify.com/s/files/1/0613/8894/7701/files/Canyon_Lane_Coffee_Table_SPEC.pdf | 1.10 x 0.50 x 0.465 |
| coffee | Eames coffee table square | Vitra | https://www.smow.de/pdf/Vitra_Eames%20Coffee%20Table%20Factsheet%20EN.pdf | 0.76 x 0.76 x 0.385 |
| coffee | Collins round | Louis Osier | https://cdn.shopify.com/s/files/1/3046/1876/files/Collins_Coffee_Table_Tear_Sheet.pdf | dia 0.889 x 0.330 |
| coffee (SNIPPET) | Eames rectangular | Herman Miller | https://www.hermanmiller.com/resources/3d-models-and-planning-tools/product-models/individual/eames-coffee-table-rectangular/ | 1.143 x 0.762 x 0.387 |
| coffee (SNIPPET) | Tun 920 | Herman Miller | tun_table_brochure_en_gb.pdf (page not retrievable) | 0.92 x 0.565 x 0.350 |
| side/end | Sivar end table | bigcommerce store | https://cdn11.bigcommerce.com/s-97fac/content/110730-specs.pdf | 0.536 x 0.455 x 0.635 |
| side | Coastal side table | (Lowe's sheet) | https://pdf.lowes.com/productdocuments/fe6c89a4-a0cd-49dc-abce-9abec39769f9/68382561.pdf | 0.61 x 0.41 x 0.711 |

Derived: **coffee-table height 0.39 +- 0.07 (n=3 read), 0.38 +- 0.05 (n=5 with snippets)**; footprint ranges 0.76-1.14 x 0.50-0.76, too varied for a mean. Side tables: height 0.64 and 0.71 only (n=2), footprint ~0.54 x 0.43. Not found: a sheet per product for IKEA, Herman Miller Tun page; Branch side-table sheet is an image, not read.

## Not found (be honest)

- Wall stand-off for **bed, nightstand, sofa-backed chairs**: no manufacturer sheet states one. Toilet (0.022) and fridge (0.032) are the only stand-offs sourced here.
- Market-share weights for bed sizes and fridge types.
- IKEA anything (JS-rendered pages unreadable); EN 1334 / EN 997 / EN 1116 numbers (paywalled).
- Hood DEE928BSG dimensions (image-only); Liebherr installation guides (download failed; its 13 mm hinge / 38 mm rear-shaft figures are search snippets only).
- Samsung/LG clearance FAQ pages returned script-only HTML; Samsung's 1" rear comes from the WillItFit PDF instead.
- Mattress thickness for more than one product by a manufacturer sheet (only ComfortSleep read).
