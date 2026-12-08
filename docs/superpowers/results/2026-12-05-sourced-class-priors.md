# Sourced class priors (research table for plan step 5), 2026-12-05

Scope: which prior parameters each class manifest carries, and what a real source says about each. Manifest values are listed only as "today" so the owner can see the gap; they are NOT evidence. Nothing under `worlds/heldout/` was read. No manifest was edited. The VLM table (`2026-12-03-vlm-class-priors.md`) is a cross-check, not a source.

How sources were read. Tool limits matter for confidence: product pages from IKEA/Duravit often returned navigation only; PDF standards (EN 997, EN 33, EN 527, EN 1334, EN 1116) are paywalled and only their abstracts were visible. A value marked **read** was extracted from page text I received. A value marked **snippet** came from a search-result summary and was not confirmed on the page. **No source found** means exactly that.

Confidence key: H = a standard or manufacturer table read and the number is used as stated; M = a read secondary source, or a read source that covers one product or one market; L = search snippet or single product; none = no source.

## Corrections the sources force (read these first)

1. **EN 1957 is not a size standard.** It is the durability and hardness test for mattresses and beds (EN 1957:2012). Bed and mattress dimensions and tolerances are in **EN 1334** (Beds and mattresses, methods of measurement and recommended tolerances, 1996). The VLM file and the brief both cite EN 1957 for sizes; that citation is wrong. EN 1334's numeric tables were not readable (paywalled).
2. **EN 997 / EN 33 give no rim height.** EN 997:2018 is the performance standard for close-coupled suites and pans; EN 33:2019 gives connecting dimensions (inlet/outlet, fixings). Neither abstract states a rim height or projection. The VLM "cited 0.38-0.46 (EN 997 / EN 33, from memory)" is unsupported. The rim-height numbers that exist are accessibility rules (ABA/ADA 604.4 seat top 380-485 mm, quoted by the toilet manifest but not re-read here; a vendor blog gives 480 mm and 750 mm projection for accessible pans, snippet).
3. **EN 1116 was not retrievable.** Kitchen module facts below come from the Wikipedia "Kitchen cabinet" page (DIN base unit), not from EN 1116.
4. **No published statistic exists for furniture yaw relative to wall axes** (section "Alignment spread"). The 3 deg in four manifests is unsupported by anything I could read.

## Bed

Source facts read:
- Wikipedia "Bed size" (read): UK/Ireland NBF sizes single 91x191, small double 122x191, king 152x198, super king 183x198, tolerance up to +-2 cm. Europe: single 90x200 (N. Europe), 90x190 or 90x200 (France); small double 140x200 / 140x190; doubles 160, 180 or 200 wide by 200 long, 200 cm the most common length; common single widths 90/100/120, common double widths 160/180/200. The page states most countries keep their own standard (no ISO/EN size is given).
- Wikipedia "Mattress" (read): no thickness or size table; a topper is 5-10 cm [citation needed].
- IKEA bed frame pages (MALM, HEMNES) did not return text. The frame-minus-mattress excess (16 cm MALM, 14 cm HEMNES) quoted in the bed manifest remains unread by me.

| parameter | today (manifest field) | source | value | derivation | confidence |
|---|---|---|---|---|---|
| footprint width w (mean, std) | 1.75, 0.20 (`prior.footprint.mean_m`, `std_m`; "measured on the Webots model") | Wikipedia Bed size (NBF, European sizes) | A mixture, not one Gaussian: mattress widths {0.90, 1.00, 1.20, 1.40, 1.60, 1.80, 2.00}; frame adds an unread 0.14-0.20 | Equal weight over {0.90, 1.40, 1.60, 1.80} (the sizes named as common) gives mean 1.43, std 0.33 on the mattress; add a frame excess (unread, assumed 0.15, not sourced) gives about 1.58 +- 0.33. Real homes mix single/double beds so the std is wide. Worth keeping bimodal rather than 1.75 +- 0.20. | M (mattress), none (frame excess) |
| footprint depth h (mean, std) | 2.10, 0.20 (`depth_mean_m`) | same | Mattress lengths 1.91 (UK), 1.98 (UK king), 1.90, 2.00 (EU); frame excess unread | Mattress length mean about 1.97, std 0.04. Frame excess (headboard included) unread, assumed 0.10-0.11 (manifest claim from IKEA, unread) gives about 2.07 +- 0.05. Today std 0.20 is 4x wider than the size variation; the extra width is only justified if headboard/footboard variation is real (no source). | M |
| mattress top height H | 0.65 +- 0.10 (`prior.height`; Webots Bed.proto) | none read | - | No source for bed height (mattress top). VLM p50 0.55 (0.40-0.85) is itself unsourced. | none |
| mattress thickness | implicit in part z0_f = 0.38 (mattress z 0.38-1.0 of H) | Wikipedia Mattress | no number | topper 5-10 cm only. | none |
| headboard height / thickness | 1.25 / 0.10 (`prior.headboard`) | none | - | none | none |
| footboard (part y_f, h_f, z1_f 1.28) | Webots-measured | none | - | none | none |
| layer spread [cx,cy,H,w,h,yaw] | 0.015, 0.015, 0.10, 0.20, 0.03, 0 (`layer_spread_m`; MALM/HEMNES, unread) | none read | - | The 14-20 cm frame excess and the 3-15 cm bedding rise are statements I could not verify. | none |
| wall standoff | 0.02 +- 0.02 (`standoff_m`, `standoff_std_m`, "uncited") | none | - | none | none |
| p_against_wall | 0.90 (`class_prior`) | none | - | none. SceneCritic (below) reports a per-category back-to-wall fraction mined from 3D-FRONT; the bed value was not extractable from the text. | none |
| alignment std_deg | 3.0 | none | - | See alignment section. | none |
| permanence move rate | 0.0027/day (nominal, uncited) | none | - | outside this task's scope | none |

## Nightstand

Source facts (snippets from IKEA catalogue listings, not confirmed on product pages): HEMNES nightstand black-brown 46 x 35 x 70 cm (IKEA Philippines listing); MALM chest of 2 drawers 40 (w) x 48 (d) x 55 (h) (IKEA Oman listing; other pages show "40x55" and the 55 may be depth); NORDLI chest of 2 drawers 40x54 (IKEA UK listing). IKEA UK "narrow bedside tables" category exists. IKEA pages were not readable in full.

| parameter | today | source | value | derivation | confidence |
|---|---|---|---|---|---|
| footprint (square) mean, std | 0.51, 0.06 (`prior.footprint`; Webots 0.505x0.509) | IKEA listings (snippet) | widths 0.40-0.46, depths 0.35-0.48 | Not square: width about 0.43 +- 0.04, depth about 0.40 +- 0.07 over the three items (n = 3, and they are one retailer). The model's square 0.51 is larger than every item found. | L |
| height H | 0.62, 0.10 | IKEA listings (snippet) | 0.55 (MALM), 0.70 (HEMNES) | mean 0.62 sits between the two. n = 2. | L |
| legs w_f = 0.08, body z0_f = 0.66 | Webots | none | - | none | none |
| layer spread | 0.025, 0.025, 0, 0.04, 0.05 | none read | - | The 1-2.5 cm overhang and 2.5-3.5 cm pull projection are retail-convention claims I could not read. | none |
| wall standoff | 0.03 +- 0.02 | none | - | none | none |
| p_against_wall | 0.90 | none | - | none | none |
| alignment std_deg | 3.0 | none | - | alignment section | none |

## Toilet

Source facts: Duravit D-Code close-coupled toilet 21110900002 (duravit.com page, read): two dimensions listed, 355 and 650 mm; axes unlabelled; page lists no height. Duravit notes its drawings are non-binding. Vendor blog (Dolphin Solutions, snippet): accessible pans 480 mm seat height, projection 750 mm. EN 997/EN 33: abstracts only.

| parameter | today | source | value | derivation | confidence |
|---|---|---|---|---|---|
| footprint width / depth | 0.58 / 0.73, std 0.08 (`prior.footprint`; Toilet.proto) | Duravit D-Code 211109 | 0.355 wide x 0.65 long (axes inferred) | The 0.58 m width is not the width of this pan (0.355); the tank is wider than the bowl but the page gives no tank width. Depth 0.65 vs 0.73 in the model. One product only, so the real spread is not estimated. | L |
| H (top, with tank lid) | 0.90 +- 0.15 | none read | - | The manifest cites 28 1/4 to 31 1/4 in (0.72-0.79 m) from US spec sheets, which I did not read. The Webots tank top is 1.02. | none |
| bowl_top proportion lo/hi | 0.447 / 0.675 (ABA 604.4, American Standard, Gerber, Kohler, unread) | ABA 604.4 via blog (snippet: 480 mm accessible) | seat top 0.38-0.485 | Consistent with the manifest's claim; not independently read. Divide by the overall height (0.72-0.79) to get a proportion: 0.38/0.79 = 0.48 to 0.485/0.72 = 0.67. | L |
| layer spread | 0.06, 0.06, 0, 0.25, 0.12 | none read | - | tank/bowl/foot widths quoted in the manifest are unread. | none |
| wall standoff | 0.03 +- 0.02 | none read (manifest cites TOTO rough-in article, unread) | - | none | none |
| p_against_wall | 0.95 | none | - | none | none |
| alignment std_deg | 3.0 | none | - | alignment section | none |

## Chair

Source facts (IKEA Indonesia dining chair size guide, read): seat height 16-19 in (40-48 cm); table clearance 10-12 in (25-30 cm); seat depth 15-18 in (39-45 cm), measured to the backrest; seat width 15-20 in (39-50 cm); backrest angle about 101-103 deg; overall chair depth 17-20 in (42-51 cm); overall width not stated. Wayfair UK guide (snippet): average dining chair width 16-20 in (40-51 cm), and standard seat heights quoted 18-23 in.

| parameter | today | source | value | derivation | confidence |
|---|---|---|---|---|---|
| seat_w mean, std | 0.60, 0.05 (`prior.template.seat_w_m`; "x extent, the span the backrest covers", Webots SimpleChair) | IKEA guide | seat width 0.39-0.50 | Treating the printed range as about +-2 std: mean 0.445, std 0.028. If seat_w means the overall chair width, Wayfair gives 0.40-0.51. Either way 0.60 is above the whole range. | M |
| seat_d mean, std | 0.52, 0.04 | IKEA guide | seat depth 0.39-0.45; overall depth 0.42-0.51 | seat depth 0.42 +- 0.015; overall depth 0.465 +- 0.023. 0.52 is above both ranges. | M |
| seat_h mean, std | 0.595, 0.03 (Webots 0.595) | IKEA guide | 0.40-0.48 | 0.44 +- 0.02. The manifest's 0.595 is 7 std above this. Wayfair's 18-23 in (0.46-0.58) snippet is a different (bar/US) convention and a snippet. Office chairs (EN 1335) not read. | M |
| back_h (above seat) | 0.655, 0.06 | none read | - | The manifest's 106 cm overall (Lakeland, A2Z) is unread. | none |
| seat_thick | 0.075 | none | - | none | none |
| leg half-side | 0.0375 (Webots 7.5 cm; later parts 38 mm "[LEG]" unread) | none | - | none | none |
| seat_top proportion lo/hi | 0.377 / 0.667 | IKEA guide (seat 0.40-0.48) + unread overall heights | - | The seat-height side is now sourced; the divisor (overall height 0.75-1.06) is unread. | L |
| layer spread w/h | 0.055 / 0.045 (IKEA, Lakeland) | IKEA guide | overall depth 0.42-0.51 vs seat depth 0.39-0.45 | The 0.045 depth spread is the difference of mid values 0.465 - 0.42 = 0.045, which this guide supports. Width spread needs overall chair width (Wayfair 0.40-0.51 snippet vs seat width 0.445). | M (h), L (w) |
| wall_gap mean, std | 0.05, 0.05 ("a guess") | none | - | none | none |
| p_against_wall | not a field (placement is nominal) | none | - | none | none |
| alignment std_deg | 0.0 (declares none) | none | - | alignment section | none |

## Refrigerator

Source facts read: Wikipedia "Kitchen cabinet": European cabinets built in multiples of 100 mm with 600 mm wide common; DIN base unit 720 + 150 plinth + 40 worktop = 910 mm working surface, floor area 600 x 600 mm. The fridge manifest cites Smeg UK, retailer listings, Bosch UK and Liebherr guides, GE GZE24N and NAHB 2007, none of which I re-read.

| parameter | today | source | value | derivation | confidence |
|---|---|---|---|---|---|
| footprint (width and depth, one mean) | 0.60 +- 0.08 | Wikipedia Kitchen cabinet (600 module) | module width 0.60 | The 600 mm module supports the mean for built-in/ freestanding in a 600 niche. The std 0.08 (55-70 cm freestanding) is the Smeg claim, unread. VLM p50 0.60-0.70 agrees. | M (mean), none (std) |
| height | 1.90 +- 0.30 | none re-read | - | Smeg 160-200 cm is the manifest's citation, unread; VLM cites 0.85 (undercounter) to 2.00. | none |
| wall standoff | 0.05 +- 0.02 | none re-read (Bosch / Liebherr unread) | - | none | none |
| layer spread | 0.025, 0.025, 0.025, 0, 0.05 (GE spec) | none re-read | - | none | none |
| p_against_wall | 0.0 (class_prior; "commonly against a wall", unused) | none | - | none | none |
| alignment std_deg | 3.0 | none | - | alignment section | none |

## Hood

Source facts read: Miele Da 420-V manual (manualslib p. 29): minimum safety distance 600 mm above electric cooktops, 650 mm above gas cooktops, measured from cooktop top to hood lower edge; follow the cooktop maker if larger. Search snippets: Miele Da 3466 / DAR 1130 tables list 650 and 760 mm values; Haier requires over 700 mm for gas; Lowe's hood manual 27 in (68.5 cm) minimum for gas, suggested max 36 in (91.4 cm); Broan 20 in electric / 24 in gas. Kitchen worktop 0.91 m (DIN, read).

| parameter | today | source | value | derivation | confidence |
|---|---|---|---|---|---|
| lower edge height | z span 1.55-2.05 (z_top 2.05, extent 0.50) | Miele Da 420-V (read), DIN worktop 0.91 (read) | 0.91 + (0.60 to 0.65) = 1.51-1.56 m minimum; with the Lowe's recommended maximum 0.91 m above the cooktop, up to 1.82 | Lower edge about 1.55-1.70, mean 1.62, std 0.07. The manifest's 1.55 matches the minimum. The VLM median 1.85 is too high (see cross-check). | M |
| hood top (z_top) | 2.05 +- 0.30 (`prior.height`) | none | - | follows lower edge + body height; body height has no source. Ceiling height unread. | none |
| depth | 0.50 +- 0.15 (Bosch HCP36651UC, unread) | none re-read | - | none | none |
| width | 0.90 +- 0.30 | none re-read (60/90/120 convention) | - | 0.60 module consistent with Wikipedia kitchen cabinet; 90/120 unread. | L |
| layer spread (taper) | 0.11, 0.11, 0, 0.58, 0.23 | none re-read | - | none | none |
| wall standoff | 0.0 +- 0.01 | none | - | none | none |
| alignment std_deg | 3.0 | none | - | alignment section | none |

## Table

Source facts: nothing read. EN 527-1:2011 (office work tables and desks, dimensions) is the standard to use for desks; only the abstract was visible (it fixes desktop thickness, leg room, minimum top depth by desk type, based on European anthropometry; the numbers are in Table 1 and were not retrievable). The manifest's TableLegs.com, Bassett and Raymour & Flanigan citations were not re-read. Wikipedia Kitchen cabinet gives only counter heights (0.91 m), not dining tables.

| parameter | today | source | value | derivation | confidence |
|---|---|---|---|---|---|
| size prior (mean-less, std 0.30) | by design | none | - | none | none |
| z_top (surface height) | 0.75 | none read | - | VLM 0.72-0.76 dining convention; not a standard I read. EN 527-1 would give the desk height. | none |
| top thickness | 0.03 | none re-read | - | none | none |
| leg radius / leg w_f 0.048 | 0.025 | none | - | none | none |
| top_under proportion lo/hi | 0.883 / 0.975 | none re-read | - | none | none |
| layer spread w,h | 0.10 (2 in overhang, Fine Woodworking forum summary) | none re-read | - | none | none |
| alignment std_deg | 0.0 (declares none) | none | - | alignment section | none |

## Alignment spread (key question)

**Finding: no published statistic found.** I searched for a per-class distribution of furniture yaw relative to the nearest wall in 3D-FRONT, Structured3D, ScanNet/Scan2CAD and SUN RGB-D, and for any paper reporting "x percent of objects are within y degrees of the room axes". I found none.

What does exist:
- **3D-FRONT paper** (arXiv 2011.09127, read via ar5iv): reports object counts, category distributions and room/house sizes. It reports **no** orientation statistic. It says the dataset has 18,968 furnished rooms (6,813 houses, 44,427 rooms in total) and is "freely available to the academic community"; meshes are not public for copyright reasons (it points to 3D-FUTURE).
- **SceneCritic** (arXiv 2604.13035, text extracted and read). It mines 3D-FRONT quaternions and room floor geometry and writes, per category, the *fraction* of instances whose back direction is within **45 deg** of the inward normal of the nearest wall (back-to-wall), the fraction facing the room centroid within 60 deg, and the **mean angular deviation** plus sample count. This is the closest published number, but a 45 deg window counts "on the wall axes or within 45 deg" so it measures *which wall it backs onto*, not the 3 deg versus 8 deg spread I need, and the per-class values sit in figures/ontology files not in the text. Its Figure 3 only says beds and coffee tables cluster toward back-to-wall. I could not extract a per-class number.
- COFS (arXiv 2205.14657) notes some 3D-FRONT chairs face the wrong way: orientation labels are not clean in that dataset.
- A mixed-reality planner (arXiv 2609.03596) handles non-axis-aligned rooms by rotating the scene so the longest wall is parallel to an axis, i.e. rooms need a wall-frame normalisation before any yaw statistic.
- Scan2CAD (arXiv 1811.11187, read): 14,225 CAD models aligned with 9-DoF poses over 1,506 ScanNet scans, mean 9.3 objects per scan. It accepts an alignment within 20 deg rotation error, so its annotations are not tighter than that. No wall-relative statistic.

**How to compute it (not computed here):**
1. Dataset A: 3D-FRONT layouts. Each furnished room has a floor polygon and per-object position, scale and quaternion; the layout JSON files are small (the mesh bundle is not needed). Licence: the paper states academic use; the exact licence text was not read. The released JSON size was not verified.
2. Dataset B: ScanNet + Scan2CAD annotations (real scanned homes and offices, noisier). ScanNet requires a signed terms-of-use agreement for non-commercial use; the full release is on the order of a terabyte and the scan/annotation sizes were not verified. Scan2CAD alignments are a separate download. Walls would have to be estimated from the mesh (RANSAC vertical planes).
3. Dataset C: SUN RGB-D (10,335 RGB-D frames with oriented 3D boxes, research licence). Room walls are not annotated, so wall axes would need a Manhattan estimate per frame.
4. Dataset D: Structured3D (synthetic Manhattan scenes with layouts; furniture boxes not verified). Licence and size not verified.
5. Statistic: for each object of class c, take its yaw theta and the direction phi of the nearest wall segment (or dominant room axis), and compute the folded residual delta = ((theta - phi + 45 deg) mod 90 deg) - 45 deg (4-fold, matching the manifest's `fold = 4`). Report per class: the histogram of delta, a fit to (1 - w) * N(0, sigma^2) + w * Uniform(-45, 45), the sigma and the off-axis fraction w, stratified by whether the object is within 0.15 m of a wall. Use a robust estimate (MAD) because annotation noise inflates sigma.
6. Caveats: 3D-FRONT is designer-synthesised and probably more aligned than real homes; ScanNet annotators set +-10-20 deg noise; the sigma is an upper bound on real alignment and a lower bound on the spread the estimator sees. A mixture (narrow + off-axis) rather than a single std_deg is likely what the data would want.

**Consequence for step 5:** the 3 deg in bed, nightstand, toilet, fridge and hood is unsupported, and the chair/table "none" choice is equally unsupported. Treat all of them as "no source" until the computation above is run.

## Detection by range

Nothing published per class. Found, all indirect:
- "Understanding the Impact of Image Quality and Distance of Objects to Object Detection Performance" (arXiv 2209.08237): EuroCity driving data, recall binned in 10 m steps over 0-80 m, falling with distance and falling more slowly at higher resolution. Outdoor, not furniture.
- "Depth as Prior Knowledge for Object Detection" (arXiv 2602.05730): confidence decreases and misses increase with distance across indoor and outdoor benchmarks; no per-class indoor numbers in what I saw.
- A YOLOv5 indoor-distance paper (arXiv 2111.01715, snippet): small objects such as chairs and people are sometimes missed at large range; qualitative.
- A YOLOv8 AR paper (arXiv 2306.03537) measured recall at 1-4 m with a phone; numbers not retrieved.
No published per-range detection rate for YOLO-class furniture; it would have to be measured on the robot's own logs.

## Cross-check against the VLM table (2026-12-03)

- **Toilet bowl_width:** VLM p50 0.68 (0.60-0.80). The one product read, Duravit D-Code, is 0.355 wide. Disagree strongly; the VLM probably conflates tank-plus-bowl footprint or seat with bowl, and the manifest's 0.58 is not the width of any pan I found. VLM total_depth 0.72 vs Duravit 0.65: roughly consistent given the unlabelled axes.
- **Toilet rim_height:** VLM cited "0.38-0.46 (EN 997/EN 33)"; the standards give no such figure. The range matches accessibility rules (ABA 0.38-0.485), so the value is plausible but the citation is wrong.
- **Hood lower_edge_height:** VLM p50 1.85, flagged outside its own cited 1.55-1.65. The Miele manual (0.60/0.65 above the cooktop) plus DIN worktop 0.91 gives 1.51-1.56 minimum; the VLM is high and the sources side with the cited range, so the flag is right.
- **Bed width:** VLM p50 1.4 (0.7-2.0) is close to the equal-weight mixture mean of the common sizes (1.43), and it cites 0.8-1.8; Wikipedia's size list agrees on the range except that 2.0 doubles exist. The manifest's 1.75 is above both.
- **Bed length:** VLM 1.9-2.2 agrees with 1.91-2.00 mattress lengths; the model's 2.10 includes frame (unread).
- **Chair seat_h:** VLM p50 0.45 (0.38-0.53) agrees with IKEA 0.40-0.48; the manifest's 0.595 does not. **Chair seat_d** VLM 0.45 agrees with 0.39-0.45. **seat_w** VLM 0.48 vs IKEA 0.39-0.50: agree. So the chair is the case where VLM and source agree and the manifest is the outlier.
- **Fridge width/depth 0.60-0.65:** agree with the 600 module.
- **Nightstand:** VLM width 0.55 (0.35-0.85) vs IKEA listings 0.40-0.46 (snippet): VLM high; VLM height 0.55 agrees with MALM 0.55.
- **Table:** VLM width 0.8-3.0 and height 0.72-0.76: no source to adjudicate.
- The VLM's "cited" column is itself from memory and mis-attributes EN 1957 and EN 997, so it should not be copied into the manifests as a citation.

## Open gaps

1. Alignment spread: no published statistic; needs the 3D-FRONT (and ScanNet/Scan2CAD) computation described above. Affects 5 classes plus the none-declared chair/table.
2. p_against_wall for all classes (bed 0.90, nightstand 0.90, toilet 0.95, fridge 0.0): no source. The same 3D-FRONT computation gives a wall-contact fraction per class (distance from the object's back face to the nearest wall), and SceneCritic's ontology holds a related back-to-wall fraction.
3. Wall stand-offs (bed, nightstand, toilet, chair, fridge, hood): no source read; manufacturer installation manuals (Bosch/Liebherr fridge, TOTO rough-in) were not retrievable.
4. EN 1334, EN 997, EN 33, EN 527-1, EN 1116: paywalled; get the dimension tables from a national library or purchase, or settle for manufacturer drawings.
5. IKEA/Duravit product pages did not render. Dimension tables for MALM, HEMNES, NORDLI, a handful of dining chairs, desks and a few toilets/fridges would be the practical route; a scripted fetch of IKEA product JSON may work where the page text did not.
6. Bed: mattress-top height, headboard/footboard heights, frame excess, mattress thickness: none sourced.
7. Toilet: tank width, tank top, overall height with lid: none read.
8. Hood body height and hood depth; fridge height and standoff: none re-read.
9. Table: all parameters, including height, top thickness, leg size.
10. Layer spreads (all classes, except chair depth): none verified.
11. Detection by range: no published per-class numbers; measure on the robot.
12. Permanence rates: out of scope here, still uncited in the manifests.
