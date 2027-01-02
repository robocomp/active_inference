# Code comment history: `door_concept/src/core/view_ledger.h`

Historical comments removed verbatim from `door_concept/src/core/view_ledger.h` (base commit `b56383ace917`).

## `File header`

Original line 1:

```cpp
// view_ledger.h — Task 4 of the door-existence model: the VIEW LEDGER. One record per viewpoint per door, shared by every
// evidence channel. All frames of a view are ONE trial: the view's log-likelihood ratio is recomputed from its aggregate and
// REPLACES the view's previous contribution (never added to). Header-only, DSR-free.
```

Original line 5:

```cpp
// Absorption rule: a frame is scored against every existing view of the SAME visit with the kernel
```

Original line 7:

```cpp
// k is P(same view | the two standpoints). Assigning the frame to the more probable hypothesis (k >= 1/2: same view; else a new
// view) is a MAP decision on a posterior, the same kind as door creation at L > 0. The discontinuity it causes is bounded by one
// view's llr; a soft split would create a view record per frame. Same standpoint: k = 1 (a parked stare is one trial).
// Views of different `visit` never merge.
// Domain: R > 0 and s2 > 0 are required inputs. On violation the frame is ignored: observe() returns npos and every add_* /
// recompute on an out-of-range index is a no-op, so it contributes exactly 0 (never NaN).
// add_* leave a view's llr STALE until recompute(v). Actuation accumulates (+=) by design: each satisfied command is one
// observation. All other channels are aggregates replaced on recompute.
// The kernel widths are the door's own scale R (half-diagonal), widened by the pose spread: a poorly known pose cannot tell
// two standpoints apart, so they are one view.
// Keys are door-relative: range = |cam - door|, bearing = angle of (cam - door) measured from door_normal. Both survive any
// change of room frame (rotation + translation) unchanged, so persisted ledgers stay valid after re-registration.
```

Original line 20:

```cpp
// Serialisation (one line, classic locale, std::from_chars, no commas/newlines — fits a CSV cell): whitespace-separated tokens
//   "VL2 <nviews>" then per view, 30 numbers: bearing range visit actuation_llr llr
//   then per Bernoulli channel (Zed, Ricoh): n sum_q sum_hit_w sum_f hit_c ; then geo: n sum_x sum_w mu0 mu1 s2;
//   then the fit-support channel: n sum_x sum_w present_a present_b present_outlier absent_a absent_b absent_outlier.
//   "VL3" appends the support channel's sum_q (the summed overlap q of its frames, see add_support) after that block.
//   "VL4" (written only when a view holds one-model geometry) appends per view: framed(0/1) sum_lg, the sum of the frames' own geometry terms.
//   "VL5" (written only when a view holds a LiDAR opening term) is VL4 plus per view: lidar_n lidar_sum (add_lidar).
//   "VL1" (the same without the support block) still parses, with an empty support channel; VL1/VL2 read as q = 1.
//   Any version may END with the leaf-depth block (written only when a view holds a leaf-depth term, frame_depth_model.h):
//   "FD2 <nviews>" then per view: fd_n fd_sum fd_sum_k (add_frame_depth; "FD" without sum_k still parses, sum_k = sum). A string without
//   it parses with every leaf-depth aggregate empty.
//   Then the raw-detector block (2026-12-13, fix 1): "CV1 <nviews>" then per view, per camera channel: raw raw_q raw_f raw_hit_c cam_z
//   (BernoulliAgg); "CV2" (fix 2) appends raw_ci raw_ciq raw_cif, the image's own cause. Without it the effective sums are taken as stored.
```

## `BernoulliAgg::n`

Original line 62:

```cpp
// EFFECTIVE: what every channel term reads (raw ⊕ the cover below)
    // ★RAW, before any modelled object (owner 12-13, fix 1 "re-price past views"): Σq and Σf_eff of the frames as the door's own front end
    // gave them, the camera model's hit constant and the camera's height. The effective sums are re-derived from these whenever the cover
    // (o, c) of this view's standpoint changes — so an object that appears AFTER the frames re-prices them. raw = false: a ledger written
    // before the raw block existed, whose sums are taken as they are.
```

## `BernoulliAgg::raw_ci`

Original line 68:

```cpp
    // ★THE IMAGE'S OWN CAUSE (owner 12-13, fix 2): per frame, ci = the rate at which panel-front masks on the door's predicted pixels report
    // a door (object_confusion.h image_confusion); kept as Σci, Σci·q, Σci·f so the effective sums stay exact (effective()).
```

## `rescored_legacy_geometry`

Original line 89:

```cpp
/// ★DR2 (dr1acc_01/02/04: door_2 killed by −150..−184 nats in ONE geometry cycle): the term a LEGACY geometry aggregate stands for. The
/// legacy view term scored the view's mean x̄ with its LAST frame's controls as if s were known — w̄((x̄−mu0)² − (x̄−mu1)²)/2s² — so a
/// frame whose 2-3 controls happened to agree (store1 r2_door_2 view 4: s 0.0185) priced the whole view at +169, and the next frame,
/// with its own controls (s 0.154), re-priced it to +19. The aggregate keeps neither its frames nor their k: it is re-read as ONE
/// frame at its mean under the least-informative predictive consistent with it (k = 2 controls, ν = 1: Cauchy), weighted by its mean
/// weight; mu1_sd is the current model's (one-model) or the one it was written under, (mu1 − mu0)/s. Clamped one-sided like the legacy
/// branch when geometry may not refute. Returns the SUM the framed form keeps (term * n: recompute divides by n).
```

## `kViewRateConcentration`

Original line 117:

```cpp
/// ★A VIEW'S FRAMES SHARE ONE DETECTION RATE (2026-12-12, door_22). The frames of one viewpoint are not independent trials: the detector
/// reports a given source from a given view at a rate θ of its own (lighting, angle, the mask model's quirks), and every frame of the view
/// draws from that same θ. A view of n frames with k (soft) hits is scored by its MARGINAL likelihood:
///   door D:        θ ~ Beta(κ m, κ (1 − m)),   m = μ ⊕ f,  μ = c · q̄          (q̄ the view's mean P(report | door), c the hit-weight scale)
///   nothing N:     independent false alarms at f = c · f̄                       (f̄ the view's mean f_eff)
///   look-alike K:  as D with μ → u · μ, u ∈ (0, 1] ONE unknown fraction for the whole PLACE (a door-shaped thing is reported at its own
///                  rate, persistently: in every frame of a view and in every view of the place), u ~ U(0, 1]; at u = 1 K is D exactly.
/// (a ⊕ b = a + b − ab: a frame reports when the source does or the detector false-alarms.) view_bern_llr(…, u) = ln p(k | rate u·μ) − ln p(k | N);
/// the binomial coefficient cancels, soft k enters through the Beta functions. D's view term is u = 1. K's place term (ViewLedger::lookalike_sum)
/// integrates u over ALL views at once, so the look-alike pays its Occam factor once per place, not once per view.
/// A long stare at a phantom (q̄ 0.3, no hit) is strong absence where one trial at the mean frame capped it at ln(1 − q̄); hits at a fraction of a
/// door's rate are explained better by K (u < 1) than by D; hits at a door's rate leave K ≈ D, so a perfect look-alike is held near ln(π_D/π_K)
/// by place_belief.h's saturation as before.
/// ★MEASURED (tools/fit_view_rate.py, 2026-12-12): κ and c by maximum marginal likelihood over the ZED views of the five REAL doors
///  (door_1, door_2, door_3, door_16, door_21) in door_concept/etc/door_views_log.csv.20261212_201258 (tour tourY_p1) and
///  .20261212_202249 (tourYw_p2): 72 views, 7934 frames. Per run: κ 17.8 / 10.0, c 0.64 / 0.86. A zero-inflated fit put P(θ = 0) at the
///  grid floor (no atom). door_22 and every candidate place were excluded.
```

## `kViewBlindProb`

Original line 136:

```cpp
/// ★A VIEW THE DETECTOR IS BLIND IN (review C3, 2026-12-13). With probability π0 the detector does not report a door from a given viewpoint
/// at all (lighting, angle, a leaf state it was not trained on): that view's frames are false alarms only, exactly as under N, so its ratio
/// is 1. Every view term (door, and look-alike at every u) is the mixture ln[π0 + (1 − π0) e^ℓ]: a long stare with no hit tends to ln π0
/// instead of −κm ln n, and a view at a door's rate loses at most −ln(1 − π0). π0 is the posterior mean of a uniform prior after the
/// same 72 real-door views κ and c were measured on, none of them blind (the zero-inflated fit's atom sat at its grid floor):
/// 1 / (72 + 2). ⚑ Same source as κ and c (review I1): one world's real doors.
```

## `kCameraBlindProb`

Original line 143:

```cpp
/// ★A CAMERA BLIND TO A WHOLE DOOR (π_b, ViewLedger::rate_sums): owner-approved 12-13; counted on the 5 doors of this world, re-measure on a
/// second world. 5 real doors, none blind, uniform prior: posterior mean 1 / (5 + 2).
```

## `kDoorRateScaleSigma`

Original line 146:

```cpp
/// ★THE DOOR'S OWN RATE SCALE (owner 12-13, #5). The detector model predicts a door's report rate c·q̄ up to one factor s per PLACE (this door's
/// paint, frame, the way it is seen): s ~ LogNormal(0, σ_s). σ_s = ln 2: "a door's rate is known to within a factor of two". ⚑ GENERIC, not
/// measured. D's detector evidence is integrated over s for the whole place, as K's is over u (ViewLedger::perceptual_sum / door_rate_sum).
```

## `ViewLL`

Original line 150:

```cpp
/// The two log-marginals of one view's frame sequence (view_bern_llr's parts): d under D at rate multiplier u, n under N, whose persistent
/// reporter is door-like at the SAME multiplier (★2026-12-13, fix 2: a reporter "that reports as a door would" shares the door's rate scale;
/// pinned at the nominal rate it let D's scale out-explain N whenever hits ran above the nominal rate, e.g. under an image cause).
/// Their difference at u is view_bern_llr before its blind-view atom. {0, 0} when the view says nothing.
```

## `view_bern_ll`

Original line 159:

```cpp
    // q̄ is P(report | door) with every other cause of a report in it, f̄ P(report | no door) (ledger aggregates: with modelled objects on the
    // sightlines both carry their confusion rate, ViewLedger::add_bernoulli). The door's OWN rate is the r with r ⊕ f̄ = q̄; D reports at
    // c·r ⊕ c·f̄, N at c·f̄. (Before 2026-12-13 μ = c·q̄ and f was clamped under it: a confusion rate in both was then counted twice under D.)
```

Original line 169:

```cpp
    // SOFT hits (association weights): the fractional part t of k weights the two integer counts ⌊k⌋, ⌈k⌉ GEOMETRICALLY, (1 − t)·ln P(⌊k⌋) +
    // t·ln P(⌈k⌉): the association weight tempers the hit's likelihood, as the legacy channel's w·hit_c does (and every other channel's).
    // (Continuing B(k + a, ·) to fractional k charged a 0.01-weight stray hit like a whole one once a = κ f is far below 1, as it is for N:
    // +3.6 nats from nothing. The arithmetic mixture used 2026-12-13 read w as P(a hit happened) and so threw a 0.87-weight hit away
    // wherever P(hit) is far below 1 − w: +0.12 for a hit worth +3.1, test_door_core_existence open_door_survives_face_on_views.)
```

Original line 183:

```cpp
    // N: the false alarms of one view share ONE rate as well (the same detector at the same viewpoint; review C2/C3, 2026-12-13): θ_N ~
    // Beta(κ f, κ (1 − f)), the concentration the door's frames showed (⚑ assumed common to both sources: it is the detector's frame-to-frame
    // correlation, not the source's). Independent false alarms made N's view marginal an n-frame product: a hit stream at a door's rate
    // scored +100..+900 nats per view, and a long hitless stare turned POSITIVE (N's e^{−n f} fell faster than D's polynomial tail: +94.6 at
    // 20000 frames), while every other channel is one trial per view.
```

Original line 189:

```cpp
    // ★...and an empty place hosts a PERSISTENT reporter in a given view with ρ = f̄ / q̄ (owner 12-13, #4). detector_llr.h's false_alarm is
    // P(report | no door) per VIEW at full visibility, passing the door's own front end (f_eff = fa·q/hr): per view, a door-like thing that
    // reports as a door would (at the door's rate at the multiplier under test, fix 2 2026-12-13) with odds fa/hr against the door.
    // N = (1 − ρ)·stray frames + ρ·reporter, so a view whose every frame reports is worth at most −ln ρ = ln(hr/fa), the legacy hit constant,
    // now derived; more frames cannot buy more (the +9.5 per view that outvoted the support channel, test_door_core_existence 593). With a
    // modelled object hiding the whole place f̄ = q̄: ρ = 1, N is D at r = 0 and the view is worth exactly 0.
```

## `ViewLedger::add_bernoulli`

Original line 261:

```cpp
// ★RICOH IS HITS ONLY (Pablo 2026-11-08): a frame without a detection is no trial
```

## `ViewLedger::apply_cover`

Original line 273:

```cpp
    /// ★THE COVER OF EVERY VIEW, RE-DERIVED (owner 12-13, fix 1). cover_of(cam) -> {o, c} (object_confusion.h object_cover against the CURRENT
    /// claims). Each view's camera is put back from its door-relative key (range, bearing from door_normal) and its channel's height; a view
    /// whose (o, c) changed is recomputed. Exact for the sums: q ⊕ c and f_eff are linear in q, so Σ_i (q_i (1 − o)) ⊕ c = n c + (1 − c)(1 − o) Σ q_i.
```

## `ViewLedger::add_support`

Original line 320:

```cpp
    /// One frame of the fit's own support: x = the clutter share of this door's fit this cycle, weight w (the pose overlap κ).
    /// q = P(the window the fit scored lies on the opening it stands for): the expected overlap of the fit's aperture with the
    /// true one given the aperture's along-wall uncertainty (door_opening_edges.h aperture_overlap). With probability 1 - q the
    /// frame looked at wall beside the opening, which a door and no door predict alike: the view's support term is the mixture
    /// log((1 - q) + q e^l) — l itself at q = 1, nothing at q = 0, continuous between (clean35, 2026-11-10: a one-viewpoint hinge
    /// flip moved a real door's fit 0.6-0.8 m onto plain wall, sigma_s 0.42 m, and ONE support row there deleted it).
```

## `ViewLedger::recompute`

Original line 369:

```cpp
            // one-model: one frame cannot decide a view, so the view's mean frame term counts n/(n + 1): a neutral pseudo-frame (zero evidence)
            // joins the mean. (Task 6's Beta(1,1) hit fraction (sum hit_w + 1)/(n + 2) turned a MISS into positive evidence:
            // its pseudo-hits are worth hit_llr whatever q says; one q = 0.08 miss was worth +0.46 nats and a view of misses at q = 0.4 +0.09.)
```

Original line 375:

```cpp
// a channel that counts misses: the view's frames share one detection rate (view_bern_llr; 2026-12-12). Its look-alike
                // counterpart is integrated over the place in lookalike_sum (one fraction u for every view).
```

Original line 382:

```cpp
            // (view_rate_model off: one trial at the view's mean frame, the model before 2026-12-12; on: the ricoh, hits only)
```

## `ViewLedger::view_rate_model`

Original line 429:

```cpp
    /// Existence.ViewRateModel (2026-12-12): the channels that count misses are scored by view_bern_llr (one detection rate per view) and the
    /// look-alike gets its own likelihood (lookalike_sum). false = one trial at the view's mean frame, Sk = Sc (set by observe_place; not persisted).
```

## `ViewLedger::beta_hit_fraction`

Original line 432:

```cpp
// one-model: a view's mean frame term counts n/(n + 1), one neutral pseudo-frame (set by observe_place; not persisted)
    /// DR2: the flag-off geometry channel with GeometryMayRefute false: a framed view's term is clamped at 0 (spec §8.5, the legacy rule). Set by the
    /// owner (observe_place) and by parse() (flag-off, may not refute). One-model geometry is two-sided: false there.
```

## `ViewLedger::configure`

Original line 437:

```cpp
    /// ★THE MODEL FLAGS ARE PART OF WHAT THE SUMS MEAN (review C1, 2026-12-12). A ledger parsed from a memory row, or built under other
    /// flags, holds views scored under the OLD flags; setting a flag alone re-scores only the views touched afterwards, and a belief that
    /// remembered its evidence against the old sums is silently re-priced. configure() sets every flag and, when any changed, recomputes
    /// EVERY view, so the sums always mean one model. Call it before remember() and at the top of every update.
```

## `ViewLedger::RateSums`

Original line 463:

```cpp
    /// ★THE RATE SCALES, ONE PER PLACE (owner 12-13, #5; kDoorRateScaleSigma). Over the channels that count misses, the place's views share
    /// one rate multiplier v on the door's nominal rate c·r: under D, v = s ~ LogNormal(0, σ_s) (the door's own scale); under K, v = u·s with u ~
    /// U(0, 1] (a look-alike at a fraction of what a DOOR there would give, s included). On y = ln v: p_D(y) = φ(y/σ_s)/σ_s and p_K(y) =
    /// e^{y + σ_s²/2}·(1 − Φ((y + σ_s²)/σ_s)) (the ex-Gaussian of x − t, x ~ N(0, σ_s²), t = −ln u ~ Exp(1)). Each term is ln E[exp Σ_views
    /// view_bern_llr(…, v)]. Without s D was pinned to the nominal rate and any door reported at a fraction of it (an open leaf, soft association
    /// weights) was explained better by K at u < 1 (−19.9 at 25 views of half rate); with s under D alone, hits above the nominal rate were
    /// out of K's reach and vision grew without bound (a 3 m candidate born after 114 hit views). Under both, D/K at a given v is the prior
    /// ratio p_D(y)/p_K(y), bounded on the reachable range: the saturation at −ln λ holds up to that ratio.
    /// Midpoint rule on y over [−12, 6σ_s], 512 nodes, 64× finer over the 7 cells around the likelihood's peak; log-sum-exp; both weights
    /// normalised on the same grid. Cached on version() and the flags.
```

## `ViewLedger::rate_sums`

Original line 481:

```cpp
        // ★A CAMERA BLIND TO THIS DOOR (owner 12-13, #7): with probability π_b a camera's detector does not report this particular door from
        // ANY view (a leaf state, finish or frame it was not trained on), and its frames there are N's: ratio 1. Each camera's place term
        // is ln[π_b + (1 − π_b)·e^{Σ_views ℓ}], under D and K alike (a property of the detector, not of the source). π_b = kCameraBlindProb = 1/7:
        // owner-approved 12-13; counted on the 5 doors of this world, re-measure on a second world. (Consequence: silence alone floors a place's
        // camera term at ln π_b = −1.95, so a phantom held up by other channels is not removed by the cameras; test_door_view_rate (k).) Without it a ricoh-seen door that the ZED never
        // reported was out-explained by K at u → 0 (Sk − Sc = +11, test_door_open_leaf 2); with it the ZED's silence costs at most
        // −ln π_b per camera per place.
        // per node: lD = Σ_cameras ln[π_b e^{ΣN} + (1 − π_b) e^{ΣD'}] (ΣD' = Σ_views ln[π0 e^{n_v} + (1 − π0) e^{d_v}], the blind-view atom) and
        // lN = Σ_cameras ΣN, the marginals of the counting channels at multiplier v (view_bern_ll). The PLACE terms are then ratios of
        // integrals over v: door = ln ∫p_D e^{lD} − ln ∫p_D e^{lN} (N's door-like reporter takes the door's scale prior), lookalike likewise
        // with p_K in the numerator. ℓ (the node's value used to place the fine grid) is lD − lN.
```

## `ViewLedger::lookalike_sum`

Original line 560:

```cpp
        // the model before 2026-12-12: a look-alike's evidence is a door's (Sk = Sc), but for the leaf depth, the one channel that says K
```

## `ViewLedger::serialise`

Original line 587:

```cpp
        // VL4/VL5: a flag-on ledger (framed geometry, Ricoh counting misses, LiDAR). DR2: VL6 = a FLAG-OFF ledger with framed geometry
        // (hits-only Ricoh, no LiDAR) — VL3's fields + the framed pair, readable by both.
```

Original line 606:

```cpp
        // "CV1 <nviews>" (fix 1, 2026-12-13): per view, per camera channel: raw(0/1) raw_q raw_f raw_hit_c cam_z — the frames before any
        // modelled object, so a reader re-prices them against ITS claims. A string without it: effective sums as stored (raw = 0).
```

## `ViewLedger::parse`

Original line 674:

```cpp
// DR2: a legacy aggregate, flag on or off, is re-read under the frame predictive (rescored_legacy_geometry) and is from now on
                // a framed view: no later frame re-prices it.
```


---

# Contradicting comments corrected (from commit `7da09da1`)

Line 104 (at `7da09da1`):

```cpp
/// Place-level door rate scale prior: s ~ LogNormal(0, σ_s). σ_s = ln 2: "a door's rate is known to
/// within a factor of two". ⚑ Generic constant, not fitted.
```

Line 192 (at `7da09da1`):

```cpp
    /// One frame of a camera channel (Zed or Ricoh): q = detect_prob, m = that camera's model (f_eff and the hit constant are
    /// derived here), hit_w = association weight of a hit (0 for a miss frame).
    /// `confusion` (object_confusion.h): c, the rate at which modelled objects on the sightlines report a door at the place (q is then
    /// already the door's VISIBLE share). Both hypotheses gain that cause: the frame enters as P(report | D) = q ⊕ c, P(report | N) = f ⊕ c,
    /// so the hit constant is ln[(q ⊕ c) / (f ⊕ c)] and the miss ln[(1 − q)/(1 − f)] (c cancels in miss_llr of the two). c = 0: the old
    /// arithmetic exactly (that branch is untouched). The aggregates and the string format are unchanged.
    /// One frame of a camera channel. q = the door's own P(report) from this frame (no modelled object in it), cam_z = the camera's height
    /// (room frame) for the view's cover (apply_cover). The effective sums carry the view's current cover.
```

Line 470 (at `7da09da1`):

```cpp
    /// Sk: the same views under a LOOK-ALIKE (place_belief.h's saturation). Geometry, support and the hits-only ricoh as under a door; no hole
    /// tests; the channels that count misses with ONE unknown rate fraction u ~ U(0, 1] for the whole place (view_bern_llr), integrated by the
    /// midpoint rule on 256 nodes (log-sum-exp). At u = 1 it is the door's own sum, so Sk never exceeds what a door-rate look-alike would give.
```

Line 519 (at `7da09da1`):

```cpp
        // "CV1 <nviews>": per view, per camera channel: raw(0/1) raw_q raw_f raw_hit_c cam_z — raw frames
        // before any modelled object, so a reader re-prices them against its claims.
```

