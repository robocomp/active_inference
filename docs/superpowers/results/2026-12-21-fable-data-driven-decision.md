# Is there no likelihood that works? Decision note (Fable, 2026-12-21)

Read-only review. No source changed, nothing built, no simulator, agent or GPU model started. Scratch scripts: `/tmp/fable_dd/`
(`prior_row.py`, `row2.py`, `edge_info.py`). **[M]** = measured today or read from a file. **[I]** = inferred.
"Prior alone" = the class card's mean size, no data. "Look" = the frames the engine treats as one view.

## 0. Answer and decision

**The owner's thought is right about what we built and wrong about what it proves.**

- Right: no likelihood written by hand on raw points or rays has given a size better than the prior, and this now holds on tours
  with many viewpoints too (§1.2, new). Four formulations failed, each in a different way. More terms of that kind should stop.
- Wrong: the evidence does not say the data lack the information, nor that Bayesian fusion fails. On the synthetic gate the
  width is readable from the scan to 1 cm by a one-line estimator while the candidate likelihood gave it almost no weight (§1.3).
  Position, existence and recall work today from the same data.
- The pre-CNN analogy fits one part only: turning raw returns into "this is where the object ends". That part should be
  an estimator whose error is **measured**, not a generative term whose error is **derived**.

**Decision: stop writing likelihoods on raw points and rays. The engine keeps the state, the fusion over looks, existence and
memory, but consumes one box measurement per look (centre, yaw, w, d, H, each side marked "end seen" or "cut", with a covariance
measured against simulator truth). Do not train a network of our own now.** The measurement stage is filled in this order:
plain geometry on the labelled points with a measured error table; if that fails its rule (§5), a pretrained model used as is.

## 1. Does the evidence support the conclusion?

### 1.1 Shown

- Six sofa tapes, nine data-using configurations: none within 2σ; none better than the prior as scored [M, `…size-from-prior/score.txt`].
  These are two objects in one world, mostly stares from one spot; `sofa_25` has one update; two tapes are cut views; two are an
  armchair labelled "sofa".
- The engine gives a moving answer on identical input (`sofa_17`, 406 identical masks, 10 to 15σ drift) [M, rethink §1.3].
- Edge-transition candidate, converged: width farther from truth than the prior mean in 160 of 160 single-look scans [M, rerun].

### 1.2 New today: the bench tours say the same about several viewpoints

I added the missing prior-alone row to the 12-17 bench card (six trusted passes, engine v2.6.1, tours that see each object from
many places). Final size of every graded track against Webots truth, from `bench6/objects.csv` (its report is byte-equal to the
committed card) [M]:

| class | tracks | engine \|err\| w, d (m) | prior alone w, d | engine nearer than prior | mean signed w error | final centre error |
|---|---|---|---|---|---|---|
| bed | 6 | 0.265, 0.237 | 0.016, 0.010 | 0 / 12 | −0.265 | 0.186 |
| nightstand | 10 | 0.072, 0.033 | 0.005, 0.001 | 0 / 20 | −0.066 | 0.047 |
| hood | 5 | 0.545, 0.264 | 0.396, 0.000 | 0 / 10 | −0.545 | 0.147 |
| toilet | 3 | 0.099, 0.042 | 0.093, 0.025 | 0 / 6 | −0.099 | 0.104 |
| chair | 31 | 0.042, 0.089 | 0.017, 0.051 | 16 / 62 | −0.015 | 0.145 |
| refrigerator | 6 | 0.087, 0.040 | 0.079, 0.061 | 9 / 12 | −0.087 | 0.058 |

- Size from data beats the prior in 25 of 122 numbers. Only the fridge's depth gains.
- Where the size looks good (toilet 0.49, chair 0.485, fridge 0.59 wide) it sits on the prior mean (0.496, 0.483, 0.60).
  Where data moved it (bed, nightstand, hood) it moved **inward, in all six classes**. A bias with one sign is a modelling
  error, not a lack of information.
- Caveat: the bed and nightstand priors were measured on the very models that are graded, so their prior rows are unfair.
  The fair rows (chair, fridge, toilet, hood) give 25 of 90.
- The same table is the evidence in the other direction: the centre has no prior, and the data place it to 5 to 19 cm.
  Recall after a warm start was 12 of 12 (store3, memory note, not rechecked). The likelihood does lead to a useful
  posterior for position, yaw of boxy classes, and existence. It is overconfident (NEES p90 up to 63 for the fridge).

### 1.3 New today: on the synthetic gate the information was in the data

Same 160 scans as Gate 0 (`edge_info.py`) [M]:

| case | width from the extent of labelled returns | truth's advantage over w = 1.95 (nats) | same, if the look's shared error takes 7.5 cm per side |
|---|---|---|---|
| solid whole | 1.805 ± 0.008 | 7.8 | 0.8 |
| solid wall 5 cm | 1.802 ± 0.010 | 2.4 | 0.7 |
| L whole | 1.797 ± 0.006 | 6.5 | 0.1 |
| L wall 5 cm | 1.800 ± 0.009 | 0.8 | 0.1 |
| cut (solid / L) | 1.27 / 1.35 | 5.1 / 2.8 | 0.8 / 0.1 |

Truth is 1.80. The scan fixes the width to a centimetre; the likelihood rewards it with a few nats, and its own shared-error
latents (sd 4.5 cm per side, from the layer spread) absorb even those. A 1 cm-wide peak worth a few nats cannot outweigh a
30 cm plateau. So Gate 0 measured the **form of that likelihood**, not the information in a look. The cut rows show what does
need care: a cut look must give a lower bound, which is geometry, not appearance. Also: the converged posterior took 16 000
sweeps per scan (2 491 s for the last doubling on 28 processes). A term that needs that cannot run on the robot whatever it scores.

### 1.4 Where the fault is

| candidate cause | verdict |
|---|---|
| form of the likelihood | **shown**: fails with exact labels (§1.3, the clean `lidar_face_test`, `sofa_17`) |
| information in the data | not the cause on whole views (shown in synthetic, suggested on `sofa_12`: mask points span 1.77 of 1.80 [M, rethink §1.4]); a real limit on cut views and for depth seen from the front |
| mask and label association | shown for class (armchair as sofa: 0.85 m, the largest single error), for rays that pass the mask and land behind (9 to 31 %), for false classes (radiator as bed); **boundary error in metres never measured** |
| correlation between looks | handled for σ by the latents; not the cause of the bias |
| implementation and tests | several errors (§6); they changed readings, not the direction |

### 1.5 Untested

Several viewpoints of one object under a controlled design (the bench is the only multi-view evidence, older engine, sizes
only). Any real-robot data. A truth population: every sofa test used one object that lies 0.43σ from the prior mean, so
"beat the prior" was asked on the case most favourable to the prior.

## 2. "The masks are the limiting cause" (owner, second input)

Evidence for: the class error, the rays behind the object, the false classes, and cut masks that do not say they are cut. The
inward size bias in all six bench classes is what eroded masks would give.
Evidence against masks as the *only* limit: three failures happened with exact or unchanged labels (§1.4, first row), and the
inward bias is equally what a trimmed quantile gives. The logs cannot separate the two.

**The measurement that separates them** is a 2 × 2, same scenes, same viewpoints:

| | engine likelihood | reference estimator (per-look box from labelled points, plain fusion) |
|---|---|---|
| exact labels (simulator segmentation) | A | B |
| degraded or YOLOE labels | C | D |

- A fails, B passes: the likelihood's form is the limit (my expectation).
- A passes, C fails: masks are the limit; the owner is right, and the engine should be kept.
- B passes, D fails: masks limit even a sound estimator; the learned part to buy is segmentation.
- B fails: neither; per-look box summaries cannot carry it and a learned measurement is needed at once.

The planned experiment (engine, exact against degraded masks, by number of viewpoints) has cells A and C. **It needs column 2 and
a prior-alone row, or a failure of A will again have two explanations.** A direct number is also cheap: per side, the distance
in metres between the YOLOE mask boundary and the simulator's, against range.

## 3. Is the pre-CNN analogy right?

- **Of that kind:** deciding which returns belong to the object and whether a boundary is a real end, a cut, or an occluder;
  the shape gap between a box and a sofa. These are pattern problems; hand rules for them failed four times here.
  The appearance part proper is already learned (YOLOE).
- **Not of that kind:** rigid geometry, censoring of a cut side, fusion over views with shared errors, existence, class
  competition, memory. These have exact models and work, or fail for reasons that were found and fixed.
- So the lesson of 2012 applies to the **measurement**, not to the estimator behind it. Published systems split it the same
  way: a learned single-view box detector with a filter over views (BoxFusion uses a pretrained detector and a particle filter),
  or boxes and quadrics as landmarks in a factor graph (QuadricSLAM). I read search summaries only, not the papers.

## 4. If data-driven: what is learned, what stays Bayesian

Stays Bayesian in every option: state, prior per class, fusion over looks, existence, class, memory.

| | A. per-look box with measured error | B. pretrained 3D model as is | C. learned likelihood or amortised posterior | D. learned visibility or mask weights |
|---|---|---|---|---|
| what is learned | bias and covariance of a geometric box estimate (a table over range, incidence, cut marks); later a small net | nothing by us | the whole map from scan to posterior | P(end is real), P(ray is on the object) |
| training data | simulated looks with truth: we have them | none | very many simulated scans; our scan simulator is not YOLOE + ZED | simulator segmentation: we have it |
| sim-to-real risk | medium (the table) | low for the model, unknown for its bias | highest | medium |
| GPU, latency | none, milliseconds | SAM 3D here: 44 s, 9.1 GB peak, fleet off [M, memory note]; sporadic use on the 5080 | hours of training on the shared GPU; milliseconds to run | none |
| effort | 1 to 2 weeks | 1 week (harness exists) | 3 to 6 weeks plus validation | 1 week, but keeps the failing likelihood |
| new class from a generated card | free if class-agnostic; the card gives the prior only | free, but SAM 3D needed a per-class bias (sofa w +2 %, d −7 %, front shift 0.18 m; chair +20 %) [M, calibration note] | retrain, or condition on the card | free |
| Active Inference, no fitted bounds | a measurement with a measured covariance; held-out check required | same, as a sporadic channel | amortised inference is legitimate; calibration cannot be checked off its training set | fine, as the cut probability inside A |

A is the decision. D becomes a part of A. B is the fallback and stays the planned shape oracle. C is not recommended.

## 5. The experiment, its rule, and what stops

Offline, CPU only, synthetic first; it is the session's multi-view experiment with column 2 of §2 added.

- Scenes: **true sizes drawn from the class prior** (not one sofa), box and L-shape, wall 5 cm to 1 m behind, 1, 2, 4, 8
  viewpoints on an arc, some looks cut. Labels exact, and degraded at rates read from the tapes.
- Rows: engine, reference estimator, prior alone, and for the centre the centroid of the first look's labelled points.
- **Pass, fixed now, for the reference estimator at 2 or more viewpoints, exact and degraded labels alike:**
  1. width and depth error smaller than the prior alone's, paired over scenes (sign test, p < 0.05, a stated convention);
  2. centre error smaller than the first-look centroid's, same test;
  3. truth within 2σ in at least 19 of 20 scenes in every cell;
  4. error at 4 viewpoints not larger than at 1.
- Then, and only then: the same four rules once in Webots on an object not used so far, then on real-robot frames.

**Stopped:** the Webots re-recording for edge transitions (close it); any new term on points or rays; LiDAR faces and
`SizeFromPrior` stay off; `LIKELIHOOD.md` §6 as a work order; training our own network. **Kept:** engine-v2.1 on main as it runs.

**What would change my mind.** Cell A passes with exact labels: the form is sound, masks are the limit, keep the engine.
The reference estimator fails rule 1 with exact labels: go straight to option B. It passes in synthetic and fails in Webots
on YOLOE masks: buy better segmentation before anything else.

**Confidence.** Hand-written raw-data likelihoods do not deliver size here: about 85 %. The reference estimator passes the
synthetic rule: about 70 %. It then holds in Webots with YOLOE masks: about 40 %. A pretrained model is eventually needed for
cut, occluded or concave objects: about 60 %. The decision as a whole: about 65 %.

## 6. Mistakes found in our evidence

1. **Sofa depth truth.** The tapes are scored against 1.80 × 0.92. The Sofa proto's visual mesh is 1.80 × **1.00** (bench
   `gt.py` today; `stage-a-prep`; the SAM 3D note). 0.92 is the card's prior mean, so the prior scored a depth error of
   exactly 0 on four tapes. Rescored with 1.00 [M]: prior alone 0.232 m (not 0.205); A3 LiDAR faces 0.195 m, **below the
   prior**, still only 4 of 12 within 2σ. My rethink's "no variant beats the prior" was therefore not robust, and "depth 1.06
   against 0.92" in the 12-20 diagnosis is 6 cm of error, not 14. Which depth is the right truth for a box needs a ruling.
2. The bench card never had a prior-alone row; with it, its good size numbers are the prior's (§1.2).
3. Bed and nightstand priors are measured on the graded models, against the owner's rule on priors.
4. Gate 0 used one truth near the prior mean and exact labels; it could show neither worth nor the effect of masks. Mine.
5. The edge candidate was judged by its posterior before anyone checked how many nats it gave a true edge (§1.3). Mine.

Sources (search summaries only): [Omni3D / Cube R-CNN](https://arxiv.org/abs/2207.10660),
[QuadricSLAM](https://arxiv.org/abs/1804.04011), [BoxFusion](https://arxiv.org/html/2506.15610v1),
[Zoo3D](https://arxiv.org/pdf/2511.20253).
