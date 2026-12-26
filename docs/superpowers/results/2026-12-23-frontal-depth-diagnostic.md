# Where does the frontal depth error come from? — result (2026-12-23)

Spec: `docs/superpowers/specs/2026-12-23-frontal-depth-diagnostic-design.md` (734e0253). Code: 816b413d.
Score: `2026-12-23-frontal-depth-diagnostic.score.txt`. Data: `~/replay_tapes/webots_masks/frontdiag/`.
112/112 runs ok. The solve E reproduces the gate's frontal row in 36/36 scenes. The multiview change is bit-identical with
the flag unset (6/6 dumps).

## Verdicts by the rules fixed in the spec

| set | depth-wrong | classes | verdict |
|---|---|---|---|
| S1 synthetic sofas | 18/20 | L-line/latent 18 | **L-line, latent prior** |
| W Webots | 15/16 | L-line/latent 12, S 2, L-line/LiDAR 1 | **L-line, latent prior** |
| F fridge-shaped boxes | 19/20 | latent 14, L-joint 3, LiDAR 1, camera-points 1 | data line **FLAT 20/20** |

Medians:
- **S1:** depth error −15.0 cm. The line minimum is at δ\* −16 cm, and J(E) − J(T\*) is −4.5. ΔE at δ\*: camera −0.9, LiDAR 0.0,
  θ-only 0.0, latent prior about −3.8.
- **W:** depth error −18.4 cm. δ\* −18 cm, J(E) − J(T\*) −9.5. Latent ΔE −6.7 to −11.7.
- **F:** σ_line is infinite in 19/20. The frontal data carry no depth information along the front-preserving line. The solved
  depth wanders with either sign (median +11 cm) at an energy within about 1 nat of the truth's.

D1 (the camera's class boosts off) leaves the camera ΔE unchanged, so the boosts are not the cause.

**Solver:**
- Started at the truth, the LM leaves it in 1/20, 0/16 and 0/20 scenes. That is consistent with the likelihood preferring
  another point.
- A start reaching J < J(E) − 1 exists in 4/20 (S1) and 4/16 (W) scenes.
- In two Webots scenes (armchair_wall3, sofa_free4) the solve is far worse than the truth (+5330, +150 nats). Those are S.

## Reading

**Nothing in the spec's decision table covers "latent".** It was not anticipated, so this reading is an interpretation, not a
pre-fixed next step.
- The LiDAR and θ-only terms are flat along the line. The camera and LiDAR states are re-fitted at every θ through their
  latents.
- The energy the solve saves by going shallow is the latents' prior cost: about 4 nats on synthetic, about 8 on Webots.
- So the frames' best camera/LiDAR states do not sit at the true depth. At the true θ, the latents must stretch to reach them,
  and the prior on the latents charges for it. The cheapest θ is the one nearest the camera's preferred, smaller box.
- This is the camera term's measured shrink (truth-stationary: w −6.5, h −4 cm on exact geometry), transmitted to θ through
  the shape-latent coupling, with nothing on the other side. The LiDAR's hidden depth is flat, as the parallel report found.
- Not yet checked: the camera state's own depth at T\*. It isn't written; that is one more output column.

**The fridge result confirms the report's main claim end to end:** for a single box, a frontal view says nothing about hidden
depth. Depth there must come from the prior or a wall.

**What it means for the combined likelihood:**
- The sofa's frontal depth error is not a hidden-face term pulling. It is the camera's small-box bias entering θ through the
  latents.
- Censoring hidden faces would not change it. Removing the camera shrink, or the coupling that carries it, would.

## Amendment result (12-23): the channel states (report-only)

Rows LE and LT, 56/56 runs. Median of each channel's state minus θ, in cm:

| set | at | camera depth | camera width | camera H | LiDAR depth | LiDAR width |
|---|---|---|---|---|---|---|
| S1 | T\* | −30.1 | −0.2 | −0.5 | 0.0 | 0.0 |
| S1 | E | −16.8 | −0.1 | −0.3 | +14.5 | +0.2 |
| W | T\* | −24.0 | −2.0 | −3.1 | −6.9 | −1.5 |
| W | E | −8.7 | −1.2 | −1.6 | +7.6 | +0.6 |
| F | T\* | −0.1 | −0.2 | −3.5 | 0.0 | +0.2 |
| F | E | 0.0 | −0.1 | 0.0 | 0.0 | 0.0 |

**The reading is confirmed, and sharpened:**
- **On the synthetic sofas, the LiDAR knows the true depth.** At T\* its state sits on θ. At E it sits 14.5 cm deeper than θ,
  which is back at the truth.
- **The camera wants a box about 30 cm shallower.** At E, θ is the latent-prior compromise between the two channels.
- **For the single fridge-shaped box, the camera does not pull depth at all.** So the pull belongs to the sofa's camera term on
  its union of parts, not to boxes in general.
- **Known context.** The soft-silhouette ray-entry camera term (EC1) is refused for unions. It "would need the first-crossing order
  over boxes" (`countable_belief.cpp:1898`), so the sofa runs the nearest-face SDF. A point can then be explained by a face it is
  not on.
- This is a hypothesis for the next design, not tested here.
