# One data summary for all supports: how a resting object decides what it stands on

Status: approved by the owner 12-29, tried once, FAILED its acceptance (cup on the floor under the table), dropped. See `../results/2026-12-29-one-summary-for-all-supports.md`.

## Fault

An object that stands on something holds one belief per possible support (floor, a surface nobody models, each support node). Each
belief sums its own log evidence, look by look, and the sums decide the support. The beliefs fit the same points but settle at slightly
different fits, so the sums differ by which fit each one reached and not only by the support. With mask errors one look moved the
table-minus-unmodelled sum by up to 170 nats and the next look moved it back; the terms that really separate the supports are a few nats.

Measured in simulation (synthetic crate and mug on a table published 3 cm too low, 24 settings: camera at 1.0, 1.5, 2.5 m, half arc and
full lap, true size at the class mean and 1.5 sd above it, 20 seeds each): 139 of 480 runs end on a support other than the table. OF1's
own test, case (1b), shows it too: 39 of 50 seeds with r_table > 0.99, the lowest 0; the number is printed and not checked.

## Change

The beliefs stay as they are, one per support, each entering its class prior once at its own base. That fixed the cup under the table
(+24.6 sigma) and is not touched. Only the comparison changes: r_k is computed from ONE data summary, the same for every k,

    log r_k = log pi_k + log p(c | k) + log p(H data | k) + log of the base marginal under k's top + const,

with the xy, the data-only height (`height_evidence()`) and the base quadratic (`BaseQuad`) all read from one reference belief. These
functions exist and are used unchanged. The per-belief sums of `last_log_evidence` no longer decide the support.

- **Reference belief:** the unmodelled surface's. It is always a candidate and its base prior (0.80 +- 0.40 m) is the widest one.
- **A move:** decided once, on the reference belief (stayed or newly placed, at the class's permanence rate). When it is "newly placed"
  the summary restarts from that look, for every support.
- **A support that appears later** is scored on the same summary, so the approximation used for its starting evidence goes away.

Stated approximations: the height and the base are taken as independent given the fit; the reference's fit runs at its own base.

## Already checked, in a scratch copy

The formula was computed beside the present one in the same 480 runs, without acting on them: 0 wrong, no flip from look to look, lowest
P(table) at the end 0.98. NOT checked: an object on the floor, on an unmodelled surface, on a tray on the table, one that is moved, and
the effect on the published belief. Those are the acceptance below.

## Acceptance, fixed now

1. Every case of `of1_end_to_end_test` passes as it stands: floor in the open, floor under the table, republished top, move, tray,
   recalled posterior, 50/50 prior.
2. Case (1b) becomes a check: r_table > 0.99 in 50 of 50 seeds.
3. New: a mug on a surface no agent models, 0.45 m high, away from any table: that support wins in 20 of 20 seeds.
4. The gate's resting classes (crate, mug) pass, seen as OF1's test sees its cup: 1 m away, 0.30 m above the top, with the configured
   depth noise along the ray in place of 5 cm in every direction.
5. Classes that stand on the floor or hang are untouched: the six gate outputs byte-identical, goldens unchanged.

One attempt. If any point fails, the change is dropped, v2.8 is frozen without it, resting objects (monitor, cup, vase) wait for the
next engine version, and the generator refuses such a class with that reason.

## Not done here

Per-support staging of the LiDAR band, the over-confident sizes, and everything else on the v2.8 candidate list not already on the branch.
