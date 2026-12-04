# delimiting_polygon_cov — WIP design (paused 2026-12-04, NO code written, nothing compiled)

Rebuilt on a laptop with no cortex/Webots after the original machine's loss; paused by the owner until that
machine is reachable (it may still hold the earlier, more advanced implementation — prefer it if so).

## Attribute
cortex branch `feat/delimiting-polygon-cov` @ e8ccabf:
`REGISTER_TYPE(delimiting_polygon_cov, std::reference_wrapper<const std::vector<float>>, false)`.
3·N floats, edge i = v_i → v_{i+1 mod N}, `[σ_off² (m²), cov(off,φ) (m·rad), σ_φ² (rad²)]` at the edge
MIDPOINT, same frame as delimiting_polygon_x/y. Readers fall back to 0.02 m when absent / size ≠ 3·N.

## Publish sites (room_scene_graph.cpp @ 54ebee01) — all write x/y via raw `attrs()[...]`
362 (wall-slam structure change), 2141 (startup-proto ring), 2347 (promote), 2808 (adopted room backfill),
2830 (create path), 4864 (layout refiner). Add `G_->add_or_modify_attrib_local<delimiting_polygon_cov_att>`
next to each (never runtime_checked_*). Not the room_doorways node (2304/2317) nor proposal_adoption.cpp:341.
Hook for scans: `RoomSceneGraph::update(res, …)` (called from pose_publisher.cpp:484).

## Live-residual estimator (planned)
- Per scan, points into the PUBLISHED frame; soft-assign each point to edges with responsibilities
  ∝ N(dist; 0, σ_sensor² + σ_edge²) vs a clutter (furniture) component — no distance gate.
- Bin each edge along arc length at the refiner raster cell (refiner_.params().cell, 5 cm): per bin running
  weighted mean residual + weight. Fixed memory; reset when the polygon changes.
- Fit r = a + b·s (s from the midpoint) by weighted LS over bins. Effective sample count from the data:
  lag-1 autocorrelation ρ of bin residuals sorted by s, N_eff = N(1−ρ)/(1+ρ) — repeated scans of the same
  shape error are correlated, so they don't collapse σ.
- The published edge is FIXED, so its error is the second moment, not the variance:
  σ_off² = a² + var(a), cross = a·b + cov(a,b), σ_φ² = b² + var(b). This captures the 18 cm DP / 5 cm raster
  shape error of LTSM-recalled outlines.

## Owner's question — answered to active-inference-e4 2026-12-04
End state: the estimator posterior (RoomGNSolver::wall_marginal_information_of_slot, pose Schur-complemented,
+ corner_model_sigma²) moved to edge midpoints, persisted with the outline through LTSM, used as the PRIOR;
the live residual is the evidence that updates it (the only term that sees the outline-simplification error).
So the residual version is a stepping stone AND a lasting part, not a throwaway.
