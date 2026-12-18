# LiDAR–inertial SLAM

`src/slam/` is a two-layer LiDAR–inertial SLAM system:

* a **bounded front end** that tracks a continuous-time trajectory against a
  local map, in its own odometry frame, and marginalizes everything older
  than a few seconds. The anchor poses of the *recent* submaps are front-end
  variables, so the local map is refined jointly with the trajectory; and
* a **back end** that estimates the map: one pose per submap in the map
  frame, from odometry, IMU tilt and loop closures. Loop candidates come
  from pose proximity and from place recognition.

A submap is handed from the front end to the back end when it ages out
(*retired*): its anchor is marginalized and its last estimate becomes the
back end's odometry pose. The map is the submaps placed at their back-end
poses. A loop closure moves those poses, and the front end tracks against
the moved geometry from the next sweep on (map reuse) without a jump in its
own frame. The estimator uses a LiDAR and an IMU only.

This design (2026-12-03) is the third. The first was LiDAR–inertial
odometry with a frozen map plus a post-hoc pose graph. The second put the
whole trajectory, every LiDAR factor and every submap anchor into one
smoother without marginalization: accurate, but memory and update cost
grew with run length and loop count (8–9 GB on 15–30 min recordings), and
a false loop bent the whole estimate. The split here follows the
structure of current accurate systems (GLIM, Wildcat, KISS-SLAM, LIO-SAM)
and adds a few things of its own (see *What is different*).

| File | Role |
| --- | --- |
| `estimator.rs` | front end: state, factors, marginalization, submaps, tracking map, loop search |
| `graph.rs` | back end: submap pose graph, outlier consensus |
| `place.rs` | rotation-invariant submap descriptor (place recognition) |
| `isam2.rs` | general sparse incremental smoother (Bayes tree) |
| `factors.rs` | residuals and analytic Jacobians |
| `spline.rs` | non-uniform cumulative cubic B-spline on SO(3) × R³ |
| `map.rs` | hashed point map with k-NN plane fitting |
| `registration.rs` | multi-hypothesis point-to-plane ICP for loop verification |
| `problem.rs` | dense normal equations, Schur complement, square-root form |
| `run.rs` | replay driver, outputs, evaluation |

## What is different

1. **Continuous-time front end.** Raw IMU samples and every LiDAR return
   are factors at their own timestamps on a B-spline with motion-adaptive
   knots, instead of IMU preintegration plus per-scan deskewing.
2. **Live-anchor hand-over.** Recent submaps are adjusted jointly with the
   trajectory (like a joint smoother), older ones by the pose graph (like
   a pose-graph SLAM). The hand-over is a Schur complement, so the front
   end keeps everything the retired anchor told it, at a constant cost: a
   51–111-dimensional marginal prior and about 20 Bayes-tree cliques on
   every recording, however long.
3. **IMU tilt in the back end.** Gravity makes roll and pitch absolute. Each
   submap pose gets a factor tying its tilt to the front end's
   gravity-referenced estimate, so a loop closure can shift and turn the map
   about the vertical but never tip it. Pose-graph back ends usually leave
   this to the odometry chain.
4. **Loop factors carry the registration's information.** The 6×6
   Gauss–Newton information of the final ICP, in the graph's residual
   coordinates and scaled so the best-observed translation has
   `loop_sigma_m`, weights the loop factor. A match in a corridor that
   slid along the corridor constrains only the directions the geometry saw.
   On the synthetic degenerate ring, the same slid match made the result
   worse with an isotropic factor (RMSE 6.0 → 7.0 m) and better with this
   one (6.0 → 3.2 m).
5. **Consensus outlier rejection in the graph.** After optimization, a loop
   whose whitened residual still exceeds `loop_reject_m` conflicts with the
   rest. While a conflict remains and at least two loops are active, the
   graph switches off the loop whose removal gives the lowest total cost
   and re-optimizes. A false match is outvoted by the odometry and the
   other loops instead of bending the map.
6. **Drift-aware loop search and gating.** The proximity radius and the
   ICP hypothesis grid grow with the distance travelled since the
   candidate (`loop_drift`), up to `loop_radius_max_m` /
   `loop_search_max_m`. A match must also be explainable by drift: it may
   correct at most `loop_gate_m` + `loop_drift` · path and `loop_gate_deg`
   + `loop_drift_deg_per_m` · path (1 m + 2 %, 1° + 0.02°/m). A
   well-registered match that claims more is an aliased place. On Newer
   College *stairs*, the floor below registered with 43 % inliers and
   claimed a 5.2 m / 12° correction after 36 m. Accepting it raised the
   error from 4–5 cm to 62 cm. A match whose ICP converged outside the
   searched region (a corridor slide) is rejected too.
7. **Vibration-aware IMU weighting.** A spline with knots every few
   centimetres of a second cannot follow rotor or engine vibration, so
   that part of the IMU signal is model error, not motion. The estimator
   measures it from the data: the second difference of white noise has
   variance 6σ², while motion the spline can represent contributes almost
   nothing at IMU rates. A running mean (`imu_vibration_tau_s`, 0.2 s) of
   the squared second differences gives a per-sample σ, and each IMU
   residual is whitened by the larger of it and the nominal σ. On the NTU
   drone, spinning up the rotors raises the measured accelerometer σ
   from 0.025 to 0.17–0.28 m/s², 3–4× the nominal one. Without this, the
   front end absorbed the vibration into ≈ 1 m/s² of bias within a second
   of takeoff and lost about 35 cm of height (eee_01: 8.8 → 4.0 cm).
   Systems with a fixed noise model need it tuned per platform.
8. **Paged map.** A completed submap's points go to its own file under
   the output directory and are memory-mapped, so the OS keeps resident
   only the pages that tracking and loop search read, and can drop them
   again. The heap holds the open submap, the tracking map and the
   bounded estimator. On the 27-minute handheld recording the peak heap
   fell from 4.2 GB to 0.8 GB. The final `map.ply` is written tile by tile
   with a bounded working set.
9. **Place recognition on whole submaps.** A polar height descriptor (in the
   spirit of Scan Context) is computed on each completed, gravity-levelled
   submap rather than on one scan, so sparse 16-beam and non-repetitive
   sensors still describe a dense place. The column shift of the best match
   gives the relative yaw that starts registration.

## Front end

### State

| Block | Dimension | Notes |
| --- | --- | --- |
| Spline control points | 6 each (right-perturbed rotation, position) | motion-adaptive knots, 0.025–0.1 s |
| IMU bias | 6 per LiDAR sweep | random walk between consecutive blocks |
| Gravity direction | 2 (stored as 3; rotation about g is a gauge) | output is levelled by it |
| Live submap anchors | 6 each | until the submap retires (typically 5) |

Every block has a linearization point; the estimate is `lin ⊕ Δ`.

### Trajectory

A non-uniform cumulative cubic B-spline. Before a sweep extends it, the IMU
samples of the new interval set the knot spacing

`dt = max_knot_spacing_s / (1 + mean|ω − b_g| / knot_omega_ref_rad_s + mean|‖a − b_a‖ − g| / knot_accel_ref_m_s2)`,

clamped to `[min_knot_spacing_s, max_knot_spacing_s]`. Analytic derivatives
give angular velocity, acceleration and their Jacobians with respect to the
four influencing control points (closed form of Sommer et al. 2020).

### Factors

* **Raw IMU**, every sample, no preintegration:
  `ω(t) + b_g − ω_m` and `R(t)ᵀ(a(t) − g) + b_a − a_m`, whitened by the
  discrete noise `density · √rate · imu_noise_scale`, or by the measured
  high-frequency noise of that sample when it is larger (*What is
  different*, 7).
* **Point-to-plane**, every feature return at its own time:
  `nᵀ(R(t)x + p(t) − c) / σ` against a plane of the tracking map, with a
  Cauchy loss. A plane of a live submap is stored in that submap's anchor
  frame, so the residual `nᵀ(A⁻¹(R(t)x + p(t)) − c) / σ` also depends on
  the anchor `A`; a plane of a retired submap is fixed in the odometry
  frame.
* **Anchor tie**: a live anchor equals the spline pose at its start time
  (`anchor_sigma_m` / `anchor_sigma_deg`, 1 mm / 0.01°). The first anchor
  is also held fixed (the map gauge).
* **Bias random walk**, **jerk prior** (weak, keeps sparsely supported
  control points from moving along unobserved directions) and an
  **initial prior** on position, yaw, biases and gravity (the gauge).
* **Marginal prior**: everything marginalized so far, as one square-root
  factor on the oldest live states.

### Per-sweep flow

1. Extend the spline (adaptive knots), open a bias block and a factor group
   for the sweep interval.
2. **Inertial warm start**: up to three updates without LiDAR place the new
   control points.
3. **Gauss–Newton with re-association**: up to `max_iterations`. Each one
   re-associates the active returns against the tracking map (a group
   whose pose moved less than `reassociate_m` / `reassociate_deg`, 3 mm /
   0.015°, since its last association keeps it) and runs one
   incremental update ([`Isam2`], with fluid relinearization and wildfire
   back-substitution). The factors of the newest `window_s` are *active*.
4. **Deactivate** the groups older than the window. Their LiDAR
   associations are collapsed into a square-root factor on their control
   points, scaled by `lidar_info_scale` (thousands of returns share planes
   and are not independent). Their returns are inserted into the current
   submap, and their trajectory samples are emitted.
5. **Submap change and loop search** (below).
6. **Marginalize** the groups more than `marginalize_lag_s` behind the
   window, one at a time. Their factors and the previous marginal prior are
   linearized at the estimate. The states only they touch (old control
   points, the previous bias block) are eliminated by a Schur complement.
   The result is the new marginal prior on the boundary control points, the
   last bias block and gravity (and every live anchor they touch). The
   front-end Bayes tree therefore stays at about 20 cliques however long
   the recording.
7. **Retire anchors**: a live submap whose successor started more than
   `loop_min_age_s` ago, which is not in the tracking map, and which only
   the marginal prior (and the gauge) still touches, is marginalized out of
   the prior by a Schur complement. Its last estimate becomes the back
   end's odometry pose `O_s`.

## Map and tracking

A new submap starts when the pose has moved `submap_distance_m` (10 m) or
turned `submap_angle_deg` (60°) from the current submap's anchor, or after
`submap_duration_s` (20 s). Its anchor `O_s` is the front-end pose at its
start. While the submap is live, `O_s` is the front-end anchor estimate;
its returns are stored in the anchor frame.

Sweeps are registered against an odometry-frame **tracking map** assembled
from the *trusted* submaps within `tracking_radius_m`:

* submaps younger than `loop_min_age_s` (30 s), and
* older submaps linked to the present by an accepted loop closure.

A live member is placed at its front-end anchor (and its planes move with
it). A retired member `j` is placed at `O_r A_r⁻¹ A_j`, `r` the most
recently retired submap: where the back end puts it relative to the
present, in the odometry frame. Without loops that is exactly `O_j`. After
a loop it is the corrected old geometry, so the front end re-localizes
against it. Older submaps are inserted first,
so a revisited region keeps the geometry that saw it first (map reuse
instead of a duplicate layer). The tracking map is rebuilt when a member
leaves it or a placement moves by more than 2 cm / 0.1°. A new submap is
appended, and a retired one switches frame in place, without a rebuild.

Submaps are limited in time because the back end moves each one rigidly.
Drift accumulated inside a submap is baked into its geometry, and every
later sweep that tracks against it inherits it. A drone hovering in a hall
rarely moves 10 m from an anchor, so the time limit closes its submaps. At
30 s one submap spans the whole takeoff; at 20 s NTU eee_02 went from 3.1
to 1.8 cm. 10 s submaps were as good on NTU but worse elsewhere: they hold
less geometry, so fewer loops verify.

## Back end (`graph.rs`)

Variables: the map-frame pose `A_s` of every submap. Factors:

* **Odometry** between consecutive anchors, `O_{s−1}⁻¹ O_s`, with
  σ = `odom_sigma_m` + `odom_drift` · d and `odom_sigma_deg` +
  `odom_drift_deg_per_m` · d over the distance d between them.
* **Tilt**: `R_Aᵀu − R_Oᵀu`, u the gravity direction (`tilt_sigma_deg`).
* **Loop closures** weighted by the registration's information (above).
* **Fixed** anchors: the first trajectory submap (the map frame starts as
  the odometry frame) and prior maps.

It is solved by Gauss–Newton with step halving, each step a sparse
elimination with minimum-degree ordering (the `Isam2` engine used as a batch
solver). The cost is linear in the chain plus the fill-in of the loops;
it runs only when a loop is added and at the end. Then the consensus check
switches off conflicting loops (above).

## Loop closure

When a submap is complete, its place descriptor is computed and two kinds
of candidate are tried, in order, among submaps older than
`loop_min_age_s` that are not being tracked:

1. **Proximity**: among anchors within `loop_radius_m` +
   `loop_drift` · (distance travelled since it), at most
   `loop_radius_max_m`, the nearest one and the one with the most path in
   between (it carries the most information about drift). Each that
   verifies becomes a factor. Registration starts from the graph's
   relative pose.
2. **Place recognition**, when proximity found nothing: the best
   descriptor match (ring-key shortlist, then column-shift cosine
   distance) below `place_max_distance`.
   Registration starts from the descriptor's yaw with zero translation.

Registration targets the candidate ± `loop_neighbors` submaps, with stage
radii 2, 1, 0.5 and 0.25 m. The 2 m stage has its own coarse point map;
the finer stages share one full-resolution map, whose nearest-first
neighbour search is exact for any radius up to its cell.

* **Coarse stage, many starts.** The 2 m stage runs from a gravity-levelled
  horizontal grid of starting offsets within the search radius, on a
  1500-point subsample.
* **Refinement.** The four best distinct converged poses are refined
  through all stages.

The best one is accepted when all of these hold:

* inlier fraction ≥ `icp_min_inliers` (0.35);
* RMS ≤ `icp_max_rmse_m`;
* it explains at least `loop_min_margin_points` (100) more points than any
  hypothesis that converged to a different pose;
* its translation conditioning is at least `loop_min_conditioning`;
* it moved at most the search radius (+2 m) from where the search was
  centred, and corrects the rotation by at most `loop_max_rotation_deg`;
* **pairwise consistency**: if a recent active loop (newer submap at most
  `loop_consistency_submaps` back) links the same neighbourhood, the new
  match must agree with at least one such loop, chained with the current
  relative poses on both sides, within `loop_consistency_m` /
  `loop_consistency_deg` (1 m / 2°).

The registrations run in a background thread on a copy of the points, so
tracking does not wait for them. Their results are judged, and added to
the graph, when the next submap completes. That point is fixed by the data,
not by thread timing, so runs stay reproducible.

The last submap is searched too when the recording ends, so a run that
returns to its start (a landing, a parked vehicle) can close that loop.

An accepted match is added to the graph and optimized; if the consensus
check keeps it, the candidate's neighbourhood becomes trusted for tracking.

## Outputs

* `trajectory.tum`: the smoothed trajectory. Each front-end sample is
  corrected by its submap's correction `A_s O_s⁻¹`, blended towards the
  next submap's over the submap's time span, so it is continuous across
  submap boundaries. Levelled by the final gravity estimate.
* `trajectory_online.tum`: each pose as it left the active window, with the
  correction `(O_r A_r⁻¹)⁻¹` known at that time.
* `map.ply`: all submaps at their final anchors, one point per
  `export_voxel_m`, written in 32 m tiles. The paged submap files
  (`submaps/`) are removed afterwards.
* `loops.json`: accepted loop closures, whether the graph kept them, and
  their final residuals.
* `estimator_metrics.csv` (per sweep), `slam_summary.json` (timing per stage,
  smoother statistics, submaps, loop attempts, closures, outvoted and
  place-recognition loops, marginalized groups), `run_manifest.json`,
  `profile.json`.
* `accuracy.json` when a reference is given: the absolute trajectory error
  (yaw and translation fitted on all samples) for both trajectories, plus a
  forward metric (aligned on a prefix, evaluated on the rest) when the
  reference has enough samples.

## Limits

* The back-end odometry noise is a fixed model, not the front end's
  marginal covariance; the loop information is shaped by the registration
  but scaled by a fixed `loop_sigma_m`.
* Inside a submap the trajectory is rigid with respect to the back end: a
  loop moves each submap as a whole (the output blends between
  neighbouring submaps). Dense submap-to-submap registration factors (as in
  GLIM) would refine the map itself.
* The back end is solved in batch when a loop is added; at thousands of
  submaps it should become incremental.
* Degenerate geometry has no explicit detection in the front end.

## Diagnostics

Built with `--features profiling` (`cargo build --profile profiling
--features profiling`), `SLAM_PPROF=<file>` writes a sampled CPU profile as
folded stacks. `SLAM_DEBUG=1` prints every Gauss–Newton step (top size, cost, step), every
loop and place candidate. `SLAM_MEM=1` adds a heap breakdown (resident
heap, paged submaps, open submap, tracking map, estimator) to each
progress line. `SLAM_PROFILE=1` adds cumulative per-stage timings
and smoother statistics to each progress line. The tests (`cargo test
--release`) cover:

* finite-difference checks of every factor Jacobian, and the incremental
  smoother against a dense batch solve;
* the Schur complement against a dense marginal covariance;
* the pose graph: a loop removes the drift of a square, a false loop is
  outvoted, and tilt stays where the IMU puts it;
* the place descriptor: a rotated, shifted revisit is matched among
  distractors and its yaw recovered;
* an oracle-map room and a self-built-map room (with marginalization);
* a ring corridor whose north straight is degenerate and whose layout is
  symmetric: place recognition proposes aliased (opposite-heading) matches
  that the rotation gate rejects, and the accepted loop must cut the drift.
  Set `SIM_TRACE=1` to print a per-sweep trace.
