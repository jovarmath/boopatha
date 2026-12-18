# Validation

Validation of the two-layer LiDAR–inertial SLAM ([design](rust_slam.md)):
a bounded front end with live submap anchors, and a submap pose graph with
loop closures. It is compared with:

* the **previous build** (one smoother holding the whole
  trajectory, every LiDAR factor and every anchor, no marginalization);
* the **old odometry** where it was scored before;
* **FAST-LIO2** and **FAST-LIVO2** on NTU VIRAL, from their authors'
  published trajectories (not local reruns: preprocessing and settings are
  theirs). FAST-LIVO2 also uses a camera; this system uses only the LiDAR
  and the IMU.

All runs use one frozen build and the checked-in profiles. References
never enter estimation. The 2026-12-04 changes came from diagnosing
eee_01 against its reference (see below). No parameter was tuned to a
score: the vibration noise is measured from the IMU at run time.

## Protocol

```bash
cargo run --release -- --headless --profile config/<profile>.json --output <dir>
```

| Recording | Reference | Metric |
| --- | --- | --- |
| `lvi_sam/handheld.mcap` (≈1630 s, VLP-16) | GNSS receiver track (≈1 m noise) | yaw and translation fitted on all samples |
| NTU VIRAL `eee_03`, `eee_02`, `nya_01` (OS1-16, drone) | Leica laser tracker (prism) | full rigid SE(3) alignment of prism positions, scale 1, common samples for all methods |
| Newer College 2021 *stairs* | LiDAR-to-survey-map registration | `scripts/evaluate_external_slam.py`, full rigid alignment |
| Hilti 2022 *exp14* | dense IMU-frame reference | same |

NTU flights are scored with the evaluator of the earlier transfer validation
(`scripts/evaluate_ntu_viral.py`, same prism lever arm, interpolation gap and
common sample sets); it reproduces the documented FAST-LIO2 and FAST-LIVO2
scores exactly. *Smoothed* is `trajectory.tum` (after all loop closures),
*online* is `trajectory_online.tum` (each pose as it left the active window).

**Memory** is the peak anonymous resident memory (heap), sampled from
`/proc`. Earlier figures (8–9 GB) were total RSS, which counts the
memory-mapped recording (2–8 GB) as well. Completed submaps are paged to
memory-mapped files in the output directory, which also do not count as
heap: the kernel can drop and re-read them. Two runs shared the 12-core
machine at a time, so wall times are approximate.

## Results (2026-12-04)

### Handheld benchmark

| Recording | Estimator | 3-D RMSE | Horizontal | Vertical | Max | Loops kept / attempted | Heap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| handheld | **SLAM, smoothed** | **1.21 m** | 0.94 m | 0.75 m | 9.4 m | 18 / 233 | **0.77 GB** |
| | SLAM, online | 1.45 m | 1.22 m | 0.78 m | 9.4 m | | |
| | 2026-12-03 build | 1.22 m | 0.96 m | 0.75 m | 9.3 m | 17 / 227 | 4.2 GB |
| | previous build | 7.65 m | 7.60 m | 0.85 m | 15.9 m | 10 / 21 | — |
| | old odometry | lost tracking at ≈760 s | | | | | |

### Public benchmarks

NTU VIRAL, 3-D prism RMSE on the common Leica samples:

| Flight | Samples | **Ours, smoothed** | Ours, online | FAST-LIVO2 (camera + LiDAR + IMU) | FAST-LIO2 | 2026-12-03 build | Our previous build | Heap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| eee_03 | 2990 | 2.84 cm | **2.69 cm** | 3.00 cm | 11.07 cm | 3.38 cm | 2.47 cm | 0.44 GB |
| eee_02 | 5512 | 3.00 cm | 2.93 cm | **1.99 cm** | 6.83 cm | 3.60 cm | 2.65 cm | 0.65 GB |
| nya_01 | 7720 | **2.24 cm** | 2.27 cm | 3.63 cm | 5.36 cm | 2.50 cm | 2.57 cm | 0.29 GB |

**Held-out NTU flights.** Four more flights, one per site, were chosen
before any of them was scored. Each archive's SHA-256 was checked against
the publisher's, and each was replayed once with the unchanged profile:

* **eee_01, nya_02, sbs_01**: the published IMU, LiDAR and prism
  calibration is identical to the profile's.
* **rtp_01**: the archive has no IMU file. Its LiDAR and prism transforms
  are numerically identical, under different key names.

| Flight | Samples | **Ours, smoothed** | Ours, online | FAST-LIVO2 (camera + LiDAR + IMU) | FAST-LIO2 | 2026-12-03 build | Heap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| eee_01 | 6616 | 4.00 cm | 3.90 cm | **3.07 cm** | 6.94 cm | 8.78 cm | 0.71 GB |
| nya_02 | 7679 | **2.56 cm** | 2.59 cm | 3.37 cm | 9.04 cm | 3.13 cm | 0.30 GB |
| sbs_01 | 5623 | 3.68 cm | 3.87 cm | **3.10 cm** | 8.64 cm | 4.25 cm | 0.54 GB |
| rtp_01 | 15582 | 4.51 cm | **4.46 cm** | not published | 12.54 cm | 10.49 cm | 0.62 GB |

The held-out flights were scored once on 2026-12-03. The changes since
(below) came from diagnosing eee_01's takeoff, so the second scoring of
eee_01 is no longer held out. nya_02, sbs_01 and rtp_01 were not examined
in that diagnosis, but they were scored before.

**eee_01 takeoff (resolved).** In the 2026-12-03 build, the 40–60 s
window scored 38.7 cm (31 cm of it vertical), against 5.8 cm for
FAST-LIVO2. The cause was the IMU weighting. Once the rotors spin up, the
accelerometer's sample-to-sample noise rises from 0.025 to 0.17–0.28 m/s²,
against the profile's 0.072 m/s². With the nominal noise, the smoother
trusted the vibration and the accelerometer bias jumped by about
1 m/s², which cost 35 cm of height when horizontal flight began. The
front end now measures the noise of each sample from IMU second
differences and whitens each IMU residual by the larger of the nominal and
measured noise ([design](rust_slam.md), item 7). eee_01 went from 8.8 to
4.0 cm, and rtp_01 from 10.5 to 4.5 cm.

Newer College and Hilti, full rigidly aligned RMSE (later-flight RMSE after
aligning on the first third in brackets):

| Sequence | **Ours, smoothed** | 2026-12-03 build | Previous estimator | Heap |
| --- | ---: | ---: | ---: | ---: |
| Newer College *stairs* | **4.93 cm** (**6.26**) | 5.95 cm (8.50) | 5.18 cm (6.49) | 0.17 GB |
| Hilti *exp14* | **4.50 cm** (11.25) | 4.55 cm (10.98) | 5.15 cm (14.00) | 0.09 GB |

(The previous-estimator NTU and stairs/Hilti numbers are the earlier
odometry builds documented in [ntu_viral.md](ntu_viral.md) and
[external_datasets.md](external_datasets.md), LiDAR + IMU, loop closure off.)

### Reading the results

* **Against FAST-LIO2** (LiDAR + IMU, like ours): better on all 7 NTU
  flights, by 1.7–3.9×.
* **Against FAST-LIVO2**, which adds a camera:
  * better on eee_03, nya_01 and nya_02;
  * worse on eee_02 (by 1.0 cm), eee_01 (0.9 cm) and sbs_01 (0.6 cm).

  Over the six flights it publishes, the means are 3.05 cm for ours
  (online 3.04 cm) and 3.03 cm for FAST-LIVO2, so the two are level
  (FAST-LIO2: 8.0 cm).
* **Against our own previous builds**:
  * better on handheld (1.2 m vs 7.6 m), Hilti (4.5 vs 5.1 cm), stairs
    (4.9 vs 5.2 cm) and nya_01;
  * worse on eee_03 and eee_02 by 0.4 cm.

  The earlier builds kept every state in the estimate. This one has bounded
  memory: heap 0.09–0.71 GB per run, and 0.77 GB on the 27-minute handheld
  (4.2 GB before paging).
* We cannot compare memory with FAST-LIO2 or FAST-LIVO2: their numbers are
  published trajectories, not local runs.
* **Online ≈ smoothed** everywhere except handheld. The back end corrects
  the map, so later tracking already uses the corrected geometry.

### Memory

On the handheld recording the heap grew to 4.2 GB, almost all of it the
points of completed submaps. These are now written to
`output/submaps/*.bin` when a submap completes and memory-mapped
read-only. The tracking map and loop verification read them through the
mapping, and `map.ply` is written by streaming 32 m tiles. The directory
is removed afterwards. Accuracy is unchanged (1.205 m smoothed), and peak
heap fell to 0.77 GB. About 0.4 GB of the remaining heap grows slowly with
time and is not yet attributed (`SLAM_MEM=1` prints a breakdown).

### Bugs these runs exposed (fixed)

1. **Double-counted marginal prior.** Retiring a submap anchor folded the
   factors on it into the marginal prior. Those factors include the
   previous marginal, which was then added a second time. Its information
   doubled with every retirement, until the estimate was so overconfident
   in stale states that tracking failed:
   * handheld after ≈360 s.

   A longer lag only delayed it. Ablations isolated it: without
   marginalization, or without retirement, tracking held. A
   Schur-complement unit test now checks marginalization against the dense
   covariance.
2. **IMU overweighting under vibration**: see eee_01 above.
3. **The last submap was never searched for loops.** It was never
   completed, so a recording that ends where it began did not close the
   loop. `finish()` now completes it and searches it.
4. **False loop in a stairwell.** On Newer College *stairs*, the floor below
   registered with 43 % inliers and claimed a 5.2 m / 12° correction after
   36 m of walking. The other gates do not test plausibility. With it, the
   error was 62 cm.

   Loops are now drift-gated: correction ≤ 1 m + 2 % of the path and
   1° + 0.02°/m. With the gate, stairs keeps three consistent loops
   (≤ 0.02 m / 0.9°) and scores 6.0 cm. No loop on the other recordings
   exceeded the gate.

## Synthetic verification (`cargo test --release`)

* Finite-difference checks of every factor Jacobian, and the incremental
  smoother against a dense batch solve (chains, loop closures, changed
  factors).
* Schur complement: the reduced system keeps the optimum and covariance of
  the kept variables.
* Pose graph: a loop removes the drift of a square, a false loop is
  outvoted, tilt stays where the IMU puts it.
* Place descriptor: a rotated, shifted revisit is matched among distractors
  and its yaw recovered.
* Simulated room, 400 Hz IMU and spinning 16-ring LiDAR with per-return
  times, with an oracle map and with a self-built map (with
  marginalization).
* Ring corridor with a degenerate straight and symmetric layout: place
  recognition proposes aliased matches that the rotation gate rejects, and
  the accepted loop must cut the drift.

44 tests pass; 4 diagnostic tests are ignored by default.

## Open issues

1. Dense submap-to-submap factors or smaller submaps would let
   loops bend the map within a submap.
2. eee_02, eee_01 and sbs_01 are 0.6–1.0 cm behind camera-aided FAST-LIVO2.
3. About 0.4 GB of handheld heap grows with time and is not attributed.
4. The NTU comparison uses the authors' saved trajectories, not controlled
   reruns.
