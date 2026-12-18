# Boopatha

Rust LiDAR–inertial SLAM for offline 3D mapping and trajectory estimation.

## Try it with Rust and Cargo

From the repository root, use a current stable Rust toolchain. The first
command generates eight seconds of simulated IMU and spinning LiDAR data in
a room with three pillars. It needs no external recording, ROS or Python.
Repeat runs reuse matching demo files. If either file is missing or differs,
move the existing files out of `data/demo/` before regenerating the pair.

```bash
cargo run --locked --release --bin demo
cargo run --locked --release -- --profile config/demo.json --headless
```

Look in the printed output directory for `map.ply`, `trajectory.tum`,
`accuracy.json` and `slam_summary.json`. Omit `--headless` to use Rerun.
The demo checks the offline pipeline. It is too short for loop closure and
its simulated accuracy does not predict real sensor accuracy.

See the [Rust benchmark guide](docs/benchmark.md) for recording conversion,
comparisons with loop detection disabled and common-sample trajectory scoring.

## Estimator

LiDAR–inertial SLAM in Rust, in two layers. A bounded front end tracks a
continuous-time trajectory, the IMU biases and gravity against a local map
and marginalizes old states, which bounds the active estimation window. A back end estimates
the map as a pose graph over submaps, with IMU tilt factors, loop closures
from pose proximity and place recognition, and consensus rejection of false
matches. A loop closure moves the map, and the front end tracks against the
corrected geometry from the next sweep on. See
[the design](docs/rust_slam.md) and [the validation results](docs/validation.md).

* **Front end**: a non-uniform cumulative cubic B-spline on SO(3) × R³ with
  motion-adaptive knots. Raw IMU samples and every LiDAR return are factors
  at their own timestamps, in an incremental smoother (iSAM2) with
  Schur-complement marginalization of everything older than a few seconds.
* **Map**: submaps stored in the frame of their start pose. Recent submaps'
  poses are front-end variables, refined jointly with the trajectory; when
  a submap ages out, its pose is marginalized and handed to the back end,
  which places it in the map frame.
* **Back end**: a submap pose graph with odometry, gravity-tilt and loop
  factors. Loop factors carry the registration's 6×6 information, so a
  corridor match constrains only what the geometry observed. Conflicting
  loops are outvoted by the rest of the graph.
* **Loop closure**: proximity candidates within a drift-dependent radius,
  and a rotation-invariant descriptor of each whole submap for place
  recognition. Verification is multi-hypothesis ICP with rejection of
  ambiguous, degenerate, inconsistent matches and of corrections larger
  than odometry can have drifted.

On seven NTU VIRAL flights it beats FAST-LIO2's published trajectories on
all seven, using LiDAR + IMU only. Its mean over six flights is 3.05 cm,
level with camera-aided FAST-LIVO2 (3.03 cm), against 8.0 cm for FAST-LIO2.
IMU residuals are weighted by the vibration measured from the IMU itself,
and completed submaps are paged to disk. Peak heap is 0.09–0.77 GB, the
largest on a 27-minute recording. See [validation](docs/validation.md).

```bash
cargo run --release                       # generated demo with live Rerun viewer
cargo run --release -- --headless --profile config/demo.json
cargo test --release --workspace
```

Each invocation needs a fresh output directory (the default is a new directory
under `slam-output/`). Ctrl+C stops input and saves what has been finalized.
With a viewer, replay is paced to source time (`--replay-speed` scales it), and
the visualization (trajectory, map, submap anchors, loop closures) is also
recorded to `visual_output.rrd`. Headless runs process as fast as possible.
`RERUN_URL` connects to an existing Rerun viewer.

## Profiles

| Profile | Recording | Reference |
| --- | --- | --- |
| [config/demo.json](config/demo.json) (default) | `data/demo/room.mcap` | Synthetic trajectory |
| [config/lvi_sam_handheld.json](config/lvi_sam_handheld.json) | `data/lvi_sam/handheld.mcap` | GNSS receiver track |
| `config/{hilti_exp14,newer_college_stairs,ntu_viral_eee03}_lio.json` | see [datasets](docs/datasets.md) | |

A profile carries the bag, the IMU (topic, noise densities, gravity) and the
LiDAR (topic, `body_to_lidar` extrinsic, range limits). An optional
`exclusion_box_m` gives half-extents of a box around the sensor whose
returns are dropped, so a carrier never enters the map; an axis of 0 is
unconstrained. A profile may also name an offline `reference` (with
`reference_frame_in_body` for `.traj` files) and an optional `slam` section
with estimator settings ([estimator.rs](src/slam/estimator.rs) `Params`).
Unknown fields are rejected. `--profile` selects a profile and `--bag`
overrides the recording. LiDAR scans without valid returns (all out of
range or excluded) are skipped and counted.

## Outputs

* `trajectory.tum`: the smoothed trajectory.
* `trajectory_online.tum`: each pose as it left the active window, before
  later loop closures moved it.
* `map.ply`: every submap at its final anchor (written in tiles; the
  temporary `submaps/` page files are removed afterwards).
* `loops.json`: loop closures, whether the graph kept them, and their final residuals.
* `estimator_metrics.csv`, `slam_summary.json` (timing per stage, smoother
  and loop statistics), `run_manifest.json`, `profile.json`.
* With a reference, `accuracy.json`: the absolute trajectory error of both
  trajectories (yaw and translation fitted on all samples), plus a forward
  metric fitted on the first third (`--reference-prefix-s`) when the
  reference has enough samples. References never enter estimation.

## History

Until 2026-12-03 this was LiDAR–inertial *odometry*: the map was frozen in the
drifting odometry frame, and a separate pose graph only post-corrected the
output trajectory. An intermediate version kept the whole trajectory, map
anchors and loops in one unmarginalized smoother; it was replaced by the
two-layer design because memory grew to 8–9 GB on 15–30 min recordings. That version also carried experimental camera fusion,
GNSS fusion and a reinforcement-learning noise controller. They were removed
in the rearchitecture to SLAM; their results remain in
[ntu_viral.md](docs/ntu_viral.md) and
[external_datasets.md](docs/external_datasets.md) for reference.
