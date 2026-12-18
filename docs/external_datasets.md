# External camera/IMU/LiDAR validation

> **Historical results.** These numbers come from the earlier odometry
> estimator, including its camera fusion and RL controller. Both were removed
> in the 2026-12-03 rearchitecture to LiDAR–inertial SLAM (see
> [rust_slam.md](rust_slam.md)). Only the `*_lio.json` profiles remain.
> Camera-on commands below no longer run.

Two complete, previously unused recordings were added and tested with the
estimator source and tuning frozen before scoring. Both use cam0, the associated
Alphasense IMU, and the dataset's LiDAR. Each recording was replayed once with
camera fusion and once with camera disabled. No reference positions enter the
estimator, no tuning used the new references, and loop closure is disabled.

## Results (2026-11-17)

Full aligned 3D position RMSE, with scale fixed to one and identical reference
timestamps within each camera/LiDAR comparison:

| Dataset / sequence | LiDAR + IMU | Camera + LiDAR + IMU | Reference pairs |
| --- | ---: | ---: | ---: |
| Hilti–Oxford 2022, exp14_basement_2 | **5.15 cm** | 5.77 cm | 681 |
| Newer College 2021, Stairs | **5.18 cm** | **Diverged: 444.60 m** | 1181 |

The LiDAR/IMU backbone transfers well to both new recordings. Camera fusion is
slightly worse on Hilti and unstable on Newer College Stairs. The camera-enabled
Stairs run exited normally and produced output, but **failed accuracy validation**.
Its prefix-aligned error first exceeds 1 m around 65.4 seconds and subsequently
grows without recovery. Use the camera-disabled profiles for these recordings;
the camera profiles reproduce an experimental configuration and its failure.

Hilti's dense 6-DoF development reference is in the IMU frame. Its separate
surveyed-position file has only **four** checkpoints: fitting a rigid alignment
to those points gives 6.85 cm RMSE for LiDAR/IMU and 7.89 cm with camera. This is a
limited sparse check; the dense scores above should not be described as validated
against an independent millimetre-accurate trajectory.

Newer College ground truth comes from LiDAR registration against a surveyed map,
so it is less independent of the LiDAR measurements than an external tracker.
The reference is for the computer-case base. Its origin in Alphasense IMU
coordinates is `[-0.038, -0.008, 0.065] m`; evaluation applies that lever arm once.
Hilti references are already expressed at the IMU origin.

The supplementary later-flight metric aligns on the first third of each
recording, fixed from sensor timestamps. Hilti later-flight RMSE is 14.20 cm
without camera and 16.37 cm with camera; Newer College gives 6.48 cm and 611.05 m.
The whole-flight ATE table and prefix-aligned plots use different alignment fits,
and the report labels both explicitly.

## Calibration and conversion

The camera streams use pinhole/equidistant projection, which the Rust
pinhole/MEI-plus-Brown implementation does not directly represent. Preparation
rectifies cam0 to a 720×540 pinhole image with a 90-degree horizontal field of
view and intrinsics `[360, 360, 359.5, 269.5]`. Optical axes and camera header
timestamps are unchanged; the published camera-to-IMU time shift is applied once
by the replay profile.

IMU and PointCloud2 messages, original header stamps, per-return LiDAR times,
and bag log times are preserved. Both point formats are already supported:
Hilti uses absolute float64 `timestamp` values and Newer College uses uint32 `t`
offsets from its scan-start header. No NTU clock restamping or −100.3 ms shift is
applied. The native LiDAR frames were checked against the publisher transforms:
`PandarXT-32` for Hilti and `os_sensor` for Newer College.

Camera extrinsics invert the published `T_cam_imu`. The LiDAR transforms are
inverted for the profile's `body_to_lidar` convention. Published calibration
reports specify gyro and accelerometer noise densities of 0.019, gyro random
walk 0.000266, and accelerometer random walk 0.0043. The Rust initializer measures
the actual sample rate. Sensor minimum range is 0.5 m for the handheld rigs;
mapping range is 60 m. These hardware/profile choices were fixed before scoring.

The estimator tuning is the existing `imu_noise_scale = 0.1`, 5-pixel camera
noise, fixed camera extrinsics and the unchanged Rust defaults. All four full
profiles and their hashes were recorded before replay. Within each pair,
`ct.use_camera` is the only configuration difference.

## Reproduce

The downloaded bags and published calibration/reference files are retained in
`data/hilti_2022/` and `data/newer_college/`. Prepared sensor-only MCAP files are
in `exp14/prepared/` and `stairs/prepared/` respectively.

Run the recommended camera-disabled configurations with fresh output directories:

```bash
target/release/boopatha --headless --profile config/hilti_exp14_lio.json \
  --output output/hilti_exp14_repeat
target/release/boopatha --headless --profile config/newer_college_stairs_lio.json \
  --output output/newer_college_stairs_repeat
```

Replace `_lio.json` with `_camera.json` to reproduce the experimental camera
results, including the known Stairs divergence.

`scripts/prepare_external_slam.py` converts a fresh bag destination and writes
profiles using the publisher calibration. For example:

```bash
.tools/viral-venv/bin/python scripts/prepare_external_slam.py hilti2022 \
  data/hilti_2022/exp14/exp14_basement_2.bag \
  data/hilti_2022/exp14/prepared_repeat \
  --calibration data/hilti_2022/calibration \
  --profile-prefix config/hilti_repeat
```

Additional preparation/plotting dependencies are listed in
`scripts/requirements-external-datasets.txt`. The current isolated environment
already contains them. Seven new preprocessing/evaluation tests and the four
existing NTU evaluator tests pass:

```bash
.tools/viral-venv/bin/python -m unittest discover -s scripts -p 'test_*.py'
```

The downloaded bag hashes match publisher SHA-256 metadata. All **61,774** stored
sensor messages were read back: message counts, payload digests and header/
publish timestamps match conversion records. IMU and LiDAR payload digests also
match their unmodified source messages. Verification files are beside the MCAPs.

Artifacts in `output/external_dataset_validation/` include all four replay
directories, process logs, `comparison.json`, `comparison.png`, the frozen
protocol/profiles, test results, download metadata and the report builder:

```bash
MPLCONFIGDIR=/tmp/boopatha-external-matplotlib .tools/viral-venv/bin/python \
  output/external_dataset_validation/build_report.py
```

## Why visual constraints can hurt

Our visual factors track image features against fixed 3D anchors derived from
the LiDAR map. An incorrect match, occlusion or depth anchor can therefore add
a plausible but biased pose constraint. If accepted, it can disturb pose,
gravity or bias estimates and then the map used by later measurements, creating
feedback. An ordinary reprojection residual gate does not guarantee that the
underlying match and anchor are correct.

The Stairs ablation localizes the failure to enabling camera factors. It does
not prove which track, depth, calibration/timing error or weighting issue starts
the divergence. On active visual sweeps, the median support is 17 tracks and
median reprojection RMS is 7.26 pixels. Stronger validation of visual updates,
anchor uncertainty and a fallback to the LiDAR/IMU estimate are investigation
targets; they are not implemented or claimed fixed by this test.

## Sources

* [Hilti–Oxford dataset, calibration and reference definitions](https://hilti-challenge.com/dataset-2022)
* [Hilti publisher repository](https://huggingface.co/datasets/Hilti-Research/hilti-slam-challenge-2022)
* [Newer College multi-camera dataset and Stairs sequence](https://ori-drs.github.io/newer-college-dataset/multi-cam/)
* [Newer College calibration and synchronization](https://ori-drs.github.io/newer-college-dataset/multi-cam/calibration-multi/)
* [Newer College reference-frame definitions](https://ori-drs.github.io/newer-college-dataset/multi-cam/platform-multi/)
* [Newer College publisher repository](https://huggingface.co/datasets/ori-drs/newer_college_dataset)

Hilti data is distributed under CC BY-NC-SA 3.0; Newer College under CC BY-NC-SA
4.0. Original files and attribution remain alongside the derived sensor files.
