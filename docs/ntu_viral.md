# NTU VIRAL eee_03

> **Historical results.** These numbers come from the earlier odometry
> estimator, including its camera fusion and RL controller. Both were removed
> in the 2026-12-03 rearchitecture to LiDAR–inertial SLAM (see
> [rust_slam.md](rust_slam.md)). Only the `*_lio.json` profiles remain.
> Camera-on commands below no longer run.

This is a second camera/IMU/LiDAR recording, from a drone flying around the
NTU EEE carpark. The sequence lasts 181.35 seconds. We use the left monochrome
camera, horizontal Ouster OS1-16 and VectorNav VN100. The Leica prism positions
provide an independent reference and never enter estimation. The right camera,
vertical LiDAR, DJI sensors and UWB are not used by these profiles.

Sources: [official dataset](https://ntu-aris.github.io/ntu_viral_dataset/),
[download mirror](https://huggingface.co/datasets/Yuan-Shenghai/NTU-VIRAL-DATASET),
[evaluation tutorial](https://ntu-aris.github.io/ntu_viral_dataset/evaluation_tutorial.html).
The dataset is distributed under CC BY-NC-SA 4.0.

## Preparation

Install the conversion dependencies in an isolated environment, download the
approximately 2 GB archive and extract it:

```bash
uv venv --python /usr/bin/python3 --system-site-packages .tools/viral-venv
uv pip install --python .tools/viral-venv/bin/python -r scripts/requirements-datasets.txt
curl -fL --create-dirs 'https://huggingface.co/datasets/Yuan-Shenghai/NTU-VIRAL-DATASET/resolve/main/sequences/eee_03.zip?download=true' -o data/ntu_viral/eee_03.zip
python3 -m zipfile -e data/ntu_viral/eee_03.zip data/ntu_viral/eee_03
.tools/viral-venv/bin/python scripts/prepare_ntu_viral.py \
  data/ntu_viral/eee_03/eee_03/eee_03.bag data/ntu_viral/restamped \
  --regularize-lidar-clock
```

The converter selects the four sensor/reference topics and writes MCAP plus
`leica_reference.csv`. It records the input bag hash and processing in
`conversion.json`. Conversion requires a destination without existing outputs.
Omit `--regularize-lidar-clock` and choose another destination to preserve every
sensor message and timestamp exactly.

## Calibration and timing

The profiles use `camera_left.yaml`, `lidar_horz.yaml` and `leica_prism.yaml`
from the **eee_03 archive**, rather than the different generic camera intrinsics
in some baseline configurations. Pinhole/Brown projection uses `xi = 0`.
The published camera-to-IMU shift is −0.0199575325817 seconds. The original
`imu_v100.yaml` repeats the `gyro_std` key for the random walk; its noise density
is 0.00367396706572 rad/s/√Hz and random walk is 0.0000266 rad/s²/√Hz, consistent
with the [Coco-LIC configuration](https://github.com/APRIL-ZJU/Coco-LIC/blob/4ead7e423f67b3e15a86de4ee551bb7c752f2cd8/config/ct_odometry_viral.yaml).

Ouster headers mark scan end, while `uint32 t` contains positive nanoseconds
from scan start. The profile applies −0.1003 seconds to the cloud, matching
[Coco-LIC's timestamp convention](https://github.com/APRIL-ZJU/Coco-LIC/blob/4ead7e423f67b3e15a86de4ee551bb7c752f2cd8/src/odom/msg_manager.cpp#L595).
This convention adjustment is separate from timestamp jitter. For the latter,
preparation implements the dataset authors'
[restamping method](https://github.com/ntu-aris/ntu_viral_dataset/blob/7048138da75e00ee602dda361f4943ff51d0d127/utils/restamp.py):
uniformly space LiDAR header stamps between their original first/last values,
preserving per-point offsets, and set LiDAR log time to header + 1 ms. Camera,
VectorNav and Leica messages are preserved. The original bag is retained.

`T_Body_Lidar` is a LiDAR-to-body transform; the profile stores its inverse
because `body_to_lidar` follows the opposite convention.

## Run and compare

The camera profile enables actual camera fusion. The comparison profile differs
only in `ct.use_camera`. Both disable loop closure to isolate the camera's
contribution, and fix camera extrinsics. They now use `imu_noise_scale = 0.1`,
selected on capped `nya_01` takeoff replays after the frozen transfer validation
exposed a vertical-motion failure. See the latest takeoff-fix section below;
earlier result sections retain their original settings and scores. Other estimator
parameters retain the handheld defaults, including 5-pixel camera noise. The
initial transfer results below used `imu_noise_scale = 1.0`.

```bash
target/release/boopatha --headless --profile config/ntu_viral_eee03_lio.json \
  --output output/ntu_viral_eee03_camera_restamped
target/release/boopatha --headless --profile config/ntu_viral_eee03_lio.json \
  --output output/ntu_viral_eee03_lio_restamped
.tools/viral-venv/bin/python scripts/evaluate_ntu_viral.py \
  output/ntu_viral_eee03_camera_restamped output/ntu_viral_eee03_lio_restamped \
  --reference data/ntu_viral/restamped/leica_reference.csv \
  --output output/ntu_viral_eee03_comparison.json
```

Omit `--headless` for the live viewer. Each run needs a fresh output directory.
Add `--plot output/ntu_viral_eee03_comparison.png` to the evaluation command if
Matplotlib is installed in the selected environment.

## Evaluation

Leica tracks a prism roughly 0.4 m from the IMU. The evaluator first computes
`p_prism = p_body + R_world_body × [-0.293656, -0.012288, -0.273095] m` for
each estimated pose, then interpolates prism positions at reference timestamps.
It reports both rigidly aligned ATE over all overlapping samples and held-out
error after fixing alignment on the first 60 seconds of estimated trajectory.
Scale remains one in both cases. Leica first acquires the prism about 29 seconds
into the bag, so only part of that prefix contains reference data.

This uses full rigid alignment because the laser tracker's world frame is
arbitrary. The handheld GNSS evaluation fits only yaw and origin; its numerical
scores are therefore not directly comparable to these NTU scores.

## Initial results (2026-11-17)

Both corrected-clock runs processed the complete recording (1805 sweeps,
180.45 seconds of estimated trajectory), using the same estimator source,
recording and parameters except `ct.use_camera`. There are 2990 overlapping
Leica reference positions. The camera maintains a median of 162 tracks after
35 seconds, with median reprojection RMS 6.27 pixels.

| Configuration | Full rigidly aligned 3D ATE RMSE | Held-out 3D RMSE, 60 s prefix |
| --- | ---: | ---: |
| IMU + LiDAR | 78.114 m | 175.244 m |
| Camera + IMU + LiDAR | 35.717 m | 87.436 m |

The camera reduces full-trajectory error by 54%, but **both runs exhibit severe
drift after takeoff**. These are failed accuracy validations, despite the replay
processes exiting successfully. They establish a reproduction case for checking
sensor conventions, initialization and tracking under flight motion; they do not
establish reliable camera/IMU/LiDAR SLAM on NTU VIRAL. The initial estimator
settings were transferred from the handheld recording without optimization on
the Leica reference.

The separate run with the original jittery LiDAR clock was substantially worse
(IMU + LiDAR full ATE 1333.804 m). The documented restamping reduced that error,
but did not resolve the underlying failure. Its maximum header correction was
24.996 ms. A byte comparison of all 77,092 converted messages confirms that
non-LiDAR messages/timestamps and LiDAR per-point measurements are preserved.

Artifacts:

* `output/ntu_viral_eee03_report/comparison.json` — scores, complete profiles,
  summaries, source fingerprints and comparison-control checks.
* `output/ntu_viral_eee03_report/comparison.png` — trajectory and error plots.
* `output/ntu_viral_eee03_{camera,lio}_restamped/` — trajectory, map and metrics.
* `data/ntu_viral/restamped/{conversion,verification}.json` — preparation provenance
  and byte-comparison results.

## Gravity-direction prior fix (2026-11-17)

The initial failure above was caused by an inconsistency in the gravity
marginalization prior. Gravity has two observable tilt components, but the
prior used a three-component SO(3) logarithm while the state update discarded
the rotation about gravity. During flight, the solver generated large steps in
that discarded component and could no longer reliably minimize the actual
cost. The prior now measures gravity direction with its matching Jacobian;
camera extrinsic rotation retains its full SO(3) prior.

No sensor calibration, noise settings, knot settings, window length, iteration
budget or loop-closure settings changed for the measured before/after runs.
Neither GNSS nor Leica positions enter estimation.

| Configuration | Full rigidly aligned 3D ATE RMSE | Held-out 3D RMSE |
| --- | ---: | ---: |
| Before: camera + IMU + LiDAR | 35.717 m | 87.436 m |
| **Fixed: camera + IMU + LiDAR** | **0.225 m** | **0.786 m** |
| Before: IMU + LiDAR | 78.114 m | 175.244 m |
| Fixed: IMU + LiDAR | 0.220 m | 0.762 m |
| FAST-LIO2, published trajectory | 0.111 m | 0.341 m |

All five scores use the same 2990 Leica samples, fixed metric scale, prism
offset compensation and a shared absolute prefix cutoff; there are 2351
held-out samples. Interpolation permits gaps up to 150 ms so the published
10 Hz trajectory (maximum gap 120 ms) uses the same reference pairs as our
20 Hz output. This change does not change any of the previous local-run scores.

The FAST-LIO2 trajectory is supplied by the
[dataset authors](https://github.com/ntu-aris/fastlio2_sample/blob/e9003485b7e37400f238083e8e93ab04acef0e2a/result_eee_03/odometry.csv).
It was **not rerun locally**; its original execution and preprocessing settings
were not controlled in this experiment. It provides an external accuracy
reference. Coco-LIC is the closest architectural comparison and FAST-LIVO2 is
another camera/IMU/LiDAR baseline, but neither was executed for this fix.

The corrected camera run has median position error 0.059 m and 95th-percentile
error 0.120 m after whole-trajectory alignment. Its remaining largest error is
around takeoff (maximum 1.10 m); fitting the alignment on a prefix containing
that transient explains the larger held-out error. Camera fusion is nearly
neutral once the underlying estimator is fixed.

Verification: all Rust workspace tests passed, including a new check that the
gravity prior ignores rotation about gravity and matches finite differences;
all four Python evaluator checks passed. A matched 120-second handheld
regression changed GNSS held-out RMSE from 1.102 m to 1.131 m. These results
establish improvement on this NTU sequence; a second flight sequence has not
yet been tested.

Artifacts:

* `output/ntu_viral_accuracy_improved/comparison.json` — before/after scores,
  source fingerprints, profiles, reference comparison and control checks.
* `output/ntu_viral_accuracy_improved/comparison.png` — trajectory/error plot.
* `output/ntu_viral_accuracy_improved/build_report.py` — report reproduction.
* `output/ntu_viral_accuracy_work/gravity_fixed_{camera,lio}_full/` — corrected
  trajectories, maps and sensor metrics.
* `output/ntu_viral_accuracy_work/handheld_{before,after}_120/` — regression runs.

The existing NTU run commands above use the fixed estimator after rebuilding.
Choose fresh output directories to preserve prior results.

## IMU weighting refinement (2026-11-17)

The remaining error after the gravity-prior fix was dominated by an approximately
1.1 m height offset acquired during takeoff. Increasing the raw IMU information
weight prevented that initial vertical motion from being lost to LiDAR
associations. The only retained change in this refinement is
`ct.imu_noise_scale: 1.0 → 0.3` in both NTU profiles: raw IMU standard deviations
are multiplied by 0.3, giving their factors approximately 11.1 times their
previous information weight. Sensor calibration, bias random-walk settings,
camera settings and estimator source are unchanged. The handheld profile is
unchanged.

**Parameter selection:** the setting was chosen using offline evaluation of
development replays capped at the first 60 seconds. Reference positions informed
that selection; they are never fed into the estimator. No further tuning used
the remaining flight. Uniform knots, more solver iterations and a restricted
motion-prediction variant were also checked on that development prefix; the
prediction variant was not retained. Trial scores and unchanged-source hashes
are included in the report.

| Configuration | Full aligned 3D RMSE | Held-out 3D RMSE | Maximum aligned error |
| --- | ---: | ---: | ---: |
| Previous camera + IMU + LiDAR, scale 1.0 | 0.225 m | 0.786 m | 1.102 m |
| **Refined camera + IMU + LiDAR, scale 0.3** | **0.026 m** | **0.046 m** | **0.075 m** |
| Previous IMU + LiDAR, scale 1.0 | 0.220 m | 0.762 m | 1.084 m |
| Refined IMU + LiDAR, scale 0.3 | 0.025 m | 0.051 m | 0.079 m |
| FAST-LIO2, published trajectory | 0.111 m | 0.341 m | 0.251 m |

The full runs cover the same 180.45 seconds of estimated trajectory and 2990
Leica positions. Scale stays fixed to one; prism compensation and the absolute
60-second prefix cutoff are unchanged (2351 held-out samples). The camera run
improves full RMSE by 88.4% and held-out RMSE by 94.1% relative to the previous
gravity-fixed result.

The published FAST-LIO2 trace remains an external reference, not a controlled
local rerun. Our weighting was developed on this sequence, so this table does
not establish a general ranking of algorithms. A second NTU flight has not yet
been validated.

All 83 Rust workspace checks passed (4 ignored), all four evaluator checks
passed, and all four synthetic tests also passed with `imu_noise_scale = 0.3`.
The repeated 120-second handheld run has exactly the same profile and GNSS
metrics as before: 1.130890 m held-out RMSE.

Latest artifacts:

* `output/ntu_viral_accuracy_refined/comparison.json` — scores, controls,
  development trials, source hashes and regression results.
* `output/ntu_viral_accuracy_refined/comparison.png` — takeoff and held-out errors.
* `output/ntu_viral_accuracy_refined/build_report.py` — report reproduction.
* `output/ntu_viral_accuracy_next/weighted_{camera,lio}_full/` — saved runs.
* `output/ntu_viral_accuracy_next/{workspace_tests,weighted_synthetic_tests}.log`
  — test results.

Verification:

```bash
cargo test --release --workspace
.tools/viral-venv/bin/python -m unittest discover -s scripts -p 'test_*.py'
```

## Frozen-setting transfer validation (2026-11-17)

Two additional flights were selected before evaluation: `eee_02` at the EEE
carpark and `nya_01` inside the Nanyang Auditorium. The release executable,
all Rust source files and both NTU profiles were hashed before downloading the
new data. All four full-flight replays used that executable and those settings,
including `imu_noise_scale = 0.3`, fixed camera extrinsics and disabled loop
closure. Only `--bag` changed. Published camera, IMU, LiDAR and prism calibration
matches the development flight exactly apart from `dataset_name`. Archive
SHA-256 hashes match the dataset publisher's metadata. No new-flight tuning was
performed, and reference poses never entered estimation.

The following are full-flight, fixed-scale SE(3)-aligned prism position RMSEs,
rescored at the same reference timestamps for every method on each flight:

| Sequence | Our camera + IMU + LiDAR | Our IMU + LiDAR | FAST-LIVO2 | FAST-LIO2 |
| --- | ---: | ---: | ---: | ---: |
| eee_03, development | 2.60 cm | 2.47 cm | 3.00 cm | 11.07 cm |
| **eee_02, new** | **2.96 cm** | **2.67 cm** | **1.99 cm** | **6.83 cm** |
| **nya_01, new** | **47.65 cm** | **35.39 cm** | **3.63 cm** | **5.36 cm** |

FAST-LIVO2 and FAST-LIO2 are authors' saved trajectories, **not controlled local
reruns**. Their pinned source URLs and file hashes are in the comparison report.
FAST-LIVO2's supplied positions already include prism compensation; it is not
applied twice. The common reference sets contain 2990, 5512 and 7720 positions
respectively. `nya_01` has 7769 reference positions available; the report records
which samples each trajectory can interpolate before taking the common set.

Transfer is uneven. Carpark performance remains near 3 cm, while auditorium
accuracy is substantially worse than both external baselines. Camera fusion is
worse than our camera-disabled configuration on both new flights. Across the
two new flights, sample-weighted full ATE is 36.45 cm with camera, 27.09 cm without
camera, 3.06 cm for FAST-LIVO2 and 6.02 cm for FAST-LIO2. The development flight is
excluded from that aggregate; each flight has its own rigid alignment.

The auditorium discrepancy is mainly vertical. After full alignment, mean
preflight height error is +1.02 m with camera and +0.75 m without it. Both have a
large height discrepancy between preflight and airborne segments, suggesting
that vertical-motion handling around takeoff needs investigation. This localizes
the observed weakness without proving its cause. The camera aggravates the
result and does not explain the underlying camera-disabled failure.

The frozen 60-second alignment prefix is effectively stationary on `nya_01`:
reference positions span only millimetres, so heading cannot be fitted reliably.
Its prefix-aligned later-flight scores are retained and explicitly flagged in
the report; they are unsuitable for ranking drift. Full-flight ATE is the primary
comparison. For `eee_02`, later-flight RMSE is 20.66 cm with camera, 21.29 cm without,
5.52 cm for FAST-LIVO2 and 39.15 cm for FAST-LIO2. The alignment cutoff was not
changed after observing either flight.

Reproduce either new local replay with the original profile and recording override:

```bash
target/release/boopatha --headless --profile config/ntu_viral_eee03_lio.json \
  --bag data/ntu_viral/transfer/nya_01/nya_01.mcap \
  --output output/ntu_viral_nya01_camera_repeat
```

Use `config/ntu_viral_eee03_lio.json` for the camera-disabled comparison and a
fresh output directory. The conversion uses the same clock regularization as
the development recording. The new archives and original bags are retained.

Artifacts:

* `output/ntu_viral_transfer_validation/README.md` — complete comparison and limits.
* `output/ntu_viral_transfer_validation/comparison.json` — scores, source hashes,
  full profiles, coverage checks and error statistics by flight interval.
* `output/ntu_viral_transfer_validation/frozen_protocol.json` — prereplay hashes
  and the selected sequences/evaluation settings.
* `output/ntu_viral_transfer_validation/full_ate_errors.png` — primary error curves.
* `output/ntu_viral_transfer_validation/comparison.png` — trajectories and
  prefix-aligned errors, with the stationary-prefix warning.
* `output/ntu_viral_transfer_validation/{prepare_flight,run_validation,build_report}.py`
  — preparation, replay and report reproduction.
* `output/ntu_viral_transfer_validation/{eee_02,nya_01}_{camera,lio}/` — all four
  complete local replay outputs; process logs are beside these directories.
* `data/ntu_viral/transfer/{eee_02,nya_01}/conversion.json` — conversion provenance.

The unchanged source, profiles and executable hashes were verified again during
report generation, and the four evaluator checks passed. This experiment changes
no estimator code or tuning. It establishes a reproducible robustness failure
on the auditorium flight rather than a general superiority claim from eee_03.

## Takeoff weighting fix (2026-11-17)

The failed auditorium flight above was used as a development case. Saved
metrics show accelerometer-bias excursions of approximately 3 m/s² around
takeoff, along with a large discrepancy between preflight and airborne height.
The gyro/accelerometer constraints were too weak relative to the other factors
for this transition in the joint estimator. Capped takeoff replays isolated the
weighting change: weakening gyro constraints alone barely helped; strengthening
both raw IMU constraints reduced takeoff-interval RMSE from 41.3 cm to 1.28 cm
without camera and 1.35 cm with camera. A graduated LiDAR-loss prototype was
tested and removed. No estimator source change was retained.

The production change is **`ct.imu_noise_scale: 0.3 → 0.1`** in both NTU profiles,
increasing raw gyro and acceleration information by 9x. Published IMU noise
densities, calibration, timestamps, camera weighting, spline settings, bias
random walks and loop-closure settings are unchanged. The handheld profile is
unchanged. Source hashes prove the estimator matches the pre-fix source exactly.

One setting was fixed before all six complete replays. The following full ATE
scores use fixed-scale SE(3) alignment and identical Leica samples for every
method on each flight:

| Sequence | Previous camera + IMU + LiDAR | Fixed camera + IMU + LiDAR | Previous IMU + LiDAR | Fixed IMU + LiDAR |
| --- | ---: | ---: | ---: | ---: |
| eee_03 | 2.60 cm | 2.85 cm | 2.47 cm | 2.77 cm |
| eee_02 | 2.96 cm | 2.80 cm | 2.67 cm | 2.65 cm |
| nya_01 | 47.65 cm | **2.72 cm** | 35.39 cm | **2.57 cm** |

The camera configuration's full-flight error on `nya_01` falls by 94.3%. Its
takeoff height now tracks the Leica reference. Camera fusion remains close to,
and slightly worse than, the camera-disabled configuration on all three flights.
The retained setting improves robustness to the failed transition; it does not
improve every metric. `eee_03` full camera error rises by 2.6 mm, and `eee_02`
later-flight camera error rises from 9.36 to 12.40 cm under the matched
90-second alignment protocol.

The new report uses an explicitly fixed **90-second alignment prefix** for its
later-flight metric, with identical cutoffs before/after and for the external
baselines. That prefix includes motion on `nya_01`; the previous 60-second
prefix was stationary and could not establish heading. Full ATE scoring is
unchanged. With the 90-second prefix, `nya_01` later-flight RMSE improves from
110.62 to 3.83 cm with camera and 76.71 to 3.72 cm without camera. Earlier frozen
reports and their original prefix scores remain preserved.

The published FAST-LIVO2 traces score 3.00, 1.99 and 3.63 cm full ATE on eee_03,
eee_02 and nya_01 respectively; FAST-LIO2 scores 11.07, 6.83 and 5.36 cm. These
are authors' saved trajectories rescored locally, not controlled local reruns.
Since `nya_01` informed the new setting, these are development/regression results,
not an independent blind ranking. [Hilti–Oxford and other validation datasets](datasets.md)
provide options for the next independent test.

All **83 Rust checks passed** (4 ignored), including synthetic estimation with
`SIM_PARAMS='{"imu_noise_scale":0.1}'`; all four Python evaluator checks passed.
The report verifies source/profile controls, complete flight coverage, no GPS
fusion, disabled loops and equal reference samples (2990 / 5512 / 7720).

Artifacts in `output/ntu_viral_takeoff_fix/`:

* `README.md`, `comparison.json` and `comparison.png` — paired scores, source
  controls, takeoff-height plots and complete-flight error curves.
* `final_settings_manifest.json` — settings and executable/source hashes fixed
  before the six complete replays.
* `after_{eee_03,eee_02,nya_01}_{camera,lio}/` — complete runs and manifests.
* `before_sources.tar.gz` and `before_binary` — preserved pre-fix implementation.
* `development_probe_scores.json` and `probe_*/` — retained and discarded trials.
* `workspace_tests.log`, `evaluator_tests.log` — verification at the retained weight.
* `run_full_validation.py`, `build_report.py` — replay and report reproduction.
