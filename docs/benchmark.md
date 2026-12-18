# Reproduce an offline benchmark

Run these commands from the repository root on Linux. Use a fresh destination
for each conversion and replay. Keep the profile, calibration, sensor timestamps
and executable fixed when comparing algorithms.

## NTU VIRAL

Obtain the original eee_03 ROS1 recording from the
[dataset authors](https://ntu-aris.github.io/ntu_viral_dataset/).
Replace the first argument with the path to your extracted bag.

```bash
cargo build --locked --release --bins
target/release/prepare eee_03.bag ntu-input --profile config/ntu_viral_eee03_lio.json --ntu
target/release/boopatha --headless --profile config/ntu_viral_eee03_lio.json --bag ntu-input/sensors.mcap --output slam-output/with-loops
target/release/boopatha --headless --profile config/ntu_viral_eee03_lio.json --bag ntu-input/sensors.mcap --output slam-output/without-loops --no-loops
target/release/score --ntu --reference ntu-input/leica_reference.csv --prefix-s 60 slam-output/with-loops slam-output/without-loops --output slam-output/comparison.json
```

The converter reads indexed ROS1 v2 bags with uncompressed or LZ4 chunks
up to 256 MiB. It extracts Imu and PointCloud2 by the exact profile topics.
The NTU flag regularizes the horizontal Ouster clock from the first and last
header times and sweep count. Leica positions go into a separate CSV.
The flag on the scorer applies the published prism offset in the body frame.
Conversion reads messages in storage order. Check that the source recording
is time ordered before comparing against an index-sorted conversion.

For Hilti exp14, use `config/hilti_exp14_lio.json` and omit both NTU flags.
Pass the IMU-frame ground truth TUM file directly to the scorer. For other
reference frames use `--dataset-info` with a JSON 4×4 `T_body_reference`
matrix. The scorer uses its translation in metres. Verify that calibration
matches the recording. Historical Python scripts also cover retired camera
experiments and plotting. The workflow above runs entirely through Cargo.

## Interpret the results

* The scorer accepts TUM files or run directories. It interpolates marker
  positions across gaps up to 150 ms by default. Every run uses the same
  reference timestamps. Inspect coverage alongside errors.
* The full metric uses a rigid 3D fit at fixed scale. The later-flight metric
  fits the prefix starting at the earliest estimated timestamp and scores
  only subsequent samples. A null result means the fit was unavailable.
  Require at least 10 prefix and 20 later samples and motion on two axes.
  This differs from the built-in yaw and translation fit in accuracy.json.
* Disabling detection keeps the local window, anchor retirement and graph
  optimization. The recorded online trajectory still includes earlier map
  corrections when loops are enabled.
* The summary reports nearest-rank p50, p95, p99 and maximum elapsed time
  for successful push_sweep calls in milliseconds. Decoding, viewer work,
  failed initialization and final export are excluded. This measures estimator
  latency. Live sensor backlog and end-to-end delay need separate measurements.
* For comparisons on real hardware, record the CPU, thread count, memory,
  software revision and other workloads. Run each configuration in isolation.

## Local verification on 2026-12-18

These are individual release runs during development.
Workloads overlapped, so these runs do not establish isolated runtime.

| Recording | Sweeps | Reference pairs | Full RMSE | Later RMSE | Loops kept |
| --- | ---: | ---: | ---: | ---: | ---: |
| NTU VIRAL eee_03 | 1805 | 2990 | 2.53 cm | 7.31 cm | 11 |
| Hilti exp14 | 731 | 681 | 4.26 cm | 9.33 cm | 3 |

NTU and Hilti used Rust conversion and rigid alignment with 60 s and 25 s
prefixes respectively.
