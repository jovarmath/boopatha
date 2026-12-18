# Validation datasets

## External options

| Dataset | Reference | What it adds |
| --- | --- | --- |
| [Hilti–Oxford 2022](https://arxiv.org/abs/2208.09825) | Surveyed positions; selected sequences also provide dense reference trajectories | LiDAR, five cameras and IMU; stairs, construction sites and substantial vertical motion. exp14 is now tested. |
| [M2DGR](https://github.com/SJTU-ViSYS/M2DGR) | Motion capture, laser tracker or RTK, depending on sequence | Ground-robot operation indoors and outdoors, including elevators and visual degradation. Includes cameras, LiDAR and IMU. |
| [Newer College](https://ori-drs.github.io/newer-college-dataset/) | LiDAR registration against a separately surveyed map | Stereo camera, LiDAR and inertial streams; handheld walking, shaking and lighting changes. |

Hilti exp14 and Newer College 2021 Stairs have now been downloaded, integrated
and tested with frozen tuning. LiDAR/IMU full aligned RMSE is 5.15 cm and 5.18 cm
respectively. Camera fusion gives 5.77 cm on Hilti and diverges on Stairs. Use the
camera-disabled profiles for these recordings. See [the external validation](external_datasets.md)
for profiles, conversion details, reference limitations and the failed camera run.
M2DGR remains an untested option.

Newer College's [reference-generation method](https://ori-drs.github.io/newer-college-dataset/ground-truth/)
uses the Ouster measurements for registration, so its trajectory reference is
less independent of LiDAR than an external tracking system.

For each new dataset, select one camera and the IMU associated with the published
LiDAR calibration. Check camera projection, timestamps, per-return LiDAR times
and the reference sensor frame before replay. The existing projection supports
pinhole/unified camera models with radial-tangential distortion; other fisheye
models need rectification or a matching projection implementation. A dataset's
reference trajectory may be for the IMU, LiDAR or a tracking target; compensate
the documented transform once.

Freeze settings before evaluation on a new flight or sequence. Keep results used
for tuning separate from later validation, and compare algorithms at the same
reference timestamps with metric scale fixed.

## Recordings already in data

The following sensor topics were checked in the local MCAP summaries:

| Recording | Camera | IMU | LiDAR | Local reference |
| --- | --- | --- | --- | --- |
| `ntu_viral/restamped/eee_03.mcap` and `ntu_viral/transfer/{eee_02,nya_01}/*.mcap` | `/left/image_raw` | `/imu/imu` | `/os1_cloud_node1/points` | Leica CSV, with a body-to-prism offset |
| `lvi_sam/handheld.mcap` | `/camera/image_raw/compressed` | `/imu_correct` | `/points_raw` | GNSS track; useful for regression, with a much noisier reference than Leica |
| `hilti_2022/exp14/prepared/sensors.mcap` | `/camera/image_rect` | `/alphasense/imu` | `/hesai/pandar` | Dense IMU-frame reference and four surveyed positions |
| `newer_college/stairs/prepared/sensors.mcap` | `/camera/image_rect` | `/alphasense_driver_ros/imu` | `/os_cloud_node/points` | Base-frame laser-map-registered reference |

Presence of streams and a reference file does not establish a validated replay
profile. Verify timestamps and calibration before running a new dataset.
