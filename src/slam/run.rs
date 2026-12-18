//! Replay driver: decoding, pacing, the SLAM estimator, trajectory/map
//! output and optional offline accuracy evaluation.
use super::{
    estimator::{Estimator, Noise},
    factors::{Pose, act},
    m3::*,
};
use crate::{
    Args, Result, STOP,
    io::{
        config::Config,
        evaluation,
        input::{self, Measurement},
        view::Viewer,
    },
};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::atomic::Ordering,
    time::Instant,
};

pub const REVISION: &str = "submap-isam2-lidar-inertial-slam-1";

/// Profile IMU noise model.
pub fn imu_noise(config: &Config) -> Noise {
    Noise {
        gyro_density: config.imu.gyro_noise_density,
        accel_density: config.imu.accel_noise_density,
        gyro_walk: config.imu.gyro_bias_random_walk,
        accel_walk: config.imu.accel_bias_random_walk,
        gravity: config.imu.gravity_m_s2,
    }
}

/// LiDAR-to-body extrinsic from the profile (body←LiDAR, as the estimator wants).
pub fn lidar_extrinsic(config: &Config) -> Pose {
    let lidar = &config.lidar.body_to_lidar;
    let r = quat_to_matrix([lidar[6], lidar[3], lidar[4], lidar[5]]);
    (tr(&r), scale(mtv(&r, [lidar[0], lidar[1], lidar[2]]), -1.))
}

pub fn public_path(path: &Path) -> &Path {
    path.strip_prefix(env!("CARGO_MANIFEST_DIR"))
        .unwrap_or_else(|_| {
            if path.is_absolute() {
                path.file_name()
                    .map(Path::new)
                    .unwrap_or(Path::new("external"))
            } else {
                path
            }
        })
}

fn resolve(root: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        root.join(path)
    }
}

pub fn run(args: Args) -> Result<PathBuf> {
    if !args.max_duration_s.is_finite() || args.max_duration_s < 0. {
        return Err("duration must be finite and nonnegative".into());
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut config = Config::load(&resolve(root, &args.profile_path()))?;
    if args.no_loops {
        config.slam.enable_loops = false;
    }
    if !args.replay_speed.is_finite() || args.replay_speed <= 0. {
        return Err("replay speed must be finite and positive".into());
    }
    if args
        .reference_prefix_s
        .is_some_and(|x| !x.is_finite() || x <= 0.)
    {
        return Err("reference prefix must be finite and positive".into());
    }
    if let Some(bag) = args.bag.clone() {
        config.bag = bag;
    }
    let input_path = resolve(root, &config.bag);
    if config.bag == Path::new("data/demo/room.mcap") && !input_path.exists() {
        return Err("Generate the demo first with cargo run --locked --release --bin demo".into());
    }
    let bag = input_path.canonicalize()?;
    let output = args.output.clone().unwrap_or_else(|| {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis();
        root.join(format!("slam-output/slam-{now}-{}", std::process::id()))
    });
    if output.exists() && fs::read_dir(&output)?.next().is_some() {
        return Err("choose an empty SLAM output directory".into());
    }
    fs::create_dir_all(&output)?;
    let output = output.canonicalize()?;
    fs::write(
        output.join("profile.json"),
        serde_json::to_vec_pretty(&config)?,
    )?;
    fs::write(
        output.join("run_manifest.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "engine": "rust-lidar-inertial-slam",
            "algorithm_revision": REVISION,
            "source_fingerprint": env!("BOOPATHA_SOURCE_FINGERPRINT"),
            "version": env!("CARGO_PKG_VERSION"),
            "sensors": ["imu", "lidar"],
            "recording": public_path(&bag),
            "max_duration_s": args.max_duration_s,
            "estimator": "bounded front end (iSAM2 over a motion-adaptive cumulative cubic B-spline, IMU biases, gravity and live submap anchors; raw IMU with vibration-aware weighting, per-return point-to-plane; Schur-complement marginalization) and a submap pose-graph back end (odometry, IMU tilt, ICP-verified loop closures with consensus rejection); completed submaps paged to memory-mapped files",
            "reference_used_for_estimation": false,
        }))?,
    )?;
    let mut est = Estimator::new(
        config.slam.clone(),
        imu_noise(&config),
        lidar_extrinsic(&config),
        config.lidar.min_range_m,
    );
    est.page_submaps_to(&output.join("submaps"))?;
    let mut metrics = BufWriter::new(File::create(output.join("estimator_metrics.csv"))?);
    writeln!(
        metrics,
        "timestamp_ns,epoch_ms,correspondences,point_rmse_m,iterations,knot_spacing_s,submaps,tracked_submaps,loop_closures,x,y,z,gyro_bias_x,gyro_bias_y,gyro_bias_z,accel_bias_x,accel_bias_y,accel_bias_z"
    )?;
    // Non-headless runs record the whole visualization to visual_output.rrd
    // in the output directory, plus a live viewer when one is available.
    let viewer = Viewer::spawn(args.headless, Some(output.join("visual_output.rrd")))?;
    let visualize = viewer.enabled();
    let live = viewer.live();
    let (mut next_snapshot, mut next_map) = (0., 0.);
    let started = Instant::now();
    let mut first = None;
    let mut next_report = 5.;
    let mut lidar_ms = 0.;
    let mut latency = Vec::new();
    eprintln!(
        "LiDAR–inertial SLAM ({}). Output: {}",
        public_path(&bag).display(),
        public_path(&output).display()
    );
    let outcome = input::visit(&bag, &config, |m| {
        if STOP.load(Ordering::SeqCst) {
            return Ok(false);
        }
        let stamp = m.available_at();
        let origin = *first.get_or_insert(stamp);
        let elapsed = stamp.saturating_sub(origin) as f64 * 1e-9;
        if args.max_duration_s > 0. && elapsed > args.max_duration_s {
            return Ok(false);
        }
        // With a live viewer, replay is paced to (a multiple of) source time.
        if live {
            loop {
                if STOP.load(Ordering::SeqCst) {
                    return Ok(false);
                }
                let delay = elapsed / args.replay_speed - started.elapsed().as_secs_f64();
                if delay > 0. {
                    std::thread::sleep(std::time::Duration::from_secs_f64(delay.min(0.25)));
                } else {
                    break;
                }
            }
        }
        match m {
            Measurement::Imu(s) => est.push_imu(s.stamp, s.gyro, s.accel),
            Measurement::Lidar(scan) => {
                let raw: Vec<(u32, [f32; 3])> =
                    scan.points.iter().map(|p| (p.offset_ns, p.xyz)).collect();
                let sweep_start = Instant::now();
                if est.push_sweep(scan.start, scan.end, &raw) {
                    latency.push(sweep_start.elapsed().as_secs_f64() * 1000.);
                    let s = est.stats;
                    lidar_ms += s.elapsed_ms;
                    let (ns, _, p) = est.last_pose.unwrap();
                    let b = est.biases().unwrap();
                    writeln!(
                        metrics,
                        "{ns},{:.3},{},{:.4},{},{:.4},{},{},{},{:.4},{:.4},{:.4},{:.6},{:.6},{:.6},{:.5},{:.5},{:.5}",
                        s.elapsed_ms,
                        s.correspondences,
                        s.point_rmse_m,
                        s.iterations,
                        s.knot_spacing_s,
                        s.submaps,
                        s.tracked_submaps,
                        s.loops,
                        p[0],
                        p[1],
                        p[2],
                        b[0],
                        b[1],
                        b[2],
                        b[3],
                        b[4],
                        b[5]
                    )?;
                    if visualize && elapsed >= next_snapshot {
                        let with_map = elapsed >= next_map;
                        if viewer.snapshot(snapshot(&est, with_map), origin, stamp) {
                            next_snapshot = elapsed + 0.5;
                            if with_map {
                                next_map = elapsed + 5.;
                            }
                        }
                    }
                }
            }
        }
        if elapsed >= next_report {
            let wall = started.elapsed().as_secs_f64();
            if std::env::var_os("SLAM_MEM").is_some() {
                eprintln!("{}", est.memory_breakdown());
            }
            let s = est.stats;
            eprintln!(
                "SLAM t={elapsed:.1}s wall={wall:.1}s ({:.1}x) sweeps={} corr={} rmse={:.3}m it={} submaps={} tracked={} loops={}/{} cliques={} live={} marginal={} {:.1}ms/sweep",
                elapsed / wall.max(1e-9),
                s.sweeps,
                s.correspondences,
                s.point_rmse_m,
                s.iterations,
                s.submaps,
                s.tracked_submaps,
                s.loops,
                s.loop_attempts,
                est.cliques(),
                est.live_anchors(),
                est.marginal_dim(),
                lidar_ms / s.sweeps.max(1) as f64,
            );
            if std::env::var_os("SLAM_PROFILE").is_some() {
                let p = &s.profile;
                let sm = est.smoother_stats();
                eprintln!(
                    "  profile ms total: warm {:.0} assoc {:.0} update {:.0} cost {:.0} collapse {:.0} insert {:.0} loop {:.0} settle {:.0} tracking {:.0} | {:?} relin {} mem {:.0} MB",
                    p.warm_ms,
                    p.assoc_ms,
                    p.update_ms,
                    p.cost_ms,
                    p.collapse_ms,
                    p.insert_ms,
                    p.loop_ms,
                    p.settle_ms,
                    p.tracking_ms,
                    sm,
                    s.relinearized,
                    est.smoother_memory_bytes() as f64 / 1e6,
                );
            }
            metrics.flush()?;
            next_report = elapsed + 5.;
        }
        Ok(true)
    });
    metrics.flush()?;
    if latency.is_empty() {
        outcome?;
        return Err(
            "no usable sweeps before input ended. Check sensor topics, timing and duration".into(),
        );
    }
    // The online trajectory: each pose as it left the active window, before
    // later loop closures and smoothing moved it.
    let online = est.trajectory.clone();
    let finish = Instant::now();
    est.finish();
    let finish_s = finish.elapsed().as_secs_f64();
    let wall = started.elapsed().as_secs_f64();
    // Trajectories (TUM: t x y z qx qy qz qw), leveled by the final gravity
    // estimate.
    let level = est.leveling();
    for (name, poses) in [
        ("trajectory.tum", &est.trajectory),
        ("trajectory_online.tum", &online),
    ] {
        write_tum(&output.join(name), poses, &level)?;
    }
    let map_points = write_ply(
        &output.join("map.ply"),
        &est.map_submaps(),
        config.slam.export_voxel_m,
        &level,
    )?;
    est.drop_spill();
    let residuals = est.loop_residuals();
    let loops: Vec<serde_json::Value> = est
        .loop_closures()
        .iter()
        .zip(&residuals)
        .map(|(&(a, b, active), &(m, deg))| {
            serde_json::json!({"submaps": [a, b], "kept": active, "residual_m": m, "residual_deg": deg})
        })
        .collect();
    let segments: Vec<[[f64; 3]; 2]> = est
        .loop_edges()
        .iter()
        .map(|(a, b)| [mv(&level, *a), mv(&level, *b)])
        .collect();
    fs::write(
        output.join("loops.json"),
        serde_json::to_vec_pretty(&serde_json::json!({"loops": loops, "segments": segments}))?,
    )?;
    let s = est.stats;
    let n = s.sweeps.max(1) as f64;
    let p = s.profile;
    let isam = est.smoother_stats();
    latency.sort_unstable_by(f64::total_cmp);
    let percentile = |p: usize| {
        latency
            .get((latency.len() * p).div_ceil(100).saturating_sub(1))
            .copied()
    };
    let summary = serde_json::json!({
        "algorithm_revision": REVISION,
        "sweeps": s.sweeps,
        "trajectory_samples": est.trajectory.len(),
        "wall_s": wall,
        "finish_s": finish_s,
        "mean_ms_per_sweep": lidar_ms / n,
        "loops_enabled": config.slam.enable_loops,
        "push_sweep_ms": {"samples": latency.len(), "p50": percentile(50), "p95": percentile(95), "p99": percentile(99), "max": latency.last()},
        "profile_ms_per_sweep": {
            "warm_start": p.warm_ms / n, "associate": p.assoc_ms / n,
            "update": p.update_ms / n, "cost": p.cost_ms / n,
            "finalize": p.finalize_ms / n, "collapse": p.collapse_ms / n,
            "insert": p.insert_ms / n, "loop_detection": p.loop_ms / n,
            "loop_target": p.loop_target_ms / n, "loop_search": p.loop_search_ms / n,
            "settle": p.settle_ms / n, "tracking": p.tracking_ms / n,
            "marginalize": p.marginalize_ms / n,
            "line_search_trials": p.lm_trials as f64 / n,
        },
        "smoother": {
            "cliques": est.cliques(),
            "updates": isam.updates,
            "cliques_reeliminated_per_update": isam.reeliminated as f64 / isam.updates.max(1) as f64,
            "largest_update": isam.largest_update,
            "relinearizations_outside_window": s.relinearized,
            "memory_mb": est.smoother_memory_bytes() as f64 / 1e6,
        },
        "submaps": s.submaps,
        "tracking_rebuilds": s.tracking_rebuilds,
        "loop_attempts": s.loop_attempts,
        "loops_rejected_inconsistent": s.loop_rejected_inconsistent,
        "loops_outvoted": s.loop_outvoted,
        "loops_by_place_recognition": s.loop_by_place,
        "marginalized_groups": s.marginalized,
        "graph_optimizations": est.graph.optimizations,
        "loop_closures": s.loops,
        "map_points": map_points,
        "gravity_leveling": matrix_to_quat(&level),
        "outcome": outcome.as_ref().map(|_| "ok".to_string()).unwrap_or_else(|e| e.to_string()),
    });
    fs::write(
        output.join("slam_summary.json"),
        serde_json::to_vec_pretty(&summary)?,
    )?;
    eprintln!(
        "{} sweeps, {:.1} ms/sweep, {} submaps, {} loop closures of {} attempts; finish {finish_s:.1} s",
        s.sweeps,
        lidar_ms / n,
        s.submaps,
        s.loops,
        s.loop_attempts
    );
    // `--reference` wins; otherwise the profile's own `reference` is used.
    let reference = args
        .reference
        .clone()
        .or_else(|| config.reference.as_ref().map(|r| resolve(root, r)));
    if let Some(reference) = &reference {
        eprintln!("Accuracy reference: {}", public_path(&reference).display());
        let mut result = serde_json::json!({});
        for (name, poses) in [("smoothed", &est.trajectory), ("online", &online)] {
            let poses: Vec<(i64, [f64; 3])> = poses
                .iter()
                .map(|&(ns, _, p)| (ns, mv(&level, p)))
                .collect();
            let duration = poses
                .last()
                .map_or(0., |l| (l.0 - poses[0].0) as f64 * 1e-9);
            let prefix = args.reference_prefix_s.unwrap_or(duration / 3.);
            result[name] = match evaluation::evaluate_with(
                &poses,
                reference,
                prefix,
                config.reference_frame_in_body,
            ) {
                Ok(r) => r,
                Err(e) => serde_json::json!({"error": e.to_string()}),
            };
        }
        eprintln!("Accuracy: {}", serde_json::to_string(&result)?);
        fs::write(
            output.join("accuracy.json"),
            serde_json::to_vec_pretty(&result)?,
        )?;
    }
    if visualize {
        viewer.final_output(&output, first.unwrap_or(0));
    }
    viewer.finish();
    println!(
        "Saved SLAM to {} ({} sweeps, {:.1} s wall)",
        public_path(&output).display(),
        s.sweeps,
        wall
    );
    outcome?;
    Ok(output)
}

fn write_tum(path: &Path, poses: &[(i64, M3, V3)], level: &M3) -> Result<()> {
    let mut tum = BufWriter::new(File::create(path)?);
    for &(ns, r, p) in poses {
        let (r, p) = (mm(level, &r), mv(level, p));
        let q = matrix_to_quat(&r);
        writeln!(
            tum,
            "{}.{:09} {:.6} {:.6} {:.6} {:.9} {:.9} {:.9} {:.9}",
            ns.div_euclid(1_000_000_000),
            ns.rem_euclid(1_000_000_000),
            p[0],
            p[1],
            p[2],
            q[1],
            q[2],
            q[3],
            q[0]
        )?;
    }
    tum.flush()?;
    Ok(())
}

/// Live viewer state, leveled by the current gravity estimate.
fn snapshot(est: &Estimator, with_map: bool) -> serde_json::Value {
    let level = est.leveling();
    let f = |p: &V3| mv(&level, *p).map(|v| v as f32);
    let mut state = serde_json::json!({});
    if let Some((ns, r, p)) = est.last_pose {
        let q = matrix_to_quat(&mm(&level, &r));
        let p = mv(&level, p);
        state["pose"] =
            serde_json::json!([ns as f64 * 1e-9, p[0], p[1], p[2], q[1], q[2], q[3], q[0]]);
    }
    let step = (est.trajectory.len() / 4000).max(1);
    let path: Vec<[f32; 3]> = est
        .trajectory
        .iter()
        .step_by(step)
        .map(|(_, _, p)| f(p))
        .collect();
    state["trajectory"] = serde_json::json!(path);
    state["scan"] = serde_json::json!(est.last_scan.iter().map(f).collect::<Vec<_>>());
    let anchors: Vec<[f32; 3]> = (0..est.submaps.len())
        .map(|s| f(&est.anchor(s).1))
        .collect();
    state["submaps"] = serde_json::json!(anchors);
    let loops: Vec<[[f32; 3]; 2]> = est.loop_edges().iter().map(|(a, b)| [f(a), f(b)]).collect();
    state["loops"] = serde_json::json!(loops);
    if with_map {
        let step = (est.tracking_len() / 150_000).max(1);
        let map: Vec<[f32; 3]> = est.tracking_points().step_by(step).map(f).collect();
        state["map"] = serde_json::json!(map);
        state["clear_map"] = serde_json::json!(true);
    }
    let s = est.stats;
    state["correspondences"] = serde_json::json!(s.correspondences);
    state["point_rmse_m"] = serde_json::json!(s.point_rmse_m);
    state["submaps_count"] = serde_json::json!(s.submaps);
    state["tracked_submaps"] = serde_json::json!(s.tracked_submaps);
    state["loop_closures"] = serde_json::json!(s.loops);
    state
}

/// Binary PLY (x, y, z float; height-colored rgb), leveled: the submaps'
/// points at their anchors, one per `voxel`. Written tile by tile so memory
/// stays bounded by `TILE_BUDGET` points however large the map is. Returns
/// the number of points written.
fn write_ply(path: &Path, submaps: &[(Pose, &[[f32; 3]])], voxel: f64, level: &M3) -> Result<u64> {
    use crate::io::spatial::CellSet;
    use std::collections::{BTreeMap, HashSet};
    use std::io::{Seek, SeekFrom};
    const TILE_M: f64 = 32.;
    const TILE_BUDGET: u64 = 2_000_000;
    let tile = |w: V3| {
        [
            (w[0] / TILE_M).floor() as i64,
            (w[1] / TILE_M).floor() as i64,
        ]
    };
    let world = |pose: &Pose, q: &[f32; 3]| mv(level, act(pose, q.map(f64::from)));
    // Pass 1: points per tile, a height histogram for the colors, and each
    // submap's tile bounds.
    let mut counts: BTreeMap<[i64; 2], u64> = BTreeMap::new();
    let mut heights: BTreeMap<i64, u64> = BTreeMap::new();
    let mut bounds = Vec::with_capacity(submaps.len());
    for (pose, points) in submaps {
        let mut b = [i64::MAX, i64::MAX, i64::MIN, i64::MIN];
        for q in *points {
            let w = world(pose, q);
            let k = tile(w);
            *counts.entry(k).or_default() += 1;
            *heights.entry((w[2] / 0.1).floor() as i64).or_default() += 1;
            b = [
                b[0].min(k[0]),
                b[1].min(k[1]),
                b[2].max(k[0]),
                b[3].max(k[1]),
            ];
        }
        bounds.push(b);
    }
    let total: u64 = heights.values().sum();
    let quantile = |f: f64| -> f32 {
        let target = (f * total as f64) as u64;
        let mut seen = 0;
        for (&h, &n) in &heights {
            seen += n;
            if seen > target {
                return (h as f64 * 0.1) as f32;
            }
        }
        0.
    };
    let (lo, hi) = if total == 0 {
        (0., 1.)
    } else {
        (quantile(0.02), quantile(0.98))
    };
    let mut out = BufWriter::new(File::create(path)?);
    // The vertex count is patched in at the end (fixed-width, zero-padded).
    let head = "ply\nformat binary_little_endian 1.0\nelement vertex ";
    write!(
        out,
        "{head}{:012}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n",
        0
    )?;
    let mut written = 0u64;
    // Pass 2: batches of whole tiles (a voxel never straddles tiles).
    let tiles: Vec<([i64; 2], u64)> = counts.into_iter().collect();
    let mut start = 0;
    while start < tiles.len() {
        let mut end = start;
        let mut n = 0;
        while end < tiles.len() && (end == start || n + tiles[end].1 <= TILE_BUDGET) {
            n += tiles[end].1;
            end += 1;
        }
        let batch: HashSet<[i64; 2]> = tiles[start..end].iter().map(|t| t.0).collect();
        let (x0, x1) = (tiles[start].0[0], tiles[end - 1].0[0]);
        let mut seen = CellSet::default();
        for ((pose, points), b) in submaps.iter().zip(&bounds) {
            if b[2] < x0 || b[0] > x1 {
                continue;
            }
            for q in *points {
                let w = world(pose, q);
                if !batch.contains(&tile(w)) || !seen.insert(w.map(|v| (v / voxel).floor() as i64))
                {
                    continue;
                }
                let p = w.map(|v| v as f32);
                for v in p {
                    out.write_all(&v.to_le_bytes())?;
                }
                let u = ((p[2] - lo) / (hi - lo).max(1e-3)).clamp(0., 1.);
                // Blue (low) → green → red (high).
                let rgb = [
                    (255. * (2. * u - 1.).clamp(0., 1.)) as u8,
                    (255. * (1. - (2. * u - 1.).abs())) as u8,
                    (255. * (1. - 2. * u).clamp(0., 1.)) as u8,
                ];
                out.write_all(&rgb)?;
                written += 1;
            }
        }
        start = end;
    }
    let mut file = out.into_inner().map_err(|e| e.into_error())?;
    file.seek(SeekFrom::Start(head.len() as u64))?;
    write!(file, "{written:012}")?;
    Ok(written)
}

/// Unit quaternion `[w, x, y, z]` to rotation matrix.
fn quat_to_matrix(q: [f64; 4]) -> M3 {
    let n = (q.iter().map(|v| v * v).sum::<f64>()).sqrt();
    let [w, x, y, z] = q.map(|v| v / n);
    [
        [
            1. - 2. * (y * y + z * z),
            2. * (x * y - w * z),
            2. * (x * z + w * y),
        ],
        [
            2. * (x * y + w * z),
            1. - 2. * (x * x + z * z),
            2. * (y * z - w * x),
        ],
        [
            2. * (x * z - w * y),
            2. * (y * z + w * x),
            1. - 2. * (x * x + y * y),
        ],
    ]
}

/// Rotation matrix to unit quaternion `[w, x, y, z]`.
fn matrix_to_quat(r: &M3) -> [f64; 4] {
    let tr = r[0][0] + r[1][1] + r[2][2];
    let q = if tr > 0. {
        let s = (tr + 1.).sqrt() * 2.;
        [
            0.25 * s,
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
        ]
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = (1. + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.;
        [
            (r[2][1] - r[1][2]) / s,
            0.25 * s,
            (r[0][1] + r[1][0]) / s,
            (r[0][2] + r[2][0]) / s,
        ]
    } else if r[1][1] > r[2][2] {
        let s = (1. + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.;
        [
            (r[0][2] - r[2][0]) / s,
            (r[0][1] + r[1][0]) / s,
            0.25 * s,
            (r[1][2] + r[2][1]) / s,
        ]
    } else {
        let s = (1. + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.;
        [
            (r[1][0] - r[0][1]) / s,
            (r[0][2] + r[2][0]) / s,
            (r[1][2] + r[2][1]) / s,
            0.25 * s,
        ]
    };
    let n = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    q.map(|v| v / n)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quaternion_round_trip() {
        for phi in [
            [0.1, -0.4, 2.9],
            [3.0, 0.1, 0.0],
            [0., 0., 0.],
            [-1.2, 2.2, 0.4],
        ] {
            let r = exp(phi);
            let back = quat_to_matrix(matrix_to_quat(&r));
            assert!(norm(log(&mtm(&r, &back))) < 1e-9);
        }
    }
}
