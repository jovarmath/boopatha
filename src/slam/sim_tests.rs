//! End-to-end synthetic tests: a room with pillars, a known smooth trajectory,
//! a 400 Hz IMU and a spinning 16-ring LiDAR with per-return timestamps.
use super::{
    estimator::{Estimator, Noise, Params},
    m3::*,
};

use super::room::*;
fn run(seconds: f64, params: Params, oracle_map: bool, decimate: usize) -> (Estimator, f64, f64) {
    let g = 9.81;
    let noise = Noise {
        gyro_density: 0.002,
        accel_density: 0.02,
        gyro_walk: 4e-5,
        accel_walk: 4e-4,
        gravity: g,
    };
    let mut est = Estimator::new(params, noise, (I3, [0.; 3]), 0.3);
    let mut seed: u64 = std::env::var("SIM_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(99);
    let mut rnd = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
    };
    if oracle_map {
        let mut world = Vec::new();
        for k in 0..60 {
            let (_, p) = truth(k as f64 * 0.2);
            for az in 0..1440 {
                let a = az as f64 / 1440. * std::f64::consts::TAU;
                for ring in 0..61 {
                    let el = (-30. + ring as f64).to_radians();
                    let d = [el.cos() * a.cos(), el.cos() * a.sin(), el.sin()];
                    if let Some(range) = raycast(p, d) {
                        world.push(add(p, scale(d, range)));
                    }
                }
            }
        }
        est.seed_map(world);
    }
    let imu_dt = 1. / 400.;
    let mut next_imu = 0.;
    let mut sweep = 0;
    while (sweep as f64) * 0.1 < seconds {
        let (s0, s1) = (sweep as f64 * 0.1, (sweep + 1) as f64 * 0.1);
        while next_imu <= s1 {
            let (r, _) = truth(next_imu);
            let (omega, acc) = derivatives(next_imu);
            let f = mtv(&r, sub(acc, [0., 0., -g]));
            let ns = ORIGIN_NS + (next_imu * 1e9).round() as i64;
            let gyro = [
                omega[0] + 0.002 * rnd(),
                omega[1] + 0.002 * rnd(),
                omega[2] + 0.002 * rnd(),
            ];
            let accel = [
                f[0] + 0.02 * rnd(),
                f[1] + 0.02 * rnd(),
                f[2] + 0.02 * rnd(),
            ];
            est.push_imu(ns, gyro, accel);
            next_imu += imu_dt;
        }
        // 360° per sweep, 16 rings.
        let mut raw = Vec::new();
        for az in (0..720).step_by(decimate) {
            let frac = az as f64 / 720.;
            let t = s0 + frac * 0.1;
            let (r, p) = truth(t);
            let a = frac * std::f64::consts::TAU;
            for ring in 0..16 {
                let el = (-15. + 2. * ring as f64).to_radians();
                let d = [el.cos() * a.cos(), el.cos() * a.sin(), el.sin()];
                if let Some(range) = raycast(p, mv(&r, d)) {
                    let range = range + 0.01 * rnd();
                    let x = scale(d, range);
                    raw.push(((frac * 1e8) as u32, x.map(|v| v as f32)));
                }
            }
        }
        est.push_sweep(
            ORIGIN_NS + (s0 * 1e9).round() as i64,
            ORIGIN_NS + (s1 * 1e9).round() as i64,
            &raw,
        );
        if std::env::var_os("SIM_TRACE").is_some()
            && let Some((ns, r, p)) = est.last_pose
        {
            let t = (ns - ORIGIN_NS) as f64 * 1e-9;
            let (rt, pt) = truth(t);
            let level = est.leveling();
            let (r, p) = (mm(&level, &r), mv(&level, p));
            eprintln!(
                "t={t:.1} pos_err={:.4} rot_err={:.3}° corr={} rmse={:.3} it={} cliques={} {:.1}ms",
                norm(sub(p, pt)),
                norm(log(&mtm(&rt, &r))).to_degrees(),
                est.stats.correspondences,
                est.stats.point_rmse_m,
                est.stats.iterations,
                est.cliques(),
                est.stats.elapsed_ms,
            );
        }
        sweep += 1;
    }
    est.finish();
    let level = est.leveling();
    let (mut pos2, mut rot2, mut n) = (0., 0., 0.);
    for &(ns, r, p) in &est.trajectory {
        let t = (ns - ORIGIN_NS) as f64 * 1e-9;
        let (rt, pt) = truth(t);
        let (r, p) = (mm(&level, &r), mv(&level, p));
        pos2 += norm(sub(p, pt)).powi(2);
        rot2 += norm(log(&mtm(&rt, &r))).powi(2);
        n += 1.;
    }
    (est, (pos2 / n).sqrt(), (rot2 / n).sqrt())
}

fn params() -> Params {
    std::env::var("SIM_PARAMS")
        .map(|j| serde_json::from_str(&j).unwrap())
        .unwrap_or_default()
}

/// With a perfect map, the estimator itself (spline, raw IMU, per-return
/// timing, incremental smoothing) must reproduce the trajectory almost exactly.
#[test]
fn recovers_synthetic_trajectory_with_oracle_map() {
    let (est, pos, rot) = run(12., params(), true, 1);
    eprintln!(
        "oracle map: position RMSE {pos:.4} m, rotation RMSE {:.4}°",
        rot.to_degrees()
    );
    assert!(est.trajectory.len() > 200);
    assert!(pos < 0.005, "position RMSE {pos}");
    assert!(
        rot.to_degrees() < 0.05,
        "rotation RMSE {}",
        rot.to_degrees()
    );
}

/// Full SLAM: the map is built from the sparse 16-ring sweeps themselves.
#[test]
fn recovers_synthetic_trajectory_building_its_map() {
    let (est, pos, rot) = run(12., params(), false, 1);
    eprintln!(
        "self-built map: position RMSE {pos:.4} m, rotation RMSE {:.4}°, submaps {}, cliques {}, {:?}",
        rot.to_degrees(),
        est.submaps.len(),
        est.cliques(),
        est.smoother_stats()
    );
    assert!(est.trajectory.len() > 200);
    assert!(pos < 0.15, "position RMSE {pos}");
    assert!(rot.to_degrees() < 1.5, "rotation RMSE {}", rot.to_degrees());
}

/// Loop world: a ring corridor between an outer hall [-35,35]×[-25,25] and an
/// inner block [-20,20]×[-10,10] (floor −1.5 m, ceiling 4 m). Pillars stand
/// only around the start; along the straights both walls are parallel to the
/// path, so translation along it is unobservable to the LiDAR there.
fn ring_raycast(o: V3, d: V3) -> Option<f64> {
    let (lo, hi) = ([-35., -25., -1.5], [35., 25., 4.]);
    let mut best = f64::INFINITY;
    for i in 0..3 {
        if d[i].abs() > 1e-9 {
            let t = if d[i] > 0. {
                (hi[i] - o[i]) / d[i]
            } else {
                (lo[i] - o[i]) / d[i]
            };
            if t > 0. {
                best = best.min(t);
            }
        }
    }
    let boxes = [
        ([0., 0.], [20., 10.]),
        ([24.5, -2.], [0.4, 0.6]),
        ([31., 4.], [0.6, 0.4]),
        ([29., -7.], [0.5, 0.5]),
        ([23.5, 6.], [0.5, 0.8]),
        ([32., -12.], [0.7, 0.4]),
        ([26., 12.], [0.4, 0.4]),
    ];
    // Pillars every 5 m along the south side: only the north straight is
    // degenerate, so the lap does not close by itself.
    let south = (0..9).map(|i| {
        (
            [-20. + 5. * i as f64, -22. + (i % 2) as f64 * 1.5],
            [0.4, 0.4],
        )
    });
    for (c, h) in boxes.into_iter().chain(south) {
        let (blo, bhi) = (
            [c[0] - h[0], c[1] - h[1], -1.5],
            [c[0] + h[0], c[1] + h[1], 4.],
        );
        let (mut t0, mut t1) = (0f64, f64::INFINITY);
        let mut hit = true;
        for i in 0..3 {
            if d[i].abs() < 1e-12 {
                if o[i] < blo[i] || o[i] > bhi[i] {
                    hit = false;
                }
                continue;
            }
            let (a, b) = ((blo[i] - o[i]) / d[i], (bhi[i] - o[i]) / d[i]);
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        }
        if hit && t0 <= t1 && t0 > 0.1 {
            best = best.min(t0);
        }
    }
    best.is_finite().then_some(best)
}

/// The ring trajectory in the estimator's frame (the start pose).
fn ring_truth(t: f64) -> (M3, V3) {
    let (r0, p0) = ring_world(0.);
    let (r, p) = ring_world(t);
    (mtm(&r0, &r), mtv(&r0, sub(p, p0)))
}

/// Counter-clockwise lap of the ring (80 s per lap at full speed), starting
/// still at (27.5, 0) for 1.5 s; heading follows the velocity.
fn ring_world(t: f64) -> (M3, V3) {
    let s = ((t - 1.5) / 3.).clamp(0., 1.);
    let g = if t < 4.5 {
        3. * (s.powi(3) - 0.5 * s.powi(4))
    } else {
        1.5 + (t - 4.5)
    };
    let w = std::f64::consts::TAU / 80.;
    let u = w * g;
    let k: f64 = 2.;
    let n = k.tanh();
    let p = [
        27.5 * (k * u.cos()).tanh() / n,
        17.5 * (k * u.sin()).tanh() / n,
        0.1 * (0.7 * u).sin(),
    ];
    // Heading of the path tangent (well defined for u ≥ 0).
    let sech2 = |x: f64| 1. / x.cosh().powi(2);
    let dx = -27.5 * k * sech2(k * u.cos()) * u.sin() / n;
    let dy = 17.5 * k * sech2(k * u.sin()) * u.cos() / n;
    let yaw = dy.atan2(dx);
    (exp([0., 0., yaw]), p)
}

/// Run the ring with an IMU whose accelerometer bias drifts faster than the
/// estimator's bias model allows (so the odometry drifts along the
/// straights); returns the position RMSE, the final position error and the
/// estimator.
fn run_ring(seconds: f64, params: Params) -> (Estimator, f64, f64) {
    let g = 9.81;
    let noise = Noise {
        gyro_density: 0.002,
        accel_density: 0.02,
        gyro_walk: 4e-5,
        accel_walk: std::env::var("SIM_AWALK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4e-4),
        gravity: g,
    };
    let mut est = Estimator::new(params, noise, (I3, [0.; 3]), 0.3);
    let mut seed: u64 = 7;
    let mut rnd = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
    };
    let deriv = |t: f64| {
        let h = 1e-4;
        let (ra, pa) = ring_truth(t - h);
        let (rb, pb) = ring_truth(t + h);
        let (_, p) = ring_truth(t);
        (
            scale(log(&mtm(&ra, &rb)), 0.5 / h),
            scale(add(sub(pb, scale(p, 2.)), pa), 1. / (h * h)),
        )
    };
    let tau = std::f64::consts::TAU;
    let bias = |t: f64| {
        [
            0.03 * (tau * t / 37.).sin(),
            0.03 * (tau * t / 53.).cos(),
            0.01 * (tau * t / 29.).sin(),
        ]
    };
    let (mut next_imu, mut sweep) = (0., 0);
    while (sweep as f64) * 0.1 < seconds {
        let (s0, s1) = (sweep as f64 * 0.1, (sweep + 1) as f64 * 0.1);
        while next_imu <= s1 {
            let (r, _) = ring_truth(next_imu);
            let (omega, acc) = deriv(next_imu);
            let f = add(mtv(&r, sub(acc, [0., 0., -g])), bias(next_imu));
            let gyro = [
                omega[0] + 0.002 * rnd(),
                omega[1] + 0.002 * rnd(),
                omega[2] + 0.002 * rnd(),
            ];
            let accel = [
                f[0] + 0.02 * rnd(),
                f[1] + 0.02 * rnd(),
                f[2] + 0.02 * rnd(),
            ];
            est.push_imu(ORIGIN_NS + (next_imu * 1e9).round() as i64, gyro, accel);
            next_imu += 1. / 400.;
        }
        let mut raw = Vec::new();
        for az in (0..720).step_by(2) {
            let frac = az as f64 / 720.;
            let t = s0 + frac * 0.1;
            let (r, p) = ring_world(t);
            let a = frac * tau;
            for ring in 0..16 {
                let el = (-15. + 2. * ring as f64).to_radians();
                let d = [el.cos() * a.cos(), el.cos() * a.sin(), el.sin()];
                if let Some(range) = ring_raycast(p, mv(&r, d)) {
                    let x = scale(d, range + 0.01 * rnd());
                    raw.push(((frac * 1e8) as u32, x.map(|v| v as f32)));
                }
            }
        }
        est.push_sweep(
            ORIGIN_NS + (s0 * 1e9).round() as i64,
            ORIGIN_NS + (s1 * 1e9).round() as i64,
            &raw,
        );
        if std::env::var_os("SIM_TRACE").is_some()
            && sweep % 20 == 0
            && let Some((ns, r, p)) = est.last_pose
        {
            let t = (ns - ORIGIN_NS) as f64 * 1e-9;
            let (rt, pt) = ring_truth(t);
            eprintln!(
                "t={t:.1} pos_err={:.3} rot_err={:.2}° corr={} cliques={} submaps={} tracked={} {:.1}ms",
                norm(sub(p, pt)),
                norm(log(&mtm(&rt, &r))).to_degrees(),
                est.stats.correspondences,
                est.cliques(),
                est.submaps.len(),
                est.stats.tracked_submaps,
                est.stats.elapsed_ms,
            );
        }
        sweep += 1;
    }
    est.finish();
    let level = est.leveling();
    let (mut pos2, mut n, mut last) = (0., 0., 0.);
    for &(ns, _, p) in &est.trajectory {
        let t = (ns - ORIGIN_NS) as f64 * 1e-9;
        let e = norm(sub(mv(&level, p), ring_truth(t).1));
        pos2 += e * e;
        n += 1.;
        last = e;
    }
    (est, (pos2 / n).sqrt(), last)
}

/// Revisiting the start after a lap of the ring: the drift accumulated along
/// the degenerate straights must be removed by the loop closure, which acts
/// on trajectory and map together.
#[test]
fn loop_closure_removes_drift_around_a_ring() {
    // The north straight gives the LiDAR no along-track information, and the
    // ring is symmetric, so place recognition proposes aliased matches
    // (opposite heading) that the rotation gate must reject, and a match
    // may slide along a straight. The loop factor carries the
    // registration's information, so a slid match corrects only the
    // directions the geometry observed.
    let params = || Params {
        max_range_m: 12.,
        tracking_radius_m: 25.,
        // The injected bias drifts ~10 % of the distance travelled, far
        // beyond a real LiDAR–inertial front end: widen the loop search
        // accordingly.
        loop_drift: 0.1,
        ..self::params()
    };
    let (open, open_rmse, open_last) = run_ring(
        92.,
        Params {
            loop_radius_m: 0.,
            loop_drift: 0.,
            place_max_distance: 0.,
            ..params()
        },
    );
    let (closed, rmse, last) = run_ring(92., params());
    eprintln!(
        "ring: without loop closure RMSE {open_rmse:.3} m (final {open_last:.3} m, {} loops); with: RMSE {rmse:.3} m (final {last:.3} m, {} loops of {} attempts), submaps {}, cliques {}, {:?}",
        open.stats.loops,
        closed.stats.loops,
        closed.stats.loop_attempts,
        closed.submaps.len(),
        closed.cliques(),
        closed.smoother_stats()
    );
    eprintln!("ring loop residuals (m, °): {:?}", closed.loop_residuals());
    for lc in &closed.graph.loops {
        let (ta, tb) = (closed.submaps[lc.a].t, closed.submaps[lc.b].t);
        let (ra, pa) = ring_truth(ta);
        let (rb, pb) = ring_truth(tb);
        let z_true = (mtm(&ra, &rb), mtv(&ra, sub(pb, pa)));
        let e = (mtm(&z_true.0, &lc.z.0), sub(lc.z.1, z_true.1));
        eprintln!(
            "loop {}↔{} (t {ta:.1}, {tb:.1}): measurement error {:.2} m / {:.2}°",
            lc.a,
            lc.b,
            norm(e.1),
            norm(log(&e.0)).to_degrees()
        );
    }
    assert_eq!(open.stats.loops, 0);
    assert!(closed.stats.loops >= 1, "no loop closure");
    assert!(open_rmse > 0.3, "the ring did not drift ({open_rmse} m)");
    // Whether the loop that is found is exact or slid along the degenerate
    // straight varies across runs (hash ordering and parallel reductions);
    // either way it cuts the drift substantially.
    assert!(
        rmse < 0.6 * open_rmse,
        "RMSE {rmse} vs {open_rmse} without loops"
    );
    assert!(
        last < 0.75 * open_last,
        "final error {last} m vs {open_last} m without loops"
    );
}
