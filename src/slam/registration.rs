//! Point-to-plane ICP for loop-closure verification. The relative pose it
//! returns becomes a factor between two submap anchors in the same
//! incremental smoother that holds the trajectory, so a verified loop
//! corrects trajectory, map and tracking together.
use super::{
    factors::{Pose, act},
    m3::*,
    map::PointMap,
};
use crate::io::math::eigen3;
use rayon::prelude::*;

/// Result of a registration: the refined pose, the fraction of source
/// points with a plane within the final gate, their RMS residual and how
/// well the translation is constrained (smallest over largest eigenvalue of
/// its information; near zero in a corridor).
#[derive(Clone, Copy, Debug)]
pub struct Fit {
    pub pose: Pose,
    pub inliers: f64,
    pub rmse: f64,
    pub conditioning: f64,
    /// Gauss–Newton information of the final iteration (unit point noise,
    /// right rotation perturbation, translation in the target frame).
    pub information: [[f64; 6]; 6],
}

/// A registration target: a coarse point map for the first stage radius
/// (hash cell equal to the radius, resolution an eighth of it), so a coarse
/// query scans a few hundred points instead of the full-resolution map, and
/// one full-resolution map shared by the finer radii (its neighbour search
/// is exact for any radius up to its cell, and skips cells beyond the
/// radius).
pub struct Target {
    /// Stage radius and the index of its map.
    levels: Vec<(f64, usize)>,
    maps: Vec<PointMap>,
}

impl Target {
    /// `radii` decreasing (m).
    pub fn new(points: &[V3], radii: &[f64]) -> Self {
        let mut maps = Vec::new();
        let mut levels = Vec::new();
        for (i, &r) in radii.iter().enumerate() {
            if i <= 1 {
                let res = if i == 0 { r / 8. } else { 0.1 };
                let mut map = PointMap::new(r, res.max(0.1));
                map.insert(points.iter().copied());
                maps.push(map);
            }
            levels.push((r, maps.len() - 1));
        }
        Self { levels, maps }
    }
}

/// Coarse-to-fine point-to-plane ICP of `source` (frame S) against `target`
/// (frame T) from the initial guess `T_ts`. Each stage gates residuals and
/// neighbour searches at the radius of one target level. Returns `None`
/// when the overlap is too small.
pub fn icp(target: &Target, source: &[V3], init: Pose, iterations: usize) -> Option<Fit> {
    icp_levels(target, target.levels.len(), source, init, iterations)
}

/// [`icp`] through the first `stages` levels only.
fn icp_levels(
    target: &Target,
    stages: usize,
    source: &[V3],
    init: Pose,
    iterations: usize,
) -> Option<Fit> {
    let mut pose = init;
    let mut fit = None;
    for &(radius, m) in &target.levels[..stages] {
        let map = &target.maps[m];
        for _ in 0..iterations {
            let (mut h, mut b) = ([[0.; 6]; 6], [0.; 6]);
            let (mut n, mut sq) = (0usize, 0.);
            for &x in source {
                let w = act(&pose, x);
                let Some(pl) = map.plane(w, radius, 0.1_f64.max(0.1 * radius)) else {
                    continue;
                };
                let r = dot(pl.normal, sub(w, pl.center));
                if r.abs() > radius {
                    continue;
                }
                // Right perturbation: ∂/∂θ = (x × Rᵀn)ᵀ, ∂/∂t = nᵀ.
                let rn = mtv(&pose.0, pl.normal);
                let jth = cross(x, rn);
                let j = [
                    jth[0],
                    jth[1],
                    jth[2],
                    pl.normal[0],
                    pl.normal[1],
                    pl.normal[2],
                ];
                let scale = 0.25 * radius;
                let wgt = 1. / (1. + (r / scale).powi(2));
                for p in 0..6 {
                    b[p] -= wgt * j[p] * r;
                    for q in 0..6 {
                        h[p][q] += wgt * j[p] * j[q];
                    }
                }
                n += 1;
                sq += r * r;
            }
            if n < 30 {
                return None;
            }
            let ht: [[f64; 3]; 3] =
                std::array::from_fn(|i| std::array::from_fn(|j| h[3 + i][3 + j]));
            let (e, _) = eigen3(ht);
            fit = Some(Fit {
                pose,
                inliers: n as f64 / source.len() as f64,
                rmse: (sq / n as f64).sqrt(),
                conditioning: e[0].max(0.) / e[2].max(1e-12),
                information: h,
            });
            // Light damping keeps degenerate directions (corridors) at zero
            // step instead of failing; the conditioning reports them.
            let trace = (0..6).map(|i| h[i][i]).sum::<f64>();
            for i in 0..6 {
                h[i][i] += 1e-6 * trace + 1e-12;
            }
            let inv = invert6(&h)?;
            let dx: [f64; 6] = std::array::from_fn(|p| (0..6).map(|q| inv[p][q] * b[q]).sum());
            pose.0 = retract(&pose.0, [dx[0], dx[1], dx[2]]);
            pose.1 = add(pose.1, [dx[3], dx[4], dx[5]]);
            if dx.iter().map(|v| v.abs()).fold(0., f64::max) < 1e-5 {
                break;
            }
        }
    }
    fit.map(|f| Fit { pose, ..f })
}

/// Distinct coarse hypotheses refined through all levels.
const MAX_REFINED: usize = 4;

/// A registration found from several starting points.
#[derive(Clone, Copy, Debug)]
pub struct Search {
    pub fit: Fit,
    /// Source points the winner explains (inliers at the finest gate) beyond
    /// the best hypothesis that converged to a different pose (more than
    /// 1 m or 2° away). In repetitive or degenerate structure a shifted
    /// alignment loses only the few distinctive points, so the margin is
    /// small; `usize::MAX` when every hypothesis converged to the same pose.
    pub margin: usize,
}

/// Multi-hypothesis registration for an initial guess that may be off by
/// more than the coarse radius: the coarse level runs from
/// `init` translated by each of `offsets` (target frame) on a subsample of
/// `source`; distinct converged poses are refined through all levels.
pub fn search(
    target: &Target,
    source: &[V3],
    init: Pose,
    offsets: &[V3],
    iterations: usize,
) -> Option<Search> {
    let step = (source.len() / 1500).max(1);
    let sample: Vec<V3> = source.iter().step_by(step).copied().collect();
    let coarse: Vec<Fit> = offsets
        .par_iter()
        .filter_map(|d| {
            icp_levels(
                target,
                1,
                &sample,
                (init.0, add(init.1, *d)),
                iterations.min(10),
            )
        })
        .collect();
    // Distinct converged poses (1 m / 2° apart), each refined through all
    // radii and scored by its inliers at the finest gate: inliers within the
    // coarse gate do not tell a right alignment from a wrong one.
    let distinct = |a: &Pose, b: &Pose| {
        norm(sub(a.1, b.1)) > 1.0 || norm(log(&mtm(&a.0, &b.0))) > 2f64.to_radians()
    };
    // The best few distinct coarse poses (by coarse inliers) are refined.
    let mut coarse = coarse;
    coarse.sort_by(|a, b| b.inliers.total_cmp(&a.inliers));
    let mut seeds: Vec<Pose> = Vec::new();
    for f in &coarse {
        if seeds.len() < MAX_REFINED && seeds.iter().all(|s| distinct(s, &f.pose)) {
            seeds.push(f.pose);
        }
    }
    let step = (source.len() / 4000).max(1);
    let source: Vec<V3> = source.iter().step_by(step).copied().collect();
    let source = &source[..];
    let mut refined: Vec<Fit> = seeds
        .par_iter()
        .filter_map(|seed| icp(target, source, *seed, iterations))
        .collect();
    refined.sort_by(|a, b| b.inliers.total_cmp(&a.inliers));
    let fit = *refined.first()?;
    let margin = refined
        .iter()
        .skip(1)
        .find(|f| distinct(&f.pose, &fit.pose))
        .map_or(usize::MAX, |f| {
            ((fit.inliers - f.inliers).max(0.) * source.len() as f64).round() as usize
        });
    Some(Search { fit, margin })
}

fn invert6(m: &[[f64; 6]; 6]) -> Option<[[f64; 6]; 6]> {
    let mut a = *m;
    let mut inv = [[0.; 6]; 6];
    for i in 0..6 {
        inv[i][i] = 1.;
    }
    for c in 0..6 {
        let p = (c..6).max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))?;
        if a[p][c].abs() < 1e-18 {
            return None;
        }
        a.swap(c, p);
        inv.swap(c, p);
        let d = a[c][c];
        for k in 0..6 {
            a[c][k] /= d;
            inv[c][k] /= d;
        }
        for r in 0..6 {
            if r != c {
                let f = a[r][c];
                for k in 0..6 {
                    a[r][k] -= f * a[c][k];
                    inv[r][k] -= f * inv[c][k];
                }
            }
        }
    }
    Some(inv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slam::factors::inverse;

    fn scene() -> Vec<V3> {
        let mut scene = Vec::new();
        for i in 0..60 {
            for j in 0..60 {
                let (u, v) = (i as f64 * 0.15 - 4.5, j as f64 * 0.15 - 4.5);
                scene.push([u, v, -1.5]);
                scene.push([6., u, v * 0.5]);
                scene.push([u, 6., v * 0.5]);
                scene.push([-6., u, v * 0.5]);
            }
        }
        scene
    }

    #[test]
    fn icp_recovers_offset_on_planar_scene() {
        let scene = scene();
        let target = Target::new(&scene, &[1.0, 0.5]);
        let truth = (exp([0.01, -0.02, 0.06]), [0.3, -0.2, 0.05]);
        let source: Vec<V3> = scene
            .iter()
            .step_by(3)
            .map(|x| act(&inverse(&truth), *x))
            .collect();
        let fit = icp(&target, &source, (I3, [0.; 3]), 30).unwrap();
        assert!(
            norm(sub(fit.pose.1, truth.1)) < 0.01 && norm(log(&mtm(&fit.pose.0, &truth.0))) < 1e-3
        );
        assert!(
            fit.inliers > 0.8 && fit.rmse < 0.02,
            "inliers {} rmse {}",
            fit.inliers,
            fit.rmse
        );
    }

    #[test]
    fn search_recovers_an_offset_beyond_the_coarse_radius() {
        let scene = scene();
        let target = Target::new(&scene, &[2.0, 1.0, 0.5, 0.25]);
        let truth = (exp([0.0, 0.0, 0.05]), [3.5, -2.8, 0.0]);
        let source: Vec<V3> = scene
            .iter()
            .step_by(3)
            .map(|x| act(&inverse(&truth), *x))
            .collect();
        let offsets: Vec<V3> = (-3..=3)
            .flat_map(|i| (-3..=3).map(move |j| [2. * i as f64, 2. * j as f64, 0.]))
            .collect();
        let found = search(&target, &source, (I3, [0.; 3]), &offsets, 20).unwrap();
        assert!(
            norm(sub(found.fit.pose.1, truth.1)) < 0.02,
            "{:?}",
            found.fit.pose
        );
        assert!(found.fit.conditioning > 0.05, "{found:?}");
    }

    #[test]
    fn corridor_registration_reports_poor_conditioning() {
        // Two parallel walls and a floor: translation along x is unobservable.
        let mut corridor = Vec::new();
        for i in 0..200 {
            for j in 0..20 {
                let (u, v) = (i as f64 * 0.1 - 10., j as f64 * 0.15);
                corridor.push([u, -2., v]);
                corridor.push([u, 2., v]);
                corridor.push([u, -2. + 0.2 * j as f64, -1.]);
            }
        }
        let target = Target::new(&corridor, &[1.0, 0.5]);
        let source: Vec<V3> = corridor
            .iter()
            .step_by(3)
            .map(|x| add(*x, [0.5, 0., 0.]))
            .collect();
        let fit = icp(&target, &source, (I3, [0.; 3]), 20).unwrap();
        assert!(fit.conditioning < 0.01, "{fit:?}");
    }

    #[test]
    fn coarse_stage_recovers_a_large_offset() {
        let scene = scene();
        let target = Target::new(&scene, &[2.0, 1.0, 0.5, 0.25]);
        let truth = (exp([0.0, 0.0, 0.12]), [1.2, -0.9, 0.1]);
        let source: Vec<V3> = scene
            .iter()
            .step_by(3)
            .map(|x| act(&inverse(&truth), *x))
            .collect();
        let fit = icp(&target, &source, (I3, [0.; 3]), 30).unwrap();
        assert!(
            norm(sub(fit.pose.1, truth.1)) < 0.02 && norm(log(&mtm(&fit.pose.0, &truth.0))) < 2e-3,
            "{:?}",
            fit.pose
        );
    }
}
