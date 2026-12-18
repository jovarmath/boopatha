//! Residuals and analytic Jacobians of continuous-time factors.
//!
//! Every factor is evaluated at its own measurement time on the spline and is
//! differentiated with respect to the four influencing control points,
//! ordered `[δθ_k (3), δp_k (3)]` for `k = 0..4` (24 columns), followed by the
//! bias block `[b_g (3), b_a (3)]` where applicable.
use super::{m3::*, problem::MAXC, spline::Eval};

/// Raw IMU residual (whitened):
/// `[ (ω(t) + b_g − ω_m) / σ_g ;  (R(t)ᵀ(a(t) − g) + b_a − a_m) / σ_a ]`,
/// with `g = R_g g₀`. Jacobian columns: 24 control-point columns, 6 bias
/// columns, then 3 columns for the right perturbation of `R_g` (the third,
/// rotation about `g₀`, is identically zero).
#[inline]
pub fn imu(
    e: &Eval,
    gyro: V3,
    accel: V3,
    bias: &[f64; 6],
    gravity_rot: &M3,
    gravity0: V3,
    sigma_g: f64,
    sigma_a: f64,
) -> ([f64; 6], [[f64; MAXC]; 6]) {
    let (ig, ia) = (1. / sigma_g, 1. / sigma_a);
    let gravity = mv(gravity_rot, gravity0);
    let specific = mtv(&e.rot, sub(e.acc, gravity));
    let mut r = [0.; 6];
    for i in 0..3 {
        r[i] = (e.omega[i] + bias[i] - gyro[i]) * ig;
        r[3 + i] = (specific[i] + bias[3 + i] - accel[i]) * ia;
    }
    let mut j = [[0.; MAXC]; 6];
    let ws = skew(specific);
    let rt = tr(&e.rot);
    for k in 0..4 {
        let c = 6 * k;
        let ar = mm(&ws, &e.d_rot[k]);
        let b2 = e.basis[2][k];
        for i in 0..3 {
            for l in 0..3 {
                j[i][c + l] = e.d_omega[k][i][l] * ig;
                j[3 + i][c + l] = ar[i][l] * ia;
                j[3 + i][c + 3 + l] = rt[i][l] * b2 * ia;
            }
        }
    }
    for i in 0..3 {
        j[i][24 + i] = ig;
        j[3 + i][27 + i] = ia;
    }
    // ∂(−Rᵀ R_g g₀)/∂δ_g = Rᵀ R_g [g₀]×
    let dg = mm(&mtm(&e.rot, gravity_rot), &skew(gravity0));
    for i in 0..3 {
        for l in 0..3 {
            j[3 + i][30 + l] = dg[i][l] * ia;
        }
    }
    (r, j)
}

/// Weak jerk prior on four consecutive control points `k..k+4`:
/// third differences of positions and second differences of the relative
/// rotations `d_j = Log(R_{j−1}ᵀ R_j)`. Keeps control points with little
/// support (e.g. the newest one) from drifting along unobserved directions.
#[inline]
pub fn jerk(
    rot: [&M3; 4],
    pos: [&V3; 4],
    sigma_r: f64,
    sigma_p: f64,
) -> ([f64; 6], [[f64; MAXC]; 6]) {
    let d: [V3; 3] = std::array::from_fn(|j| log(&mtm(rot[j], rot[j + 1])));
    let mut r = [0.; 6];
    let coef = [-1., 3., -3., 1.];
    for i in 0..3 {
        r[i] = (d[2][i] - 2. * d[1][i] + d[0][i]) / sigma_r;
        r[3 + i] = (0..4).map(|k| coef[k] * pos[k][i]).sum::<f64>() / sigma_p;
    }
    let mut j = [[0.; MAXC]; 6];
    let w = [1., -2., 1.];
    for (m, dm) in d.iter().enumerate() {
        // d_m depends on R_m (−Jl⁻¹) and R_{m+1} (Jr⁻¹).
        let (a, b) = (jl_inv(*dm), jr_inv(*dm));
        for i in 0..3 {
            for l in 0..3 {
                j[i][6 * m + l] -= w[m] * a[i][l] / sigma_r;
                j[i][6 * (m + 1) + l] += w[m] * b[i][l] / sigma_r;
            }
        }
    }
    for k in 0..4 {
        for i in 0..3 {
            j[3 + i][6 * k + 3 + i] = coef[k] / sigma_p;
        }
    }
    (r, j)
}

/// Point-to-plane residual (whitened) of body point `x` at the spline pose:
/// `nᵀ(R x + p − c) / σ`. Returns the residual and its 24 control-point columns.
#[inline]
pub fn point_plane(e: &Eval, x: V3, normal: V3, center: V3, sigma: f64) -> (f64, [f64; 24]) {
    let inv = 1. / sigma;
    let world = add(mv(&e.rot, x), e.pos);
    let r = dot(normal, sub(world, center)) * inv;
    // ∂/∂θ (right perturbation of R(t)) = (x × Rᵀn)ᵀ
    let row = cross(x, mtv(&e.rot, normal));
    let mut j = [0.; 24];
    for k in 0..4 {
        let c = 6 * k;
        for l in 0..3 {
            j[c + l] = (0..3).map(|i| row[i] * e.d_rot[k][i][l]).sum::<f64>() * inv;
            j[c + 3 + l] = normal[l] * e.basis[0][k] * inv;
        }
    }
    (r, j)
}

/// Point-to-plane residual (whitened) against a plane stored in a submap
/// frame: `n_lᵀ(R_aᵀ(R(t) x + p(t) − p_a) − c_l) / σ`, where `(R_a, p_a)` is
/// the submap anchor. Columns: 24 control-point columns, then the right
/// perturbation `[δθ_a, δp_a]` of the anchor.
#[inline]
pub fn anchored_point_plane(
    e: &Eval,
    x: V3,
    anchor: &(M3, V3),
    normal: V3,
    center: V3,
    sigma: f64,
) -> (f64, [f64; 30]) {
    let (ra, pa) = anchor;
    let inv = 1. / sigma;
    let world = add(mv(&e.rot, x), e.pos);
    let q = mtv(ra, sub(world, *pa));
    let r = dot(normal, sub(q, center)) * inv;
    let mut j = [0.; 30];
    // Through the world point: the plane in world coordinates.
    let nw = mv(ra, normal);
    let (_, jc) = point_plane(e, x, nw, [0.; 3], sigma);
    j[..24].copy_from_slice(&jc);
    // q(δ) = Exp(−δθ) R_aᵀ(w − p_a − δp): ∂q/∂δθ = [q]×, ∂q/∂δp = −R_aᵀ.
    let dth = cross(normal, q);
    for l in 0..3 {
        j[24 + l] = dth[l] * inv;
        j[27 + l] = -nw[l] * inv;
    }
    (r, j)
}

pub type Pose = (M3, V3);

pub fn compose(a: &Pose, b: &Pose) -> Pose {
    (mm(&a.0, &b.0), add(mv(&a.0, b.1), a.1))
}
pub fn inverse(a: &Pose) -> Pose {
    let rt = tr(&a.0);
    (rt, scale(mv(&rt, a.1), -1.))
}
pub fn act(a: &Pose, x: V3) -> V3 {
    add(mv(&a.0, x), a.1)
}

/// Relative-pose residual `[Log(R_zᵀ R_aᵀ R_b); R_zᵀ(R_aᵀ(p_b − p_a) − p_z)]`
/// (unwhitened) and its Jacobians w.r.t. the right perturbations
/// `[δθ, δp]` of `a` and `b` (positions perturbed additively).
pub fn between(a: &Pose, b: &Pose, z: &Pose) -> ([f64; 6], [[f64; 6]; 6], [[f64; 6]; 6]) {
    let er = mtm(&z.0, &mtm(&a.0, &b.0));
    let eth = log(&er);
    let d = mtv(&a.0, sub(b.1, a.1));
    let et = mtv(&z.0, sub(d, z.1));
    let jri = jr_inv(eth);
    // ∂eθ/∂θ_b = Jr⁻¹ ; ∂eθ/∂θ_a = −Jr⁻¹ R_bᵀ R_a
    let dth_a = mscale(&mm(&jri, &mtm(&b.0, &a.0)), -1.);
    let zt = tr(&z.0);
    let dt_ta = mm(&zt, &skew(d));
    let dt_pb = mm(&zt, &tr(&a.0));
    let mut ja = [[0.; 6]; 6];
    let mut jb = [[0.; 6]; 6];
    for r in 0..3 {
        for c in 0..3 {
            ja[r][c] = dth_a[r][c];
            jb[r][c] = jri[r][c];
            ja[3 + r][c] = dt_ta[r][c];
            ja[3 + r][3 + c] = -dt_pb[r][c];
            jb[3 + r][3 + c] = dt_pb[r][c];
        }
    }
    ([eth[0], eth[1], eth[2], et[0], et[1], et[2]], ja, jb)
}

/// Chain a Jacobian w.r.t. the right perturbation `[δθ, δp]` of the spline
/// pose at `e` into its 24 control-point columns.
pub fn through_spline(e: &Eval, j: &[[f64; 6]; 6]) -> [[f64; 24]; 6] {
    let mut out = [[0.; 24]; 6];
    for (row, jr) in j.iter().enumerate() {
        for k in 0..4 {
            for l in 0..3 {
                out[row][6 * k + l] = (0..3).map(|i| jr[i] * e.d_rot[k][i][l]).sum();
                out[row][6 * k + 3 + l] = jr[3 + l] * e.basis[0][k];
            }
        }
    }
    out
}

/// Cauchy IRLS weight and cost for a whitened residual norm².
#[inline]
pub fn cauchy(r2: f64, c: f64) -> (f64, f64) {
    let c2 = c * c;
    (1. / (1. + r2 / c2), 0.5 * c2 * (r2 / c2).ln_1p())
}

#[cfg(test)]
mod tests {
    use super::super::spline::Spline;
    use super::*;

    fn spline() -> Spline {
        let mut s = Spline::uniform(0., 0.07, 1, I3, [0.; 3]);
        let mut t = s.end_time();
        let mut seed = 5u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
        };
        for _ in 0..6 {
            t += 0.05 + 0.04 * (rnd() + 1.);
            s.push_knot(t);
        }
        for g in 0..s.len() {
            s.set(
                g,
                exp([rnd() * 0.5, rnd() * 0.5, rnd() * 0.5]),
                [rnd(), rnd(), rnd()],
            );
        }
        s
    }

    /// Central differences of `f` over the 24 control-point coordinates.
    fn numeric<const M: usize>(
        s: &Spline,
        t: f64,
        f: impl Fn(&Spline) -> [f64; M],
    ) -> Vec<[f64; M]> {
        let first = s.eval(t).first;
        let h = 1e-6;
        (0..24)
            .map(|c| {
                let (k, l) = (c / 6, c % 6);
                let mut d = [0.; 6];
                d[l] = h;
                let mut sp = s.clone();
                let mut sm = s.clone();
                sp.retract(first + k, [d[0], d[1], d[2]], [d[3], d[4], d[5]]);
                sm.retract(first + k, [-d[0], -d[1], -d[2]], [-d[3], -d[4], -d[5]]);
                let (a, b) = (f(&sp), f(&sm));
                std::array::from_fn(|i| (a[i] - b[i]) / (2. * h))
            })
            .collect()
    }

    #[test]
    fn imu_jacobian_matches_finite_differences() {
        let s = spline();
        let (t0, t1) = s.range();
        let bias = [0.01, -0.02, 0.03, 0.1, -0.2, 0.05];
        let g = [0., 0., -9.8];
        let rg = exp([0.05, -0.03, 0.2]);
        let (gyro, accel) = ([0.1, 0.2, -0.3], [0.5, -9.0, 1.0]);
        for step in 1..12 {
            let t = t0 + (t1 - t0) * step as f64 / 12.;
            let (_, j) = imu(&s.eval(t), gyro, accel, &bias, &rg, g, 0.05, 0.4);
            let num = numeric(&s, t, |sp| {
                imu(&sp.eval(t), gyro, accel, &bias, &rg, g, 0.05, 0.4).0
            });
            for (c, col) in num.iter().enumerate() {
                for i in 0..6 {
                    assert!(
                        (col[i] - j[i][c]).abs() < 2e-4 * (1. + col[i].abs()),
                        "row {i} col {c}: {} vs {}",
                        col[i],
                        j[i][c]
                    );
                }
            }
            let e = s.eval(t);
            for l in 0..3 {
                let mut d = [0.; 3];
                d[l] = 1e-6;
                let rp = imu(&e, gyro, accel, &bias, &retract(&rg, d), g, 0.05, 0.4).0;
                let rm = imu(
                    &e,
                    gyro,
                    accel,
                    &bias,
                    &retract(&rg, scale(d, -1.)),
                    g,
                    0.05,
                    0.4,
                )
                .0;
                for i in 0..6 {
                    let num = (rp[i] - rm[i]) / 2e-6;
                    assert!(
                        (num - j[i][30 + l]).abs() < 1e-5 * (1. + num.abs()),
                        "gravity row {i} col {l}"
                    );
                }
            }
        }
    }

    #[test]
    fn jerk_jacobian_matches_finite_differences() {
        let s = spline();
        let k = 1;
        let f = |sp: &Spline| {
            jerk(
                std::array::from_fn(|i| sp.rot(k + i)),
                std::array::from_fn(|i| sp.pos(k + i)),
                0.01,
                0.02,
            )
            .0
        };
        let (_, j) = f_j(&s, k);
        fn f_j(s: &Spline, k: usize) -> ([f64; 6], [[f64; MAXC]; 6]) {
            jerk(
                std::array::from_fn(|i| s.rot(k + i)),
                std::array::from_fn(|i| s.pos(k + i)),
                0.01,
                0.02,
            )
        }
        let h = 1e-6;
        for c in 0..24 {
            let (cp, l) = (c / 6, c % 6);
            let mut d = [0.; 6];
            d[l] = h;
            let (mut sp, mut sm) = (s.clone(), s.clone());
            sp.retract(k + cp, [d[0], d[1], d[2]], [d[3], d[4], d[5]]);
            sm.retract(k + cp, [-d[0], -d[1], -d[2]], [-d[3], -d[4], -d[5]]);
            let (a, b) = (f(&sp), f(&sm));
            for i in 0..6 {
                let num = (a[i] - b[i]) / (2. * h);
                assert!(
                    (num - j[i][c]).abs() < 1e-4 * (1. + num.abs()),
                    "row {i} col {c}: {num} vs {}",
                    j[i][c]
                );
            }
        }
    }

    #[test]
    fn anchored_point_plane_jacobian_matches_finite_differences() {
        let s = spline();
        let (t0, t1) = s.range();
        let x = [3.0, -1.5, 0.7];
        let n = {
            let v = [0.3, -0.4, 0.86];
            scale(v, 1. / norm(v))
        };
        let c = [1., 2., -0.5];
        let anchor = (exp([0.2, -0.1, 0.8]), [0.5, -1.0, 0.3]);
        for step in 1..12 {
            let t = t0 + (t1 - t0) * step as f64 / 12.;
            let (_, j) = anchored_point_plane(&s.eval(t), x, &anchor, n, c, 0.05);
            let num = numeric(&s, t, |sp| {
                [anchored_point_plane(&sp.eval(t), x, &anchor, n, c, 0.05).0]
            });
            for (col, a) in num.iter().enumerate() {
                assert!(
                    (a[0] - j[col]).abs() < 1e-5 * (1. + j[col].abs()),
                    "col {col}: {} vs {}",
                    a[0],
                    j[col]
                );
            }
            let h = 1e-6;
            for col in 0..6 {
                let mut d = [0.; 6];
                d[col] = h;
                let perturb = |sg: f64| {
                    (
                        retract(&anchor.0, [sg * d[0], sg * d[1], sg * d[2]]),
                        add(anchor.1, [sg * d[3], sg * d[4], sg * d[5]]),
                    )
                };
                let e = s.eval(t);
                let a = anchored_point_plane(&e, x, &perturb(1.), n, c, 0.05).0;
                let b = anchored_point_plane(&e, x, &perturb(-1.), n, c, 0.05).0;
                let num = (a - b) / (2. * h);
                assert!(
                    (num - j[24 + col]).abs() < 1e-5 * (1. + num.abs()),
                    "anchor col {col}: {num} vs {}",
                    j[24 + col]
                );
            }
        }
    }

    #[test]
    fn between_jacobians_match_finite_differences() {
        let a = (exp([0.1, -0.3, 0.7]), [1., 2., -0.5]);
        let b = (exp([-0.2, 0.4, 1.1]), [2.5, 1., 0.3]);
        let z = (exp([0.05, 0.1, 0.3]), [0.8, -0.4, 0.6]);
        let (_, ja, jb) = between(&a, &b, &z);
        let h = 1e-6;
        for which in 0..2 {
            for c in 0..6 {
                let mut d = [0.; 6];
                d[c] = h;
                let perturb = |p: &Pose, s: f64| {
                    (
                        retract(&p.0, [s * d[0], s * d[1], s * d[2]]),
                        add(p.1, [s * d[3], s * d[4], s * d[5]]),
                    )
                };
                let (rp, rm) = if which == 0 {
                    (
                        between(&perturb(&a, 1.), &b, &z).0,
                        between(&perturb(&a, -1.), &b, &z).0,
                    )
                } else {
                    (
                        between(&a, &perturb(&b, 1.), &z).0,
                        between(&a, &perturb(&b, -1.), &z).0,
                    )
                };
                for r in 0..6 {
                    let num = (rp[r] - rm[r]) / (2. * h);
                    let ana = if which == 0 { ja[r][c] } else { jb[r][c] };
                    assert!(
                        (num - ana).abs() < 1e-5,
                        "node {which} row {r} col {c}: {num} vs {ana}"
                    );
                }
            }
        }
    }

    #[test]
    fn spline_pose_tie_jacobian_matches_finite_differences() {
        let s = spline();
        let (t0, t1) = s.range();
        let anchor = (exp([0.2, -0.1, 0.8]), [0.5, -1.0, 0.3]);
        let z = (exp([0.01, 0.02, -0.03]), [0.1, 0.0, -0.2]);
        for step in 1..8 {
            let t = t0 + (t1 - t0) * step as f64 / 8.;
            let e = s.eval(t);
            let (_, _, jb) = between(&anchor, &(e.rot, e.pos), &z);
            let j = through_spline(&e, &jb);
            let num = numeric(&s, t, |sp| {
                let e = sp.eval(t);
                between(&anchor, &(e.rot, e.pos), &z).0
            });
            for (col, a) in num.iter().enumerate() {
                for r in 0..6 {
                    assert!(
                        (a[r] - j[r][col]).abs() < 1e-5 * (1. + a[r].abs()),
                        "row {r} col {col}: {} vs {}",
                        a[r],
                        j[r][col]
                    );
                }
            }
        }
    }

    #[test]
    fn point_plane_jacobian_matches_finite_differences() {
        let s = spline();
        let (t0, t1) = s.range();
        let x = [3.0, -1.5, 0.7];
        let n = {
            let v = [0.3, -0.4, 0.86];
            scale(v, 1. / norm(v))
        };
        let c = [1., 2., -0.5];
        for step in 1..12 {
            let t = t0 + (t1 - t0) * step as f64 / 12.;
            let (_, j) = point_plane(&s.eval(t), x, n, c, 0.05);
            let num = numeric(&s, t, |sp| [point_plane(&sp.eval(t), x, n, c, 0.05).0]);
            for (col, (a, b)) in num.iter().zip(j).enumerate() {
                assert!(
                    (a[0] - b).abs() < 1e-5 * (1. + b.abs()),
                    "col {col}: {} vs {b}",
                    a[0]
                );
            }
        }
    }
}
