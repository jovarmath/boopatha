//! Non-uniform cumulative cubic B-spline trajectory on SO(3) × R³.
//!
//! Control point `c_j = (R_j, p_j)`; knot vector `u_0 … u_{N+3}` for `N`
//! control points. A time `t ∈ [u_i, u_{i+1})` (span `i`, `3 ≤ i < N`) is
//! influenced by control points `i−3 … i`.
//!
//! * Position: `p(t) = Σ_k B_k(t) p_{i−3+k}` (ordinary B-spline basis).
//! * Rotation (cumulative): `R(t) = R_0 ∏_{j=1..3} Exp(b̃_j(t) d_j)`,
//!   `d_j = Log(R_{j−1}ᵀ R_j)`, `b̃_j = Σ_{l≥j} B_l`.
//!
//! Rotation Jacobians use right perturbations `R_k ← R_k Exp(δ_k)` and are
//! reported for the right perturbation of `R(t)`. Angular velocity is in the
//! body frame. Derivations (closed form of Sommer et al. 2020):
//!
//! * `∂θ/∂d_j = S_jᵀ b̃_j Jr(b̃_j d_j)`, with `S_j = A_{j+1}…A_3`.
//! * `ω = Σ_j S_jᵀ ḃ_j d_j`, and
//!   `∂ω/∂d_j = S_jᵀ (ḃ_j I + [A_jᵀ ω_{j−1}]× b̃_j Jr(b̃_j d_j))`.
//! * `∂d_k/∂δ_k = Jr⁻¹(d_k)`, `∂d_{k+1}/∂δ_k = −Jl⁻¹(d_{k+1})`.
use super::m3::*;

#[derive(Clone, Debug)]
pub struct Spline {
    knots: Vec<f64>,
    rot: Vec<M3>,
    pos: Vec<V3>,
}

/// Evaluation of the trajectory at one time.
#[derive(Clone, Copy, Debug)]
pub struct Eval {
    /// Global index of the first of the four influencing control points.
    pub first: usize,
    pub rot: M3,
    pub pos: V3,
    #[cfg_attr(not(test), allow(dead_code))]
    pub vel: V3,
    pub acc: V3,
    /// Body-frame angular velocity.
    pub omega: V3,
    /// Plain basis `B_k`, `Ḃ_k`, `B̈_k` (position/velocity/acceleration weights).
    pub basis: [[f64; 4]; 3],
    /// `∂θ/∂δ_k` (right perturbation of `R(t)` w.r.t. control rotation `k`).
    pub d_rot: [M3; 4],
    /// `∂ω/∂δ_k`.
    pub d_omega: [M3; 4],
}

/// Rotation increments of one span and their inverse right/left
/// Jacobians (index 1..3), for [`Spline::eval_pose`].
#[derive(Clone, Copy)]
pub struct JacCache {
    span: usize,
    d: [V3; 4],
    jri: [M3; 4],
    jli: [M3; 4],
}

/// Rotation increments `log(R_{c+j}ᵀ R_{c+j+1})` of one span.
#[derive(Clone, Copy)]
pub struct SpanCache {
    span: usize,
    d: [V3; 3],
}

impl Spline {
    /// Uniform knots `t0 − 3dt, …` such that `[t0, t0 + segments·dt]` is valid,
    /// all control points at `pose`.
    pub fn uniform(t0: f64, dt: f64, segments: usize, rot: M3, pos: V3) -> Self {
        assert!(dt > 0. && segments >= 1);
        let n = segments + 3;
        let knots = (0..n + 4).map(|k| t0 + (k as f64 - 3.) * dt).collect();
        Self {
            knots,
            rot: vec![rot; n],
            pos: vec![pos; n],
        }
    }

    pub fn len(&self) -> usize {
        self.rot.len()
    }
    /// First and last valid evaluation times.
    pub fn range(&self) -> (f64, f64) {
        (self.knots[3], self.knots[self.rot.len()])
    }
    pub fn end_time(&self) -> f64 {
        self.range().1
    }
    /// Global index of the first knot `≥ t`.
    pub fn knots_below(&self, t: f64) -> usize {
        self.knots.partition_point(|&u| u < t)
    }
    /// Knot `u_{g}` by global knot index.
    pub fn knot(&self, global: usize) -> f64 {
        self.knots[global]
    }
    pub fn rot(&self, global: usize) -> &M3 {
        &self.rot[global]
    }
    pub fn pos(&self, global: usize) -> &V3 {
        &self.pos[global]
    }
    pub fn set(&mut self, global: usize, rot: M3, pos: V3) {
        self.rot[global] = rot;
        self.pos[global] = pos;
    }
    /// Right-retract one control point by `[δθ, δp]`.
    #[cfg(test)]
    pub fn retract(&mut self, global: usize, d_rot: V3, d_pos: V3) {
        let l = global;
        self.rot[l] = retract(&self.rot[l], d_rot);
        self.pos[l] = add(self.pos[l], d_pos);
    }

    /// Extend the valid range to `t_end` by appending one control point at
    /// knot `t_end`. New control points continue the current motion by
    /// constant-velocity extrapolation of the last two control points.
    pub fn push_knot(&mut self, t_end: f64) {
        let n = self.rot.len();
        assert!(t_end > self.knots[n], "knots must be increasing");
        let prev_span = self.knots[n] - self.knots[n - 1];
        let ratio = (t_end - self.knots[n]) / prev_span.max(1e-9);
        let (ra, rb) = (self.rot[n - 2], self.rot[n - 1]);
        let (pa, pb) = (self.pos[n - 2], self.pos[n - 1]);
        let dr = scale(log(&mtm(&ra, &rb)), ratio);
        self.push_cp(t_end, retract(&rb, dr), add(pb, scale(sub(pb, pa), ratio)));
    }

    /// Extend the valid range to `t_end` with the given new control point.
    pub fn push_cp(&mut self, t_end: f64, rot: M3, pos: V3) {
        let n = self.rot.len();
        assert!(t_end > self.knots[n], "knots must be increasing");
        // The new valid range end is knot index n+1; the knot vector needs one
        // more knot after the current last one.
        let new_span = t_end - self.knots[n];
        self.rot.push(rot);
        self.pos.push(pos);
        // Interior knot structure: replace the trailing (extrapolated) knots
        // so that knot[n+1] = t_end and later knots continue that spacing.
        self.knots[n + 1] = t_end;
        for k in n + 2..=n + 3 {
            self.knots[k] = self.knots[k - 1] + new_span;
        }
        self.knots.push(self.knots[n + 3] + new_span);
    }

    /// Local span index `i` with `knots[i] ≤ t < knots[i+1]`, clamped to the valid range.
    fn span(&self, t: f64) -> usize {
        let n = self.rot.len();
        // valid spans 3..n
        let k = self.knots[3..=n].partition_point(|&u| u <= t);
        (k + 2).clamp(3, n - 1)
    }

    /// Global index of the first control point influencing `t`.
    pub fn first_index(&self, t: f64) -> usize {
        self.span(t) - 3
    }

    /// Basis functions and their first two derivatives (NURBS book A2.3).
    fn basis(&self, i: usize, t: f64) -> [[f64; 4]; 3] {
        const P: usize = 3;
        let u = &self.knots;
        let mut ndu = [[0.; 4]; 4];
        let mut left = [0.; 4];
        let mut right = [0.; 4];
        ndu[0][0] = 1.;
        for j in 1..=P {
            left[j] = t - u[i + 1 - j];
            right[j] = u[i + j] - t;
            let mut saved = 0.;
            for r in 0..j {
                ndu[j][r] = right[r + 1] + left[j - r];
                let temp = ndu[r][j - 1] / ndu[j][r];
                ndu[r][j] = saved + right[r + 1] * temp;
                saved = left[j - r] * temp;
            }
            ndu[j][j] = saved;
        }
        let mut ders = [[0.; 4]; 3];
        for j in 0..=P {
            ders[0][j] = ndu[j][P];
        }
        let mut a = [[0.; 4]; 2];
        for r in 0..=P {
            let (mut s1, mut s2) = (0usize, 1usize);
            a[0][0] = 1.;
            for k in 1..=2usize {
                let mut d = 0.;
                let rk = r as isize - k as isize;
                let pk = P - k;
                if r >= k {
                    a[s2][0] = a[s1][0] / ndu[pk + 1][rk as usize];
                    d = a[s2][0] * ndu[rk as usize][pk];
                }
                let j1 = if rk >= -1 { 1 } else { (-rk) as usize };
                let j2 = if (r as isize - 1) <= pk as isize {
                    k - 1
                } else {
                    P - r
                };
                for j in j1..=j2 {
                    let idx = (rk + j as isize) as usize;
                    a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][idx];
                    d += a[s2][j] * ndu[idx][pk];
                }
                if r <= pk {
                    a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][r];
                    d += a[s2][k] * ndu[r][pk];
                }
                ders[k][r] = d;
                std::mem::swap(&mut s1, &mut s2);
            }
        }
        let mut f = P as f64;
        for row in ders.iter_mut().skip(1) {
            for v in row.iter_mut() {
                *v *= f;
            }
            f *= (P - 1) as f64;
        }
        ders
    }

    /// Basis function values only (the first row of [`Self::basis`]).
    fn basis0(&self, i: usize, t: f64) -> [f64; 4] {
        const P: usize = 3;
        let u = &self.knots;
        let mut n = [0.; 4];
        let mut left = [0.; 4];
        let mut right = [0.; 4];
        n[0] = 1.;
        for j in 1..=P {
            left[j] = t - u[i + 1 - j];
            right[j] = u[i + j] - t;
            let mut saved = 0.;
            for r in 0..j {
                let temp = n[r] / (right[r + 1] + left[j - r]);
                n[r] = saved + right[r + 1] * temp;
                saved = left[j - r] * temp;
            }
            n[j] = saved;
        }
        n
    }

    /// Pose only (no Jacobians, no derivatives) — the fast path for deskew/export.
    pub fn pose(&self, t: f64) -> (M3, V3) {
        self.pose_with(t, &mut None)
    }

    /// [`Self::pose`], reusing the rotation increments of the span in
    /// `cache` when `t` falls in the same one (time-sorted queries).
    pub fn pose_with(&self, t: f64, cache: &mut Option<SpanCache>) -> (M3, V3) {
        let i = self.span(t);
        let c = i - 3;
        let d = match cache {
            Some(sc) if sc.span == i => sc.d,
            _ => {
                let d: [V3; 3] =
                    std::array::from_fn(|j| log(&mtm(&self.rot[c + j], &self.rot[c + j + 1])));
                *cache = Some(SpanCache { span: i, d });
                d
            }
        };
        let b = self.basis0(i, t);
        let mut rot = self.rot[c];
        let mut pos = [0.; 3];
        for k in 0..4 {
            pos = add(pos, scale(self.pos[c + k], b[k]));
        }
        let mut acc = 0.;
        let mut cum_j = [0.; 4];
        for k in (1..4).rev() {
            acc += b[k];
            cum_j[k] = acc;
        }
        for j in 1..4 {
            rot = mm(&rot, &exp(scale(d[j - 1], cum_j[j])));
        }
        (rot, pos)
    }

    /// Pose, plain basis and `∂θ/∂δ_k` only (velocity, acceleration and
    /// angular-rate fields are zero): what point factors need. The span's
    /// rotation increments and their inverse Jacobians are reused from
    /// `cache` for time-sorted queries. Matches [`Self::eval`] in the
    /// fields it fills.
    pub fn eval_pose(&self, t: f64, cache: &mut Option<JacCache>) -> Eval {
        let i = self.span(t);
        let c = i - 3;
        let jc = match cache {
            Some(jc) if jc.span == i => *jc,
            _ => {
                let mut jc = JacCache {
                    span: i,
                    d: [[0.; 3]; 4],
                    jri: [I3; 4],
                    jli: [I3; 4],
                };
                for j in 1..4 {
                    jc.d[j] = log(&mtm(&self.rot[c + j - 1], &self.rot[c + j]));
                    jc.jri[j] = jr_inv(jc.d[j]);
                    jc.jli[j] = jl_inv(jc.d[j]);
                }
                *cache = Some(jc);
                jc
            }
        };
        let b0 = self.basis0(i, t);
        let mut cb = [0.; 4];
        let mut acc = 0.;
        for k in (1..4).rev() {
            acc += b0[k];
            cb[k] = acc;
        }
        let mut pos = [0.; 3];
        for k in 0..4 {
            pos = add(pos, scale(self.pos[c + k], b0[k]));
        }
        let mut a = [I3; 4];
        let mut jrb = [I3; 4];
        for j in 1..4 {
            let phi = scale(jc.d[j], cb[j]);
            a[j] = exp(phi);
            jrb[j] = jr(phi);
        }
        let mut s = [I3; 4];
        for j in (0..3).rev() {
            s[j] = mm(&a[j + 1], &s[j + 1]);
        }
        let rot = mm(&self.rot[c], &s[0]);
        let mut dth_dd = [Z3; 4];
        for j in 1..4 {
            dth_dd[j] = mm(&tr(&s[j]), &mscale(&jrb[j], cb[j]));
        }
        let mut d_rot = [Z3; 4];
        d_rot[0] = tr(&s[0]);
        for k in 0..4 {
            if k >= 1 {
                d_rot[k] = madd(&d_rot[k], &mm(&dth_dd[k], &jc.jri[k]));
            }
            if k < 3 {
                d_rot[k] = msub(&d_rot[k], &mm(&dth_dd[k + 1], &jc.jli[k + 1]));
            }
        }
        Eval {
            first: c,
            rot,
            pos,
            vel: [0.; 3],
            acc: [0.; 3],
            omega: [0.; 3],
            basis: [b0, [0.; 4], [0.; 4]],
            d_rot,
            d_omega: [Z3; 4],
        }
    }

    /// Full evaluation with derivatives and control-point Jacobians.
    pub fn eval(&self, t: f64) -> Eval {
        let i = self.span(t);
        let b = self.basis(i, t);
        let c = i - 3;
        // Cumulative bases b̃_j and their derivatives for j = 1..3.
        let mut cb = [[0.; 4]; 3];
        for (d, row) in b.iter().enumerate() {
            let mut acc = 0.;
            for k in (1..4).rev() {
                acc += row[k];
                cb[d][k] = acc;
            }
        }
        let mut pos = [0.; 3];
        let mut vel = [0.; 3];
        let mut acc = [0.; 3];
        for k in 0..4 {
            let p = self.pos[c + k];
            pos = add(pos, scale(p, b[0][k]));
            vel = add(vel, scale(p, b[1][k]));
            acc = add(acc, scale(p, b[2][k]));
        }
        // Rotation chain.
        let mut dvec = [[0.; 3]; 4];
        let mut a = [I3; 4];
        let mut jrb = [I3; 4];
        for j in 1..4 {
            dvec[j] = log(&mtm(&self.rot[c + j - 1], &self.rot[c + j]));
            let phi = scale(dvec[j], cb[0][j]);
            a[j] = exp(phi);
            jrb[j] = jr(phi);
        }
        // S_j = A_{j+1}…A_3 ; S_3 = I.
        let mut s = [I3; 4];
        for j in (0..3).rev() {
            s[j] = mm(&a[j + 1], &s[j + 1]);
        }
        let rot = mm(&self.rot[c], &s[0]);
        // ω recursion: ω_j = A_jᵀ ω_{j−1} + ḃ_j d_j
        let mut omega_prev = [[0.; 3]; 4]; // ω_{j−1}
        let mut w = [0.; 3];
        for j in 1..4 {
            omega_prev[j] = w;
            w = add(mtv(&a[j], w), scale(dvec[j], cb[1][j]));
        }
        let omega = w;
        // ∂θ/∂d_j and ∂ω/∂d_j
        let mut dth_dd = [Z3; 4];
        let mut dw_dd = [Z3; 4];
        for j in 1..4 {
            let st = tr(&s[j]);
            let bj = mscale(&jrb[j], cb[0][j]);
            dth_dd[j] = mm(&st, &bj);
            let inner = madd(
                &mscale(&I3, cb[1][j]),
                &mm(&skew(mtv(&a[j], omega_prev[j])), &bj),
            );
            dw_dd[j] = mm(&st, &inner);
        }
        // Chain to control points.
        let mut d_rot = [Z3; 4];
        let mut d_omega = [Z3; 4];
        d_rot[0] = tr(&s[0]);
        for k in 0..4 {
            if k >= 1 {
                let jri = jr_inv(dvec[k]);
                d_rot[k] = madd(&d_rot[k], &mm(&dth_dd[k], &jri));
                d_omega[k] = madd(&d_omega[k], &mm(&dw_dd[k], &jri));
            }
            if k + 1 <= 3 {
                let jli = jl_inv(dvec[k + 1]);
                d_rot[k] = msub(&d_rot[k], &mm(&dth_dd[k + 1], &jli));
                d_omega[k] = msub(&d_omega[k], &mm(&dw_dd[k + 1], &jli));
            }
        }
        Eval {
            first: c,
            rot,
            pos,
            vel,
            acc,
            omega,
            basis: b,
            d_rot,
            d_omega,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_pose_matches_eval() {
        let s = random_spline(7);
        let mut cache = None;
        let (t0, t1) = s.range();
        for k in 0..200 {
            let t = t0 + (t1 - t0) * k as f64 / 200.;
            let (e, f) = (s.eval(t), s.eval_pose(t, &mut cache));
            let (p, _) = (s.pose(t), ());
            assert_eq!(e.first, f.first);
            let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
            for i in 0..3 {
                assert!(close(e.pos[i], f.pos[i]) && close(p.1[i], f.pos[i]));
                for j in 0..3 {
                    assert!(close(e.rot[i][j], f.rot[i][j]) && close(p.0[i][j], f.rot[i][j]));
                    for d in 0..4 {
                        assert!(close(e.d_rot[d][i][j], f.d_rot[d][i][j]));
                    }
                }
            }
            for d in 0..4 {
                assert!(close(e.basis[0][d], f.basis[0][d]));
            }
        }
    }

    fn random_spline(seed: u64) -> Spline {
        let mut state = seed;
        let mut rnd = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
        };
        let mut s = Spline::uniform(0., 0.1, 1, I3, [0.; 3]);
        // non-uniform knots
        let mut t = s.end_time();
        for _ in 0..8 {
            t += 0.03 + 0.08 * (rnd() + 1.);
            s.push_knot(t);
        }
        for g in 0..s.len() {
            let r = exp([rnd() * 0.6, rnd() * 0.6, rnd() * 0.6]);
            let p = [rnd() * 2., rnd() * 2., rnd()];
            s.set(g, r, p);
        }
        s
    }

    fn max_abs(a: V3) -> f64 {
        a.iter().fold(0., |m, v| f64::max(m, v.abs()))
    }

    #[test]
    fn basis_partition_of_unity_and_derivative_sums() {
        let s = random_spline(1);
        let (t0, t1) = s.range();
        for k in 0..200 {
            let t = t0 + (t1 - t0) * k as f64 / 200.;
            let i = s.span(t);
            let b = s.basis(i, t);
            assert!((b[0].iter().sum::<f64>() - 1.).abs() < 1e-12);
            assert!(b[1].iter().sum::<f64>().abs() < 1e-9);
            assert!(b[2].iter().sum::<f64>().abs() < 1e-7);
        }
    }

    #[test]
    fn time_derivatives_match_finite_differences() {
        let s = random_spline(2);
        let (t0, t1) = s.range();
        let h = 1e-6;
        for k in 1..60 {
            let t = t0 + (t1 - t0) * k as f64 / 60.;
            let e = s.eval(t);
            let (pa, pb) = (s.eval(t - h), s.eval(t + h));
            let v = scale(sub(pb.pos, pa.pos), 0.5 / h);
            assert!(max_abs(sub(v, e.vel)) < 1e-5, "vel");
            let a = scale(sub(pb.vel, pa.vel), 0.5 / h);
            assert!(max_abs(sub(a, e.acc)) < 1e-4, "acc");
            // body angular velocity: Log(R(t)ᵀ R(t+h)) / h
            let w = scale(log(&mtm(&pa.rot, &pb.rot)), 0.5 / h);
            assert!(max_abs(sub(w, e.omega)) < 1e-5, "omega {w:?} {:?}", e.omega);
            let (r, p) = s.pose(t);
            assert!(max_abs(log(&mtm(&r, &e.rot))) < 1e-12);
            assert!(max_abs(sub(p, e.pos)) < 1e-12);
        }
    }

    #[test]
    fn control_point_jacobians_match_finite_differences() {
        let s0 = random_spline(3);
        let (t0, t1) = s0.range();
        let h = 1e-6;
        for k in 1..25 {
            let t = t0 + (t1 - t0) * k as f64 / 25.;
            let e = s0.eval(t);
            for cp in 0..4 {
                for axis in 0..3 {
                    let mut d = [0.; 3];
                    d[axis] = h;
                    let mut sp = s0.clone();
                    sp.retract(e.first + cp, d, [0.; 3]);
                    let mut sm = s0.clone();
                    sm.retract(e.first + cp, scale(d, -1.), [0.; 3]);
                    let (ep, em) = (sp.eval(t), sm.eval(t));
                    let dth = scale(log(&mtm(&em.rot, &ep.rot)), 0.5 / h);
                    let dw = scale(sub(ep.omega, em.omega), 0.5 / h);
                    let col = |m: &M3| [m[0][axis], m[1][axis], m[2][axis]];
                    assert!(
                        max_abs(sub(dth, col(&e.d_rot[cp]))) < 1e-6,
                        "rot cp{cp} ax{axis}: {dth:?} vs {:?}",
                        col(&e.d_rot[cp])
                    );
                    assert!(
                        max_abs(sub(dw, col(&e.d_omega[cp]))) < 1e-5,
                        "omega cp{cp} ax{axis}: {dw:?} vs {:?}",
                        col(&e.d_omega[cp])
                    );
                }
            }
        }
    }

    #[test]
    fn push_knot_keeps_existing_trajectory_prefix() {
        let mut s = random_spline(4);
        let (t0, t1) = s.range();
        // Points far enough from the end (≥ 3 spans back) are unaffected by a new knot
        // only after knot positions are final; check continuity and range growth.
        let before = s.pose(t0 + 0.1 * (t1 - t0));
        s.push_knot(t1 + 0.05);
        let after = s.pose(t0 + 0.1 * (t1 - t0));
        assert!(max_abs(log(&mtm(&before.0, &after.0))) < 1e-12);
        assert!((s.end_time() - (t1 + 0.05)).abs() < 1e-12);
    }
}
