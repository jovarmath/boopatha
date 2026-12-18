//! Allocation-free 3-vector / 3×3 helpers used in hot factor loops.
#![allow(dead_code)]
use lie::{SO3, so3};

pub type V3 = [f64; 3];
pub type M3 = [[f64; 3]; 3];

pub const I3: M3 = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
pub const Z3: M3 = [[0.; 3]; 3];

#[inline]
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
#[inline]
pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
pub fn skew(v: V3) -> M3 {
    [[0., -v[2], v[1]], [v[2], 0., -v[0]], [-v[1], v[0], 0.]]
}
#[inline]
pub fn mv(m: &M3, v: V3) -> V3 {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}
/// `mᵀ v`
#[inline]
pub fn mtv(m: &M3, v: V3) -> V3 {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}
#[inline]
pub fn mm(a: &M3, b: &M3) -> M3 {
    let mut r = Z3;
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    r
}
#[inline]
pub fn tr(a: &M3) -> M3 {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}
/// `aᵀ b`
#[inline]
pub fn mtm(a: &M3, b: &M3) -> M3 {
    mm(&tr(a), b)
}
#[inline]
pub fn madd(a: &M3, b: &M3) -> M3 {
    let mut r = *a;
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] += b[i][j];
        }
    }
    r
}
#[inline]
pub fn msub(a: &M3, b: &M3) -> M3 {
    let mut r = *a;
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] -= b[i][j];
        }
    }
    r
}
#[inline]
pub fn mscale(a: &M3, s: f64) -> M3 {
    let mut r = *a;
    for row in &mut r {
        for v in row {
            *v *= s;
        }
    }
    r
}

/// Rodrigues exponential.
#[inline]
pub fn exp(phi: V3) -> M3 {
    let t2 = dot(phi, phi);
    let k = skew(phi);
    let k2 = mm(&k, &k);
    let (a, b) = if t2 < 1e-12 {
        (1. - t2 / 6., 0.5 - t2 / 24.)
    } else {
        let t = t2.sqrt();
        (t.sin() / t, (1. - t.cos()) / t2)
    };
    madd(&madd(&I3, &mscale(&k, a)), &mscale(&k2, b))
}
#[inline]
pub fn log(r: &M3) -> V3 {
    so3::exp_log::log(&SO3::from_matrix_unchecked(*r))
}
/// Right Jacobian `Jr(φ) = I − (1−cosθ)/θ² φ^ + (θ−sinθ)/θ³ φ^²`.
#[inline]
pub fn jr(phi: V3) -> M3 {
    let t2 = dot(phi, phi);
    let k = skew(phi);
    let k2 = mm(&k, &k);
    let (a, b) = if t2 < 1e-10 {
        (0.5 - t2 / 24., 1. / 6. - t2 / 120.)
    } else {
        let t = t2.sqrt();
        ((1. - t.cos()) / t2, (t - t.sin()) / (t2 * t))
    };
    madd(&msub(&I3, &mscale(&k, a)), &mscale(&k2, b))
}
#[inline]
fn jinv_coeff(t2: f64) -> f64 {
    if t2 < 1e-10 {
        1. / 12. + t2 / 720.
    } else {
        let t = t2.sqrt();
        1. / t2 - (1. + t.cos()) / (2. * t * t.sin())
    }
}
/// `Jr⁻¹(φ) = I + ½φ^ + c φ^²`
#[inline]
pub fn jr_inv(phi: V3) -> M3 {
    let k = skew(phi);
    let k2 = mm(&k, &k);
    madd(
        &madd(&I3, &mscale(&k, 0.5)),
        &mscale(&k2, jinv_coeff(dot(phi, phi))),
    )
}
/// `Jl⁻¹(φ) = I − ½φ^ + c φ^²`
#[inline]
pub fn jl_inv(phi: V3) -> M3 {
    let k = skew(phi);
    let k2 = mm(&k, &k);
    madd(
        &msub(&I3, &mscale(&k, 0.5)),
        &mscale(&k2, jinv_coeff(dot(phi, phi))),
    )
}
/// Right retraction `R · Exp(δ)`, re-orthonormalized.
#[inline]
pub fn retract(r: &M3, delta: V3) -> M3 {
    orthonormalize(&mm(r, &exp(delta)))
}
pub fn orthonormalize(r: &M3) -> M3 {
    // Gram–Schmidt on rows keeps drift from repeated retractions bounded.
    let x = r[0];
    let nx = norm(x);
    let x = scale(x, 1. / nx);
    let y = sub(r[1], scale(x, dot(x, r[1])));
    let y = scale(y, 1. / norm(y));
    let z = cross(x, y);
    [x, y, z]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn log_inverts_exp_at_all_angles() {
        let mut worst = (0., 0.);
        for i in 0..2000 {
            let a = i as f64 * 0.37;
            let axis = [a.sin(), (1.3 * a).cos(), (0.7 * a).sin() + 0.2];
            let axis = scale(axis, 1. / norm(axis));
            let angle = std::f64::consts::PI * (i as f64 / 2000.).sqrt() * 0.99999;
            let r = exp(scale(axis, angle));
            let back = exp(log(&r));
            let err = (0..3)
                .flat_map(|i| (0..3).map(move |j| (i, j)))
                .map(|(i, j)| (r[i][j] - back[i][j]).abs())
                .fold(0., f64::max);
            if err > worst.0 {
                worst = (err, angle);
            }
        }
        assert!(worst.0 < 1e-9, "worst {:?}", worst);
    }
}
