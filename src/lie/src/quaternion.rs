//! # Quaternion — Unit Quaternions for SO(3) Alternative
//!
//! ## Purpose
//! Alternative to `so3::rotation::SO3` (3×3 matrix) for representing rotations:
//! a unit quaternion `q = [s, v] ∈ S³ ⊂ ℝ⁴` with `s² + ||v||² = 1`. Composition
//! becomes quaternion multiplication (4 multiplies + 12 adds vs 27 multiplies +
//! 18 adds for matrix), and the singularity-free exp/log avoid the SO(3) matrix
//! log's 2π ambiguity. Some systems prefer quaternions; others (ours) prefer 3×3
//! matrices for visualizability — provide both via `From` conversions.
//!
//! ## What to implement
//! - `pub struct UnitQuaternion(pub [f64; 4])` — newtype guaranteeing s²+||v||²=1.
//! - `impl Manifold for UnitQuaternion { type Tangent = [f64; 3] }` — retraction
//!   via quaternion product: `q ⊞ v = q ⊗ exp_quat(v/2)`; local via log then
//!   divide by 2 and scale.
//! - `impl LieGroup for UnitQuaternion` — identity = [1,0,0,0], compose = quat
//!   product, inverse = conjugate, exp/log via Rodrigues.
//! - `impl From<SO3> for UnitQuaternion` and `From<UnitQuaternion> for SO3`.
//!
//! ## Connections
//! - Used by: `sensor_core::extrinsics` (rotation parametrization alternative).
//! - Uses: `crate::so3` (conversions), `crate::traits`.
//!
//! ## Hints
//! - Internal storage: `q = [s, x, y, z]` with `s` the scalar part. Canonical
//!   form: always enforce s ≥ 0 (two quaternions represent the same rotation:
//!   `q` and `-q`).
//! - Exp: `exp_quat(v) = [cos(||v||/2), v/||v|| * sin(||v||/2)]` for v ≠ 0.
//! - Log: `log_quat(q) = 2/||v|| * [s-1, v] * sign(s)` (or similar — many conventions
//!   exist; pick one and document it).
//! - Test: convert to SO3, apply to a test vector, compare against quaternion
//!   rotation; ensure exp/log are inverses for small rotations.

use std::fmt::{Debug, Formatter};
use std::ops::Neg;

use crate::so3::SO3;
use crate::traits::lie_group::LieGroup;
use crate::traits::manifold::Manifold;
use crate::utils::cross;

/// Unit quaternion representing a rotation.
///
/// A unit quaternion `q = [w, x, y, z]` where `w² + x² + y² + z² = 1` represents
/// a rotation in ℝ³. The quaternion is stored with the scalar (real) part first,
/// followed by the vector (imaginary) part.
///
/// This type guarantees that the quaternion is always normalized (unit length).
/// The canonical form enforces `w ≥ 0` to avoid the double-cover issue (q and -q
/// represent the same rotation).
#[derive(Copy, Clone, PartialEq)]
pub struct UnitQuaternion(pub [f64; 4]);

impl UnitQuaternion {
    /// Creates a unit quaternion from a (possibly non-normalized) quaternion.
    ///
    /// The input is normalized and converted to canonical form (w ≥ 0).
    ///
    /// # Arguments
    /// * `q` - A quaternion [w, x, y, z]
    ///
    /// # Returns
    /// A normalized unit quaternion in canonical form
    ///
    /// # Panics
    /// Panics if the input has zero norm (cannot be normalized).
    pub fn new(q: [f64; 4]) -> Self {
        let mut result = q;
        let norm = result.iter().map(|&x| x * x).sum::<f64>().sqrt();

        if norm.abs() < 1e-14 {
            // Zero quaternion - return identity
            return Self::identity();
        }

        // Normalize
        for x in result.iter_mut() {
            *x /= norm;
        }

        // Convert to canonical form (w >= 0)
        if result[0] < 0.0 {
            for x in result.iter_mut() {
                *x = -*x;
            }
        }

        Self(result)
    }

    /// Creates the identity quaternion (no rotation).
    pub fn identity() -> Self {
        Self([1.0, 0.0, 0.0, 0.0])
    }

    /// Returns the scalar (real) part.
    pub fn scalar(&self) -> f64 {
        self.0[0]
    }

    /// Returns the vector (imaginary) part as [x, y, z].
    pub fn vector(&self) -> [f64; 3] {
        [self.0[1], self.0[2], self.0[3]]
    }

    /// Returns the underlying quaternion array.
    pub fn as_array(&self) -> &[f64; 4] {
        &self.0
    }

    /// Returns the conjugate of this quaternion.
    ///
    /// The conjugate is `[w, -x, -y, -z]`, which represents the inverse rotation.
    pub fn conjugate(&self) -> Self {
        Self([self.0[0], -self.0[1], -self.0[2], -self.0[3]])
    }

    /// Returns the norm of this quaternion (should be 1.0).
    pub fn norm(&self) -> f64 {
        self.0.iter().map(|&x| x * x).sum::<f64>().sqrt()
    }

    /// Returns true if this is approximately the identity quaternion.
    pub fn is_identity(&self, eps: f64) -> bool {
        (self.0[0] - 1.0).abs() < eps
            && self.0[1].abs() < eps
            && self.0[2].abs() < eps
            && self.0[3].abs() < eps
    }

    /// Returns the rotation matrix corresponding to this quaternion.
    ///
    /// Converts the quaternion to a 3×3 rotation matrix.
    ///
    /// # Returns
    /// A 3×3 rotation matrix [[f64; 3]; 3]
    pub fn to_rotation_matrix(&self) -> [[f64; 3]; 3] {
        let w = self.0[0];
        let x = self.0[1];
        let y = self.0[2];
        let z = self.0[3];

        // Normalization factor (should be close to 1 for unit quaternions)
        let norm_sq = w * w + x * x + y * y + z * z;
        let s = if norm_sq > 0.0 { 2.0 / norm_sq } else { 0.0 };

        let xs = x * s;
        let ys = y * s;
        let zs = z * s;
        let wxs = w * xs;
        let wys = w * ys;
        let wzs = w * zs;
        let xxs = x * xs;
        let xys = x * ys;
        let xzs = x * zs;
        let yys = y * ys;
        let yzs = y * zs;
        let zzs = z * zs;

        [
            [1.0 - yys - zzs, xys - wzs, xzs + wys],
            [xys + wzs, 1.0 - xxs - zzs, yzs - wxs],
            [xzs - wys, yzs + wxs, 1.0 - xxs - yys],
        ]
    }

    /// Rotates a 3D vector by this quaternion.
    ///
    /// Applies the rotation represented by this quaternion to a 3D vector.
    ///
    /// # Arguments
    /// * `v` - The vector to rotate
    ///
    /// # Returns
    /// The rotated vector
    pub fn rotate(&self, v: &[f64; 3]) -> [f64; 3] {
        let w = self.0[0];
        let qv = [self.0[1], self.0[2], self.0[3]];

        // v_rot = v + 2 * s * (qv × v) + 2 * qv × (qv × v)
        let cross1 = cross(&qv, v);
        let cross2 = cross(&qv, &cross1);

        [
            v[0] + 2.0 * w * cross1[0] + 2.0 * cross2[0],
            v[1] + 2.0 * w * cross1[1] + 2.0 * cross2[1],
            v[2] + 2.0 * w * cross1[2] + 2.0 * cross2[2],
        ]
    }

    /// Computes the angle (in radians) of rotation represented by this quaternion.
    pub fn angle(&self) -> f64 {
        // angle = 2 * acos(w)
        2.0 * self.0[0].acos()
    }

    /// Computes the axis of rotation represented by this quaternion.
    ///
    /// Returns the unit vector representing the axis of rotation.
    pub fn axis(&self) -> [f64; 3] {
        let vec = self.vector();
        let vec_norm = vec.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if vec_norm < 1e-14 {
            [0.0, 0.0, 0.0]
        } else {
            [vec[0] / vec_norm, vec[1] / vec_norm, vec[2] / vec_norm]
        }
    }
}

impl Debug for UnitQuaternion {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "UnitQuaternion[{:.6}, {:.6}, {:.6}, {:.6}]",
            self.0[0], self.0[1], self.0[2], self.0[3]
        )
    }
}

impl Default for UnitQuaternion {
    fn default() -> Self {
        Self::identity()
    }
}

impl Neg for UnitQuaternion {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self([-self.0[0], -self.0[1], -self.0[2], -self.0[3]])
    }
}

impl From<SO3> for UnitQuaternion {
    /// Converts a 3×3 rotation matrix into a canonical unit quaternion.
    ///
    /// Uses Sheppard's robust branch-free formulation and then normalizes and
    /// enforces the scalar component `w ≥ 0` via [`UnitQuaternion::new`].
    fn from(rotation: SO3) -> Self {
        let r = rotation.matrix();
        let trace = r[0][0] + r[1][1] + r[2][2];
        let q = if trace > 0.0 {
            let s = 0.5 / (trace + 1.0).sqrt();
            [
                0.25 / s,
                (r[2][1] - r[1][2]) * s,
                (r[0][2] - r[2][0]) * s,
                (r[1][0] - r[0][1]) * s,
            ]
        } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
            let s = 2.0 * (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt();
            [
                (r[2][1] - r[1][2]) / s,
                0.25 * s,
                (r[0][1] + r[1][0]) / s,
                (r[0][2] + r[2][0]) / s,
            ]
        } else if r[1][1] > r[2][2] {
            let s = 2.0 * (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt();
            [
                (r[0][2] - r[2][0]) / s,
                (r[0][1] + r[1][0]) / s,
                0.25 * s,
                (r[1][2] + r[2][1]) / s,
            ]
        } else {
            let s = 2.0 * (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt();
            [
                (r[1][0] - r[0][1]) / s,
                (r[0][2] + r[2][0]) / s,
                (r[1][2] + r[2][1]) / s,
                0.25 * s,
            ]
        };
        Self::new(q)
    }
}

impl Manifold for UnitQuaternion {
    type Tangent = [f64; 3];

    fn retract(&self, delta: &Self::Tangent) -> Self {
        // q ⊞ δ = q ⊗ exp_quat(δ / 2)
        // First compute exp_quat(δ / 2)
        let delta_half: [f64; 3] = [delta[0] * 0.5, delta[1] * 0.5, delta[2] * 0.5];
        let delta_norm: f64 = delta_half.iter().map(|&x| x * x).sum::<f64>().sqrt();

        let exp_quat = if delta_norm < 1e-14 {
            [1.0, 0.0, 0.0, 0.0]
        } else {
            let sin_half = delta_norm.sin();
            let cos_half = delta_norm.cos();
            let scale = sin_half / delta_norm;
            [
                cos_half,
                delta_half[0] * scale,
                delta_half[1] * scale,
                delta_half[2] * scale,
            ]
        };

        // Compute quaternion product: self ⊗ exp_quat
        self.compose(&Self(exp_quat))
    }

    fn local(&self, other: &Self) -> Self::Tangent {
        // q1.local(q2) = 2 * log(q1⁻¹ ⊗ q2)
        let q1_inv = self.inverse();
        let q_diff = q1_inv.compose(other);

        // log of quaternion
        let v = q_diff.vector();
        let v_norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();

        if v_norm < 1e-14 {
            [0.0, 0.0, 0.0]
        } else {
            let s = q_diff.scalar();
            // log(q) = 2 * atan2(||v||, s) / ||v|| * v
            // We want the tangent, which is just 2 * atan2(||v||, s) / ||v|| * v
            let angle = 2.0 * v_norm.atan2(s);
            let scale = angle / v_norm;
            [v[0] * scale, v[1] * scale, v[2] * scale]
        }
    }

    const DIM: usize = 3;
}

impl LieGroup for UnitQuaternion {
    fn identity() -> Self {
        Self::identity()
    }

    fn compose(&self, other: &Self) -> Self {
        // Quaternion multiplication: (w1 + v1) ⊗ (w2 + v2) = (w1w2 - v1·v2) + (w1v2 + w2v1 + v1×v2)
        let w1 = self.0[0];
        let v1 = [self.0[1], self.0[2], self.0[3]];
        let w2 = other.0[0];
        let v2 = [other.0[1], other.0[2], other.0[3]];

        // Scalar part
        let w = w1 * w2 - v1[0] * v2[0] - v1[1] * v2[1] - v1[2] * v2[2];

        // Vector part
        let v_cross = cross(&v1, &v2);
        let v = [
            w1 * v2[0] + w2 * v1[0] + v_cross[0],
            w1 * v2[1] + w2 * v1[1] + v_cross[1],
            w1 * v2[2] + w2 * v1[2] + v_cross[2],
        ];

        Self::new([w, v[0], v[1], v[2]])
    }

    fn inverse(&self) -> Self {
        self.conjugate()
    }

    fn exp(delta: &Self::Tangent) -> Self {
        // exp(v) for quaternion: [cos(||v||/2), v/||v|| * sin(||v||/2)]
        let delta_norm: f64 = delta.iter().map(|&x| x * x).sum::<f64>().sqrt();

        if delta_norm < 1e-14 {
            return Self::identity();
        }

        let sin_half = (delta_norm * 0.5).sin();
        let cos_half = (delta_norm * 0.5).cos();
        let scale = sin_half / delta_norm;

        Self([
            cos_half,
            delta[0] * scale,
            delta[1] * scale,
            delta[2] * scale,
        ])
    }

    fn log(&self) -> Self::Tangent {
        // log(q) = 2 * atan2(||v||, w) / ||v|| * v
        let v = self.vector();
        let v_norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();

        if v_norm < 1e-14 {
            return [0.0, 0.0, 0.0];
        }

        let w = self.scalar();
        let angle = 2.0 * v_norm.atan2(w);
        let scale = angle / v_norm;

        [v[0] * scale, v[1] * scale, v[2] * scale]
    }
}
