//! # `SO3` — Rotation Type, Composition and Point Action
//!
//! ## Purpose
//! The concrete rotation type: a 3×3 orthogonal matrix with determinant 1, stored
//! as `[[f64; 3]; 3]`. This is the state type of the rotation component of every
//! pose in the continuous-time trajectory and of every rotation variable in the
//! factor graph.
//!
//! ## What to implement
//! - `pub struct SO3(pub [[f64; 3]; 3])` — newtype for 3×3 rotation matrix.
//! - Constructors: `identity()`, `from_matrix(m)` (asserts orthogonality),
//!   `from_axis_angle(axis, angle)`, `from_euler_angles(roll, pitch, yaw)`.
//! - Accessors: `matrix()`, `transpose()`, `det()` (debug).
//! - `fn compose(&self, other: &SO3) -> SO3;` — matrix multiplication.
//! - `fn inverse(&self) -> SO3;` — transpose for orthogonal matrices.
//! - `fn act(&self, p: &[f64; 3]) -> [f64; 3];` — `R·p` (rotate a point).
//! - `impl Manifold for SO3` (DIM = 3, retract via exp/log) and
//!   `impl LieGroup for SO3` with exp/log in `so3::exp_log` and adjoint in
//!   `so3::jacobians`.
//!
//! ## Connections
//! - Uses: `crate::so3::exp_log` (retract/local), `crate::so3::jacobians`
//!   (adjoint), `crate::traits::{manifold::Manifold, lie_group::LieGroup}`.
//! - Used by: `crate::se3::pose` (rotation part), `crate::quaternion`
//!   (conversions), `trajectory::split_spline` (control-point type), `sensor_core`
//!   extrinsics, `lidar` deskewing.
//!
//! ## Hints
//! - The most frequently called method in the entire codebase is `SO3::act` —
//!   LiDAR deskewing applies it to every raw point. Optimize it (inline, no heap
//!   allocations).
//! - Always validate orthogonality and unit determinant in constructors; trust
//!   `retract`/`compose`/`inverse` to preserve the constraint.
//! - Test idea: `R.compose(R.inverse()) == identity`; `R.act(p).norm() == p.norm()`;
//!   composing rotations in different orders gives different results.

use std::fmt::{Debug, Display, Formatter};

use crate::so3::exp_log::{exp, log};
use crate::traits::lie_group::LieGroup;
use crate::traits::manifold::Manifold;
use crate::utils::skew;

/// Type alias for 3×3 matrices.
pub type Matrix3 = [[f64; 3]; 3];

/// Small constant for numerical tolerance.
pub const EPS: f64 = 1e-10;

/// Rotation in 3D represented by a 3×3 orthogonal matrix with determinant 1.
///
/// This is the primary rotation representation used throughout the codebase.
/// It provides efficient composition (matrix multiplication) and point transformation.
#[derive(Copy, Clone)]
pub struct SO3(pub Matrix3);

impl SO3 {
    /// Creates the identity rotation (no rotation).
    pub fn identity() -> Self {
        Self([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    }

    /// Creates an SO3 from a 3×3 matrix.
    ///
    /// # Arguments
    /// * `matrix` - A 3×3 matrix that should be orthogonal with determinant 1
    ///
    /// # Returns
    /// An SO3 if the matrix is valid, or None if it's not a valid rotation matrix
    ///
    /// # Note
    /// This performs validation. For trusted matrices (e.g., from exp/log),
    /// use `new_unchecked` for better performance.
    pub fn from_matrix(matrix: Matrix3) -> Option<Self> {
        let so3 = Self(matrix);
        if so3.is_valid(EPS) { Some(so3) } else { None }
    }

    /// Creates an SO3 from a 3×3 matrix without validation.
    ///
    /// # Arguments
    /// * `matrix` - A 3×3 matrix (assumed to be a valid rotation matrix)
    ///
    /// # Safety
    /// The caller must ensure the matrix is orthogonal with determinant 1.
    pub fn from_matrix_unchecked(matrix: Matrix3) -> Self {
        Self(matrix)
    }

    /// Creates an SO3 from an axis-angle representation.
    ///
    /// # Arguments
    /// * `axis` - The axis of rotation (unit vector)
    /// * `angle` - The angle of rotation in radians
    ///
    /// # Returns
    /// The corresponding rotation matrix
    pub fn from_axis_angle(axis: [f64; 3], angle: f64) -> Self {
        // Rodrigues' rotation formula: R = I + sin(θ)K + (1-cos(θ))K²
        // where K is the skew-symmetric matrix of the normalized axis

        // Normalize the axis
        let axis_norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let normalized_axis = if axis_norm > 1e-12 {
            [
                axis[0] / axis_norm,
                axis[1] / axis_norm,
                axis[2] / axis_norm,
            ]
        } else {
            // If axis is zero, return identity
            return Self([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        };

        let k = skew(&normalized_axis);

        // Compute K² = K * K
        let mut k_sq = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                k_sq[i][j] = k[i][0] * k[0][j] + k[i][1] * k[1][j] + k[i][2] * k[2][j];
            }
        }

        let cos_theta = angle.cos();
        let sin_theta = angle.sin();
        let one_minus_cos = 1.0 - cos_theta;

        // Build R = I + sin(θ)K + (1-cos(θ))K²
        let mut r = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let ij = if i == j { 1.0 } else { 0.0 };
                r[i][j] = ij + sin_theta * k[i][j] + one_minus_cos * k_sq[i][j];
            }
        }

        Self(r)
    }

    /// Creates an SO3 from Euler angles (roll, pitch, yaw) in radians.
    ///
    /// Uses the ZYX convention (yaw-pitch-roll, intrinsic rotations):
    /// R = Rz(yaw) * Ry(pitch) * Rx(roll)
    ///
    /// # Arguments
    /// * `roll` - Rotation about x-axis in radians
    /// * `pitch` - Rotation about y-axis in radians
    /// * `yaw` - Rotation about z-axis in radians
    pub fn from_euler_angles(roll: f64, pitch: f64, yaw: f64) -> Self {
        let rx = Self::rotation_x(roll);
        let ry = Self::rotation_y(pitch);
        let rz = Self::rotation_z(yaw);

        // R = Rz * Ry * Rx (ZYX intrinsic)
        rz.compose(&ry).compose(&rx)
    }

    /// Returns a rotation matrix about the x-axis.
    pub fn rotation_x(angle: f64) -> Self {
        let c = angle.cos();
        let s = angle.sin();
        Self([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    }

    /// Returns a rotation matrix about the y-axis.
    pub fn rotation_y(angle: f64) -> Self {
        let c = angle.cos();
        let s = angle.sin();
        Self([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    }

    /// Returns a rotation matrix about the z-axis.
    pub fn rotation_z(angle: f64) -> Self {
        let c = angle.cos();
        let s = angle.sin();
        Self([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    }

    /// Returns the underlying matrix.
    pub fn matrix(&self) -> &Matrix3 {
        &self.0
    }

    /// Returns the transpose of this rotation matrix.
    ///
    /// For rotation matrices, the transpose is equal to the inverse.
    pub fn transpose(&self) -> Self {
        Self(std::array::from_fn(|i| {
            std::array::from_fn(|j| self.0[j][i])
        }))
    }

    /// Returns the inverse of this rotation.
    ///
    /// For rotation matrices, the inverse is equal to the transpose.
    pub fn inverse(&self) -> Self {
        self.transpose()
    }

    /// Applies this rotation to a 3D point.
    ///
    /// Computes `R * p` (matrix-vector multiplication).
    ///
    /// # Arguments
    /// * `p` - The point to rotate
    ///
    /// # Returns
    /// The rotated point
    pub fn act(&self, p: &[f64; 3]) -> [f64; 3] {
        [
            self.0[0][0] * p[0] + self.0[0][1] * p[1] + self.0[0][2] * p[2],
            self.0[1][0] * p[0] + self.0[1][1] * p[1] + self.0[1][2] * p[2],
            self.0[2][0] * p[0] + self.0[2][1] * p[1] + self.0[2][2] * p[2],
        ]
    }

    /// Composes this rotation with another.
    ///
    /// Computes `self * other` (matrix multiplication).
    ///
    /// # Arguments
    /// * `other` - The rotation to compose with
    ///
    /// # Returns
    /// The composed rotation
    pub fn compose(&self, other: &Self) -> Self {
        Self(std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..3).map(|k| self.0[i][k] * other.0[k][j]).sum())
        }))
    }

    /// Returns the trace of this matrix.
    pub fn trace(&self) -> f64 {
        self.0[0][0] + self.0[1][1] + self.0[2][2]
    }

    /// Returns the determinant of this matrix.
    ///
    /// For a valid rotation matrix, this should be 1.0.
    pub fn det(&self) -> f64 {
        self.0[0][0] * (self.0[1][1] * self.0[2][2] - self.0[1][2] * self.0[2][1])
            - self.0[0][1] * (self.0[1][0] * self.0[2][2] - self.0[1][2] * self.0[2][0])
            + self.0[0][2] * (self.0[1][0] * self.0[2][1] - self.0[1][1] * self.0[2][0])
    }

    /// Returns true if this is a valid rotation matrix (orthogonal with det = 1).
    pub fn is_valid(&self, eps: f64) -> bool {
        // Check determinant
        if (self.det() - 1.0).abs() > eps {
            return false;
        }

        // Check orthogonality: R^T * R = I
        // We check that each row and column has unit norm and that rows are orthogonal
        for i in 0..3 {
            let row_norm_sq = self.0[i][0] * self.0[i][0]
                + self.0[i][1] * self.0[i][1]
                + self.0[i][2] * self.0[i][2];
            if (row_norm_sq - 1.0).abs() > eps {
                return false;
            }
        }

        // Check row orthogonality
        for i in 0..3 {
            for j in (i + 1)..3 {
                let dot = self.0[i][0] * self.0[j][0]
                    + self.0[i][1] * self.0[j][1]
                    + self.0[i][2] * self.0[j][2];
                if dot.abs() > eps {
                    return false;
                }
            }
        }

        true
    }

    /// Returns true if this is approximately the identity rotation.
    pub fn is_identity(&self, eps: f64) -> bool {
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                if (self.0[i][j] - expected).abs() > eps {
                    return false;
                }
            }
        }
        true
    }

    /// Returns the rotation angle (in radians).
    ///
    /// Uses the formula: θ = arccos((trace(R) - 1) / 2)
    pub fn angle(&self) -> f64 {
        ((self.trace() - 1.0) / 2.0).clamp(-1.0, 1.0).acos()
    }

    /// Returns the axis of rotation.
    ///
    /// Returns a unit vector representing the axis of rotation.
    pub fn axis(&self) -> [f64; 3] {
        // For small angles, use the skew-symmetric part
        // K = (R - R^T) / 2
        let k = [
            (self.0[2][1] - self.0[1][2]) / 2.0,
            (self.0[0][2] - self.0[2][0]) / 2.0,
            (self.0[1][0] - self.0[0][1]) / 2.0,
        ];

        let k_norm = k.iter().map(|&x| x * x).sum::<f64>().sqrt();

        if k_norm < EPS {
            // Small rotation - return a default axis
            [1.0, 0.0, 0.0]
        } else {
            [k[0] / k_norm, k[1] / k_norm, k[2] / k_norm]
        }
    }
}

impl Debug for SO3 {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "SO3[\
"
        )?;
        for i in 0..3 {
            write!(
                f,
                "  [{:.6}, {:.6}, {:.6}]",
                self.0[i][0], self.0[i][1], self.0[i][2]
            )?;
            if i < 2 {
                write!(
                    f,
                    ",\
"
                )?;
            }
        }
        write!(f, "\\n]")
    }
}

impl Display for SO3 {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "SO3[\
"
        )?;
        for i in 0..3 {
            write!(
                f,
                "  [{:.6}, {:.6}, {:.6}]",
                self.0[i][0], self.0[i][1], self.0[i][2]
            )?;
            if i < 2 {
                write!(
                    f,
                    ",\
"
                )?;
            }
        }
        write!(f, "\\n]")
    }
}

impl Default for SO3 {
    fn default() -> Self {
        Self::identity()
    }
}

impl PartialEq for SO3 {
    fn eq(&self, other: &Self) -> bool {
        for i in 0..3 {
            for j in 0..3 {
                if (self.0[i][j] - other.0[i][j]).abs() > EPS {
                    return false;
                }
            }
        }
        true
    }
}

impl Manifold for SO3 {
    type Tangent = [f64; 3];

    fn retract(&self, delta: &Self::Tangent) -> Self {
        // R ⊞ δ = R * exp(δ^)
        // where δ^ is the skew-symmetric matrix of δ
        let exp_delta = exp(delta);
        self.compose(&exp_delta)
    }

    fn local(&self, other: &Self) -> Self::Tangent {
        // R1.local(R2) = log(R1^T * R2)
        let r1_inv = self.inverse();
        let r_diff = r1_inv.compose(other);
        log(&r_diff)
    }

    const DIM: usize = 3;
}

impl LieGroup for SO3 {
    fn identity() -> Self {
        Self::identity()
    }

    fn compose(&self, other: &Self) -> Self {
        self.compose(other)
    }

    fn inverse(&self) -> Self {
        self.inverse()
    }

    fn exp(delta: &Self::Tangent) -> Self {
        exp(delta)
    }

    fn log(&self) -> Self::Tangent {
        log(self)
    }
}
