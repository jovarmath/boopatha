//! # `SE3` — Rigid Transform Type, Composition and Point Action
//!
//! ## Purpose
//! The concrete pose type: a rotation `R ∈ SO(3)` paired with a translation `t ∈ ℝ³`,
//! representing the homogeneous transform `T = [R t; 0 1]`. This is the state type of
//! the continuous-time trajectory's control points and of every pose variable in the
//! factor graph.
//!
//! ## What to implement
//! - `pub struct SE3 { rot: SO3, trans: [f64; 3] }`.
//! - Constructors: `identity()`, `from_parts(rot, trans)`, `from_matrix(m4x4)` and
//!   accessors `rotation()`, `translation()`.
//! - `fn compose(&self, other: &SE3) -> SE3;` — `(R₁R₂, R₁t₂ + t₁)`.
//! - `fn inverse(&self) -> SE3;` — `(Rᵀ, −Rᵀt)`.
//! - `fn act(&self, p: &[f64; 3]) -> [f64; 3];` — `R·p + t` (transform a point;
//!   this is what LiDAR deskewing applies to every raw point).
//! - `fn matrix(&self) -> [[f64; 4]; 4];` — homogeneous matrix for I/O and debugging.
//! - `impl Manifold for SE3` (DIM = 6, retract = `self ∘ exp(δ)`) and
//!   `impl LieGroup for SE3` delegating exp/log to `crate::se3::exp_log` and
//!   adjoint to `crate::se3::jacobians`.
//!
//! ## Connections
//! - Uses: `crate::so3::rotation::SO3` (rotation part), `crate::se3::exp_log`
//!   (retract/local), `crate::se3::jacobians` (adjoint),
//!   `crate::traits::{manifold::Manifold, lie_group::LieGroup}`.
//! - Used by: `trajectory::split_spline` (pose assembly), `trajectory::continuous`
//!   (return type of `pose(t)`), `sensor_core` extrinsics, `lidar` deskewing.
//!
//! ## Hints
//! - The 6×6 adjoint: `Ad_T = [R, t^·R; 0, R]` (for `[ρ, φ]` ordering) — implement in
//!   `se3::jacobians` but sanity-check here via `T ∘ exp(δ) == exp(Ad_T · δ) ∘ T`.
//! - Unit tests: `T.compose(T.inverse()) == identity`; `act` agrees with the 4×4
//!   homogeneous matrix product; composing a pure rotation with a pure translation in
//!   both orders gives the expected (different!) results.

use std::fmt::{Debug, Formatter};

use crate::se3::exp_log::{exp, log};
use crate::so3::rotation::SO3;
use crate::traits::lie_group::LieGroup;
use crate::traits::manifold::Manifold;

/// Rigid transformation in 3D (rotation + translation).
///
/// SE(3) is the special Euclidean group in 3D, representing rigid body
/// transformations. Each element consists of a rotation (SO(3)) and a translation
/// vector.
///
/// The transformation is represented as:
/// T(p) = R * p + t
/// where R is a 3×3 rotation matrix and t is a 3D translation vector.
///
/// In homogeneous coordinates:
/// ```text
/// [ R  t ]
/// [ 0  1 ]
/// ```
#[derive(Copy, Clone)]
pub struct SE3 {
    /// The rotation component (SO(3))
    pub rot: SO3,
    /// The translation component (ℝ³)
    pub trans: [f64; 3],
}

impl SE3 {
    /// Creates the identity transformation (no rotation, no translation).
    pub fn identity() -> Self {
        Self {
            rot: SO3::identity(),
            trans: [0.0, 0.0, 0.0],
        }
    }

    /// Creates an SE3 from rotation and translation components.
    ///
    /// # Arguments
    /// * `rot` - The rotation component
    /// * `trans` - The translation component
    pub fn from_parts(rot: SO3, trans: [f64; 3]) -> Self {
        Self { rot, trans }
    }

    /// Creates an SE3 from a 4×4 homogeneous transformation matrix.
    ///
    /// # Arguments
    /// * `matrix` - A 4×4 matrix in homogeneous coordinates
    ///
    /// # Returns
    /// An SE3 if the matrix is valid, or None if it's not a valid rigid transformation
    pub fn from_matrix(matrix: [[f64; 4]; 4]) -> Option<Self> {
        // Extract rotation (upper-left 3×3)
        let rot_matrix = [
            [matrix[0][0], matrix[0][1], matrix[0][2]],
            [matrix[1][0], matrix[1][1], matrix[1][2]],
            [matrix[2][0], matrix[2][1], matrix[2][2]],
        ];

        let rot = SO3::from_matrix(rot_matrix)?;

        // Extract translation (upper-right 3×1)
        let trans = [matrix[0][3], matrix[1][3], matrix[2][3]];

        // Check bottom row is [0, 0, 0, 1]
        if matrix[3][0].abs() > 1e-10
            || matrix[3][1].abs() > 1e-10
            || matrix[3][2].abs() > 1e-10
            || (matrix[3][3] - 1.0).abs() > 1e-10
        {
            return None;
        }

        Some(Self { rot, trans })
    }

    /// Creates a pure translation transformation.
    ///
    /// # Arguments
    /// * `trans` - The translation vector
    pub fn from_translation(trans: [f64; 3]) -> Self {
        Self {
            rot: SO3::identity(),
            trans,
        }
    }

    /// Returns the rotation component.
    pub fn rotation(&self) -> &SO3 {
        &self.rot
    }

    /// Returns the translation component.
    pub fn translation(&self) -> &[f64; 3] {
        &self.trans
    }

    /// Returns the transformation as a 4×4 homogeneous matrix.
    pub fn matrix(&self) -> [[f64; 4]; 4] {
        [
            [
                self.rot.0[0][0],
                self.rot.0[0][1],
                self.rot.0[0][2],
                self.trans[0],
            ],
            [
                self.rot.0[1][0],
                self.rot.0[1][1],
                self.rot.0[1][2],
                self.trans[1],
            ],
            [
                self.rot.0[2][0],
                self.rot.0[2][1],
                self.rot.0[2][2],
                self.trans[2],
            ],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    /// Applies this transformation to a 3D point.
    ///
    /// Computes T(p) = R * p + t
    ///
    /// # Arguments
    /// * `p` - The point to transform
    ///
    /// # Returns
    /// The transformed point
    pub fn act(&self, p: &[f64; 3]) -> [f64; 3] {
        let rotated = self.rot.act(p);
        [
            rotated[0] + self.trans[0],
            rotated[1] + self.trans[1],
            rotated[2] + self.trans[2],
        ]
    }

    /// Composes this transformation with another.
    ///
    /// Computes T1 ∘ T2 = (R1 * R2, R1 * t2 + t1)
    ///
    /// # Arguments
    /// * `other` - The transformation to compose with
    ///
    /// # Returns
    /// The composed transformation
    pub fn compose(&self, other: &Self) -> Self {
        let rot = self.rot.compose(&other.rot);
        let other_rot_trans = self.rot.act(&other.trans);
        let trans = [
            self.trans[0] + other_rot_trans[0],
            self.trans[1] + other_rot_trans[1],
            self.trans[2] + other_rot_trans[2],
        ];
        Self { rot, trans }
    }

    /// Returns the inverse of this transformation.
    ///
    /// Computes T⁻¹ = (Rᵀ, -Rᵀ * t)
    pub fn inverse(&self) -> Self {
        let rot_inv = self.rot.inverse();
        let neg_trans = rot_inv.act(&[-self.trans[0], -self.trans[1], -self.trans[2]]);
        Self {
            rot: rot_inv,
            trans: [neg_trans[0], neg_trans[1], neg_trans[2]],
        }
    }

    /// Returns true if this is approximately the identity transformation.
    pub fn is_identity(&self, eps: f64) -> bool {
        self.rot.is_identity(eps)
            && self.trans[0].abs() < eps
            && self.trans[1].abs() < eps
            && self.trans[2].abs() < eps
    }
}

impl Debug for SE3 {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "SE3[\
"
        )?;
        write!(f, "  R = {}", self.rot)?;
        writeln!(
            f,
            "  t = [{:.6}, {:.6}, {:.6}]",
            self.trans[0], self.trans[1], self.trans[2]
        )?;
        write!(f, "]")
    }
}

impl Default for SE3 {
    fn default() -> Self {
        Self::identity()
    }
}

impl PartialEq for SE3 {
    fn eq(&self, other: &Self) -> bool {
        self.rot == other.rot
            && (self.trans[0] - other.trans[0]).abs() < 1e-10
            && (self.trans[1] - other.trans[1]).abs() < 1e-10
            && (self.trans[2] - other.trans[2]).abs() < 1e-10
    }
}

impl Manifold for SE3 {
    type Tangent = [f64; 6]; // [ρ, φ] where ρ is translation, φ is rotation

    fn retract(&self, delta: &Self::Tangent) -> Self {
        // T ⊞ δ = T ∘ exp(δ)
        // where δ = [ρ, φ] and exp(δ) is the SE(3) exponential
        let exp_delta = exp(delta);
        self.compose(&exp_delta)
    }

    fn local(&self, other: &Self) -> Self::Tangent {
        // T1.local(T2) = log(T1⁻¹ ∘ T2)
        let t1_inv = self.inverse();
        let t_diff = t1_inv.compose(other);
        log(&t_diff)
    }

    const DIM: usize = 6;
}

impl LieGroup for SE3 {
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
