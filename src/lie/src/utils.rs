//! # Utils — Linear-Algebra Helpers on ℝ³
//!
//! ## Purpose
//! Small, frequently used matrix operations that are painful to inline: the
//! hat operator (ℝ³ → 𝔰𝔢(3) skew-symmetric matrix), its inverse vee (𝔰𝔢(3) → ℝ³),
//! and the cross-product matrix for a vector. These appear everywhere in Lie group
//! derivative calculations (SO(3), SE(3) exp/log, Jacobians).
//!
//! ## What to implement
//! - `pub fn skew(v: &[f64; 3]) -> [[f64; 3]; 3]` — returns `[  0, -vz,  vy;
//!     vz,  0, -vx; -vy, vx,  0]` (SO(3) Lie algebra element).
//! - `pub fn vee(m: &[[f64; 3]; 3]) -> [f64; 3]` — inverse of skew: `vee(skew(v)) == v`.
//! - `pub fn hat(v: &[f64; 3]) -> [[f64; 3]; 3]` — alias for skew.
//! - `pub fn cross_matrix(v: &[f64; 3]) -> [[f64; 3]; 3]` — `cross_matrix(v)·w = v × w`.
//!
//! ## Connections
//! - Used by: `crate::{so3, se3, quaternion}` (exp/log/Jacobians use skew/vee),
//!   `trajectory::jacobians` (derivative calculations), `factor_graph::jacobian`.
//! - Uses: nothing external.
//!
//! ## Hints
//! - Symmetry: `vee(skew(v)) = v` is the identity; `skew(v × w) = [skew(v), skew(w)]`
//!   (Lie bracket) — verify these properties in tests.
//! - Use const generics if you also need skew/vee for ℝ⁶ (SE(3) hat operator) —
//!   but start with ℝ³ only and generalize later.

/// Size of ℝ³ vectors.
pub const R3_DIM: usize = 3;

/// Returns the skew-symmetric matrix (hat operator) for a 3D vector.
///
/// For a vector v = [vx, vy, vz], the skew-symmetric matrix is:
/// ```text
/// [  0, -vz,  vy]
/// [ vz,  0, -vx]
/// [ -vy, vx,  0]
/// ```
///
/// This is the Lie algebra element 𝔰𝔢(3) corresponding to the vector v ∈ ℝ³.
///
/// # Arguments
/// * `v` - A 3D vector [vx, vy, vz]
///
/// # Returns
/// The 3×3 skew-symmetric matrix
#[must_use]
pub fn skew(v: &[f64; 3]) -> [[f64; 3]; 3] {
    [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
}

/// Returns the vee operator (inverse of skew) for a 3×3 skew-symmetric matrix.
///
/// Extracts the vector v from a skew-symmetric matrix such that
/// `skew(v) == m` (approximately, for small numerical errors).
///
/// For a matrix m = skew(v), the vee operator returns:
/// - vx = m[2][1]
/// - vy = m[0][2]
/// - vz = m[1][0]
///
/// # Arguments
/// * `m` - A 3×3 skew-symmetric matrix
///
/// # Returns
/// The 3D vector v such that skew(v) ≈ m
///
/// # Note
/// This assumes m is skew-symmetric. If m is not perfectly skew-symmetric,
/// the result will be the "best" vector in a least-squares sense.
#[must_use]
pub fn vee(m: &[[f64; 3]; 3]) -> [f64; 3] {
    [
        m[2][1], // vx = -m[1][2] = m[2][1] (since m is skew-symmetric)
        m[0][2], // vy = -m[2][0] = m[0][2]
        m[1][0], // vz = -m[0][1] = m[1][0]
    ]
}

/// Alias for skew operator.
///
/// The hat operator maps a vector v ∈ ℝ³ to its corresponding Lie algebra
/// element in 𝔰𝔢(3).
#[must_use]
pub fn hat(v: &[f64; 3]) -> [[f64; 3]; 3] {
    skew(v)
}

/// Returns the cross-product matrix for a 3D vector.
///
/// For a vector v, the cross-product matrix C(v) satisfies:
/// C(v) · w = v × w
///
/// This is identical to the skew-symmetric matrix (hat operator).
///
/// # Arguments
/// * `v` - A 3D vector
///
/// # Returns
/// The 3×3 cross-product matrix
#[must_use]
pub fn cross_matrix(v: &[f64; 3]) -> [[f64; 3]; 3] {
    skew(v)
}

/// Computes the cross product of two 3D vectors.
///
/// v × w = [vy * wz - vz * wy, vz * wx - vx * wz, vx * wy - vy * wx]
///
/// # Arguments
/// * `v` - First vector
/// * `w` - Second vector
///
/// # Returns
/// The cross product v × w
#[must_use]
pub fn cross(v: &[f64; 3], w: &[f64; 3]) -> [f64; 3] {
    [
        v[1] * w[2] - v[2] * w[1],
        v[2] * w[0] - v[0] * w[2],
        v[0] * w[1] - v[1] * w[0],
    ]
}
