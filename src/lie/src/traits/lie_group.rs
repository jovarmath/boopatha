//! # LieGroup — Group Structure + Manifold for Lie Groups
//!
//! ## Purpose
//! Lie groups are manifolds with compatible group structure: besides retracting
//! in tangent space (via `Manifold`), they admit composition (`x ∘ y`), inverse
//! (`x⁻¹`), identity (`e`), and the exp/log maps that connect the group to its
//! Lie algebra. Pose types (SO(3), SE(3)) are Lie groups; Euclidean types (ℝⁿ)
//! are *not* (they lack exp/log) and only implement `Manifold`.
//!
//! ## What to implement
//! - `pub trait LieGroup: Manifold {
//!     fn identity() -> Self;
//!     fn compose(&self, other: &Self) -> Self; // x ∘ y
//!     fn inverse(&self) -> Self;
//!     fn exp(delta: &Self::Tangent) -> Self; // lie algebra → lie group
//!     fn log(&self) -> Self::Tangent; // lie group → lie algebra
//!   }`
//! - Implement for SO(3), SE(3), quaternions.
//!
//! ## Connections
//! - Used by: every pose variable in `factor_graph` (`compose` for between-factors,
//!   `inverse`/`identity` for priors), `trajectory::split_spline`
//!   (control-point composition), `fusion_factors::{spline_factor, imu, lidar}`.
//! - Uses: `crate::traits::manifold::Manifold` (retract delegates to exp/log for
//!   Lie groups: `x.retract(d) = x ∘ exp(d)`).
//!
//! ## Hints
//! - On `Manifold` vs `LieGroup`: `Manifold` provides local structure (retract in
//!   a neighborhood); `LieGroup` provides global structure (can compose any two points
//!   on the manifold). SO(3) and SE(3) need both; ℝⁿ only needs `Manifold`.
//! - Test `compose/inverse/identity`: `x.compose(x.inverse()) == identity`,
//!   `identity().compose(x) == x`, exp/log are inverses for small tangents.
//! - Rn note: if you *do* want exp/log for `Rn` (e.g. for symmetry with Lie groups),
//!   implement them as identity (`exp(v) = v`, `log(x) = x`) and call it a day.

use crate::traits::manifold::Manifold;

/// Trait for Lie groups, which are manifolds with compatible group structure.
///
/// Lie groups combine the manifold structure (for optimization via retract/local)
/// with group operations (composition, inverse, identity) and the exponential/logarithm
/// maps that connect the group to its Lie algebra.
///
/// All pose types in this workspace (SO(3), SE(3), unit quaternions) implement this trait.
pub trait LieGroup: Manifold + Sized {
    /// Returns the identity element of this Lie group.
    ///
    /// For SO(3), this is the identity rotation.
    /// For SE(3), this is the identity transform (identity rotation, zero translation).
    fn identity() -> Self;

    /// Composes this element with another.
    ///
    /// Returns `self ∘ other`, the group composition operation.
    /// For SO(3), this is rotation composition (matrix multiplication).
    /// For SE(3), this is transform composition (rotation then translation).
    ///
    /// # Arguments
    /// * `other` - The element to compose with
    ///
    /// # Returns
    /// The composed element
    fn compose(&self, other: &Self) -> Self;

    /// Returns the inverse of this element.
    ///
    /// For SO(3), this is the transpose of the rotation matrix.
    /// For SE(3), this is the inverse transform.
    fn inverse(&self) -> Self;

    /// The exponential map from the Lie algebra to the Lie group.
    ///
    /// Maps a tangent vector (element of the Lie algebra) to an element of the group.
    /// For SO(3), this is the matrix exponential of the skew-symmetric matrix.
    /// For SE(3), this is the SE(3) exponential map.
    ///
    /// # Arguments
    /// * `delta` - A tangent vector (Lie algebra element)
    ///
    /// # Returns
    /// The corresponding group element
    fn exp(delta: &Self::Tangent) -> Self;

    /// The logarithm map from the Lie group to the Lie algebra.
    ///
    /// Maps a group element to its tangent vector (Lie algebra) representation.
    /// This is the inverse of the exponential map.
    ///
    /// # Returns
    /// The tangent vector (Lie algebra element) corresponding to `self`
    fn log(&self) -> Self::Tangent;
}
