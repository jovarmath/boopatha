//! # Manifold — The Central Retraction Abstraction
//!
//! ## Purpose
//! The minimal geometric abstraction every optimizable state needs: a way to
//! *retract* a tangent-space step `δ` at a point `x` on the manifold to a new point
//! `x ⊞ δ`. This is the single interface between numeric optimization (which
//! produces `δ ∈ ℝⁿ` updates via `JᵀJ δ = −Jᵀr`) and geometric state types
//! (poses, biases, etc.) — GN never sees the raw parameters.
//!
//! ## What to implement
//! - `pub trait Manifold {
//!     type Tangent; // associated type, usually [f64; N] or a wrapper
//!     fn retract(&self, delta: &Self::Tangent) -> Self;
//!     fn local(&self, other: &Self) -> Self::Tangent; // self ⊟ other = δ s.t. self ⊞ δ ≈ other
//!     const DIM: usize; // tangent space dimension == DoF
//!   }`
//! - Implement for `SO3`, `SE3`, `Rn<N>`, quaternions, `f64` (scalar manifold).
//!
//! ## Connections
//! - Used by: every variable in `factor_graph::values` (retract in
//!   `factor_graph::optimization`), every control point in `trajectory`,
//!   every state in `sensor_core`.
//! - Uses: nothing external — pure math.
//!
//! ## Hints
//! - Decide early whether the tangent association is `type Tangent = Vec<f64>` or
//!   `type Tangent = [f64; N]` — fixed-size stack arrays are better for performance
//!   (DIM known at compile time for all our manifolds), but `Vec` may interact better
//!   with `nalgebra`/`ndarray` if you use those. Benchmark both.
//! - `local` need not be exact (`self ⊞ local(other) == other` is ideal but not
//!   required); it must however be a good local approximation.
//! - Test: `retract(&local(other))` is close to `other`; retraction/retraction inverse
//!   symmetry (`x.retract(x.local(y)) == y` for small `||y-x||`).

/// Trait for types that live on a smooth manifold.
///
/// This trait provides the essential operations needed for optimization on
/// manifolds: retraction (moving from a point in a tangent direction) and
/// the local coordinates (the tangent vector from one point to another).
///
/// The associated `Tangent` type represents the tangent space at any point on
/// the manifold. For most manifolds in this crate, this is a fixed-size array `[f64; N]`
/// where N is the dimension (DoF) of the manifold.
pub trait Manifold {
    /// The tangent space type at any point on this manifold.
    ///
    /// For most manifolds in this crate, this is `[f64; N]` where N is the
    /// manifold's dimension (degrees of freedom).
    type Tangent;

    /// Retracts a tangent vector to produce a new point on the manifold.
    ///
    /// Given a point `x` on the manifold and a tangent vector `delta` in the
    /// tangent space at `x`, this returns a new point `x ⊞ delta` on the manifold.
    ///
    /// This is the operation used during optimization: the optimizer computes
    /// a step `delta` in tangent space, and retraction maps it back to the manifold.
    ///
    /// # Arguments
    /// * `delta` - A tangent vector (perturbation) to apply
    ///
    /// # Returns
    /// A new point on the manifold
    fn retract(&self, delta: &Self::Tangent) -> Self;

    /// Computes the local (tangent) coordinates from this point to another.
    ///
    /// Given two points `x` and `y` on the manifold, this returns the tangent
    /// vector `delta` such that `x ⊞ delta` is a good approximation of `y` (and
    /// ideally equal to `y` when they are close).
    ///
    /// This is the operation used to compute residuals and Jacobians: we need
    /// to express differences between manifold points as tangent vectors.
    ///
    /// # Arguments
    /// * `other` - Another point on the manifold
    ///
    /// # Returns
    /// The tangent vector from `self` to `other`
    fn local(&self, other: &Self) -> Self::Tangent;

    /// The dimension of the manifold (degrees of freedom).
    ///
    /// This is the dimension of the tangent space at any point.
    const DIM: usize;
}
