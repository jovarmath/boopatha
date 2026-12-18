//! # Tangent — Minimal Linear-Algebra Help for Manifold Tangents
//!
//! ## Purpose
//! Tangent spaces on manifolds (SO(3), SE(3), ℝⁿ) all behave like ℝⁿ near
//! the origin: they can be added, scaled, have an inner product. This tiny trait
//! collects those operations so generic code can manipulate tangent vectors without
//! committing to a concrete type (array, `nalgebra::Vector6`, etc.).
//!
//! ## What to implement
//! - `pub trait Tangent: Sized + Copy + Clone + Debug {
//!     fn zero() -> Self;
//!     fn scale(&self, s: f64) -> Self;
//!     fn add(&self, other: &Self) -> Self;
//!     fn sub(&self, other: &Self) -> Self;
//!     fn dot(&self, other: &Self) -> f64;
//!     fn norm(&self) -> f64 { self.dot(self).sqrt() }
//!   }`
//! - Implement for `[f64; N]`, `nalgebra::VectorN<f64>` (if used), `f64` (scalar).
//!
//! ## Connections
//! - Used by: `factor_graph::optimization` (gradient descent in tangent space),
//!   every `impl Manifold` (tangents are this trait's type), `lie::utils` (hat/vee).
//! - Uses: nothing external.
//!
//! ## Hints
//! - The only concrete tangent type you need is `[f64; N]` for N ≤ 6 (SO(3) = 3,
//!   SE(3) = 6, biases = 3 or 6, time offsets = 1). Skip `Vec` for performance.
//! - `nalgebra` users: alias `type TangentVec = Vector6<f64>` and `impl Tangent for
//!   TangentVec` delegating to nalgebra's ops.
//! - Test: vector-space axioms (add commutative, scale distributes over add, etc.).

use std::fmt::Debug;

/// Trait for tangent space vectors.
///
/// This trait provides the basic linear algebra operations needed for
/// manipulating tangent vectors on manifolds. Tangent spaces behave like
/// ℝⁿ near the origin, supporting addition, scaling, and inner products.
pub trait Tangent: Sized + Copy + Clone + Debug {
    /// Returns the zero tangent vector.
    fn zero() -> Self;

    /// Scales this tangent vector by a scalar.
    ///
    /// # Arguments
    /// * `s` - The scalar to multiply by
    ///
    /// # Returns
    /// A new tangent vector equal to `self * s`
    fn scale(&self, s: f64) -> Self;

    /// Adds another tangent vector to this one.
    ///
    /// # Arguments
    /// * `other` - The tangent vector to add
    ///
    /// # Returns
    /// A new tangent vector equal to `self + other`
    fn add(&self, other: &Self) -> Self;

    /// Subtracts another tangent vector from this one.
    ///
    /// # Arguments
    /// * `other` - The tangent vector to subtract
    ///
    /// # Returns
    /// A new tangent vector equal to `self - other`
    fn sub(&self, other: &Self) -> Self {
        self.add(&other.scale(-1.0))
    }

    /// Computes the dot product with another tangent vector.
    ///
    /// # Arguments
    /// * `other` - The tangent vector to compute the dot product with
    ///
    /// # Returns
    /// The dot product `self · other`
    fn dot(&self, other: &Self) -> f64;

    /// Computes the Euclidean norm of this tangent vector.
    ///
    /// # Returns
    /// The norm `||self|| = sqrt(self · self)`
    fn norm(&self) -> f64 {
        self.dot(self).sqrt()
    }
}

/// Implementation of Tangent for fixed-size arrays [f64; N].
///
/// This is the primary tangent vector type used in this crate.
impl Tangent for [f64; 1] {
    fn zero() -> Self {
        [0.0]
    }

    fn scale(&self, s: f64) -> Self {
        [self[0] * s]
    }

    fn add(&self, other: &Self) -> Self {
        [self[0] + other[0]]
    }

    fn dot(&self, other: &Self) -> f64 {
        self[0] * other[0]
    }
}

impl Tangent for [f64; 2] {
    fn zero() -> Self {
        [0.0, 0.0]
    }

    fn scale(&self, s: f64) -> Self {
        [self[0] * s, self[1] * s]
    }

    fn add(&self, other: &Self) -> Self {
        [self[0] + other[0], self[1] + other[1]]
    }

    fn dot(&self, other: &Self) -> f64 {
        self[0] * other[0] + self[1] * other[1]
    }
}

impl Tangent for [f64; 3] {
    fn zero() -> Self {
        [0.0, 0.0, 0.0]
    }

    fn scale(&self, s: f64) -> Self {
        [self[0] * s, self[1] * s, self[2] * s]
    }

    fn add(&self, other: &Self) -> Self {
        [self[0] + other[0], self[1] + other[1], self[2] + other[2]]
    }

    fn dot(&self, other: &Self) -> f64 {
        self[0] * other[0] + self[1] * other[1] + self[2] * other[2]
    }
}

impl Tangent for [f64; 6] {
    fn zero() -> Self {
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    }

    fn scale(&self, s: f64) -> Self {
        [
            self[0] * s,
            self[1] * s,
            self[2] * s,
            self[3] * s,
            self[4] * s,
            self[5] * s,
        ]
    }

    fn add(&self, other: &Self) -> Self {
        [
            self[0] + other[0],
            self[1] + other[1],
            self[2] + other[2],
            self[3] + other[3],
            self[4] + other[4],
            self[5] + other[5],
        ]
    }

    fn dot(&self, other: &Self) -> f64 {
        self[0] * other[0]
            + self[1] * other[1]
            + self[2] * other[2]
            + self[3] * other[3]
            + self[4] * other[4]
            + self[5] * other[5]
    }
}

/// Implementation of Tangent for scalar f64.
impl Tangent for f64 {
    fn zero() -> Self {
        0.0
    }

    fn scale(&self, s: f64) -> Self {
        self * s
    }

    fn add(&self, other: &Self) -> Self {
        self + other
    }

    fn dot(&self, other: &Self) -> f64 {
        self * other
    }
}
