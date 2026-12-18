//! # Rn — Euclidean Spaces ℝⁿ
//!
//! ## Purpose
//! The simplest manifold: n-dimensional Euclidean space with trivial retraction
//! (`x ⊞ δ = x + δ`) and local coordinates (`x ⊟ y = y - x`). Used for biases
//! (ℝ³ or ℝ⁶), velocities (ℝ³), scalar time offsets (ℝ¹), and the tangent spaces
//! of every other manifold.
//!
//! ## What to implement
//! - `pub struct Rn<const N: usize>(pub [f64; N])` — newtype for fixed-size vectors.
//! - `impl Manifold for Rn<N> { type Tangent = [f64; N]; ... }` with trivial
//!   `retract(&self, d) = Self(self.0 + d)`, `local(&self, y) = y.0 - self.0`.
//! - Optionally an `impl LieGroup for Rn<N>` with identity = 0, compose = +,
//!   inverse = - (makes generic code simpler if all manifolds implement LieGroup).
//!
//! ## Connections
//! - Used by: `factor_graph::values::{vector, scalar}` (bias types),
//!   `factor_graph::core::variable` (generic variable storage),
//!   every tangent space elsewhere.
//! - Uses: nothing external.
//!
//! ## Hints
//! - Rust syntax: `struct Rn<const N: usize>([f64; N])` is the idiomatic wrapper.
//!   Make `Rn<N>` `Copy`, `Clone`, `Debug`, `PartialEq` (derive where possible).
//! - Test: `x.retract(x.local(y)) == y` is *exact* for ℝⁿ (trivial geometry).

use std::fmt::{Debug, Formatter};
use std::ops::{Add, Neg, Sub};

use crate::traits::manifold::Manifold;

/// Euclidean space ℝⁿ as a manifold.
///
/// This newtype wrapper provides manifold structure for fixed-size Euclidean
/// vectors. It implements `Manifold` with trivial retraction and local coordinates.
///
/// # Type Parameters
/// * `N` - The dimension of the Euclidean space (must be a const generic)
///
/// # Examples
/// ```
/// use lie::rn::Rn;
/// use lie::traits::Manifold;
/// let x = Rn([1.0, 2.0, 3.0]);
/// let delta = [0.1, 0.2, 0.3];
/// let y = x.retract(&delta);
/// ```
#[derive(Copy, Clone, PartialEq)]
pub struct Rn<const N: usize>(pub [f64; N]);

impl<const N: usize> Rn<N> {
    /// Creates a new Rn from an array.
    pub fn new(value: [f64; N]) -> Self {
        Self(value)
    }

    /// Returns the underlying array.
    pub fn as_array(&self) -> &[f64; N] {
        &self.0
    }

    /// Returns the value at the given index.
    pub fn get(&self, index: usize) -> f64 {
        self.0[index]
    }

    /// Sets the value at the given index.
    pub fn set(&mut self, index: usize, value: f64) {
        self.0[index] = value;
    }

    /// Returns a zero vector.
    pub fn zero() -> Self {
        Self([0.0; N])
    }

    /// Returns the Euclidean norm.
    pub fn norm(&self) -> f64 {
        self.0.iter().map(|&x| x * x).sum::<f64>().sqrt()
    }
}

impl<const N: usize> Debug for Rn<N> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "Rn{}[", N)?;
        for (i, &x) in self.0.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{:.6}", x)?;
        }
        write!(f, "]")
    }
}

impl<const N: usize> Default for Rn<N> {
    fn default() -> Self {
        Self([0.0; N])
    }
}

impl<const N: usize> Add for Rn<N> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        let result = std::array::from_fn(|i| self.0[i] + rhs.0[i]);
        Self(result)
    }
}

impl<const N: usize> Sub for Rn<N> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        let result = std::array::from_fn(|i| self.0[i] - rhs.0[i]);
        Self(result)
    }
}

impl<const N: usize> Neg for Rn<N> {
    type Output = Self;

    fn neg(self) -> Self::Output {
        let result = std::array::from_fn(|i| -self.0[i]);
        Self(result)
    }
}

impl<const N: usize> Manifold for Rn<N> {
    type Tangent = [f64; N];

    fn retract(&self, delta: &Self::Tangent) -> Self {
        let result = std::array::from_fn(|i| self.0[i] + delta[i]);
        Self(result)
    }

    fn local(&self, other: &Self) -> Self::Tangent {
        std::array::from_fn(|i| other.0[i] - self.0[i])
    }

    const DIM: usize = N;
}

/// Type aliases for commonly used dimensions.
pub type R1 = Rn<1>;
pub type R2 = Rn<2>;
pub type R3 = Rn<3>;
pub type R4 = Rn<4>;
pub type R5 = Rn<5>;
pub type R6 = Rn<6>;
