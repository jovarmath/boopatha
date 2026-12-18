//! # `lie` — Lie Groups and Manifolds for State Estimation
//!
//! ## Purpose
//! Layer-0 math crate providing the differential-geometric foundation of the whole
//! workspace: the `Manifold` and `LieGroup` abstractions plus concrete implementations
//! of SO(3), SE(3), unit quaternions and trivial Euclidean spaces ℝⁿ. Every optimizable
//! variable in `factor_graph` (poses, spline control points, biases, time offsets) is
//! expressed through these traits, so that optimizer updates always happen in a local
//! tangent space via retract/local (⊞/⊟) instead of naively adding to over-parameterized
//! representations.
//!
//! ## What to implement
//! - Module tree: `traits` (Manifold, LieGroup, Tangent), `so3` (rotation),
//!   `se3` (pose), `quaternion` (unit quaternions), `rn` (Euclidean spaces),
//!   `utils` (hat, vee, skew, cross), `prelude` (re-exports).
//! - Concrete types: `so3::SO3` (3×3 matrix with determinant 1), `se3::SE3`
//!   (SO3 + translation), `quaternion::UnitQuaternion`, `rn::Rn<N>`.
//! - Re-exports at crate root: `pub use traits::{Manifold, LieGroup, Tangent}`,
//!   `pub use so3::SO3`, `pub use se3::SE3`, etc.
//!
//! ## Connections
//! - Used by: `trajectory` (poses, spline control points), `factor_graph::values`
//!   (bias types), `sensor_core::extrinsics` (transforms), all factor crates.
//! - Uses: nothing external — pure math.
//!
//! ## Hints
//! - Start here: without these abstractions the rest of the codebase has no
//!   geometric foundation. Aim for the cleanest possible API in this crate;
//!   everything else builds on it.
//! - Read the hints in the submodule comments for concrete type design choices.
//! - Test: for every `impl Manifold` type T, `x.retract(x.local(y)).local(y) == [0; N]`.

pub mod prelude;
pub mod quaternion;
pub mod rn;
pub mod se3;
pub mod so3;
pub mod traits;
pub mod utils;

// Re-export commonly used traits and types
pub use quaternion::UnitQuaternion;
pub use rn::{R1, R2, R3, R4, R5, R6, Rn};
pub use se3::pose::SE3;
pub use so3::rotation::SO3;
pub use traits::{LieGroup, Manifold, Tangent};
pub use utils::{R3_DIM, cross, cross_matrix, hat, skew, vee};
