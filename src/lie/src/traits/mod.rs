//! # Traits — Core Abstractions for Manifolds and Lie Groups
//!
//! ## Purpose
//! This module provides the foundational trait hierarchy for the entire crate:
//! - `Manifold`: retraction and local coordinates for optimization
//! - `LieGroup`: group operations plus exp/log for Lie group manifolds
//! - `Tangent`: linear algebra operations for tangent space vectors
//!
//! Every optimizable variable in the workspace (poses, biases, spline control
//! points, time offsets) implements one or more of these traits.
//!
//! ## What to implement
//! - `pub mod manifold;` — the `Manifold` trait with `retract`, `local`, `DIM`.
//! - `pub mod lie_group;` — the `LieGroup` trait extending `Manifold` with `identity`,
//!   `compose`, `inverse`, `exp`, `log`.
//! - `pub mod tangent;` — the `Tangent` trait with `zero`, `scale`, `add`, `sub`,
//!   `dot`, `norm`.
//!
//! ## Connections
//! - Used by: every crate in the workspace (`factor_graph::values` for
//!   `Manifold`/`LieGroup`, `trajectory` for poses, `sensor_core` for extrinsics,
//!   `fusion_factors` for all factors).
//! - Uses: nothing external — pure math abstractions.
//!
//! ## Hints
//! - Keep the trait hierarchy flat: `Manifold` is the core abstraction,
//!   `LieGroup` extends it for types that have group structure, `Tangent` is
//!   orthogonal (for tangent space vectors).
//! - Re-export all traits at the module level for ergonomic imports.

pub mod lie_group;
pub mod manifold;
pub mod tangent;

pub use lie_group::LieGroup;
pub use manifold::Manifold;
pub use tangent::Tangent;
