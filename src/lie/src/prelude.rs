//! # Prelude — Flat Re-Exports of the `lie` Crate
//!
//! ## Purpose
//! Convenience module so downstream crates can `use lie::prelude::*;` and get all the
//! commonly needed names in scope without memorizing the module tree. Keeps import
//! boilerplate out of `trajectory`, `factor_graph` and `fusion_factors`.
//!
//! ## What to implement
//! - `pub use crate::traits::manifold::Manifold;`
//! - `pub use crate::traits::lie_group::LieGroup;`
//! - `pub use crate::traits::tangent::Tangent;` (or whatever the tangent abstraction is named)
//! - `pub use crate::so3::rotation::SO3;`
//! - `pub use crate::se3::pose::SE3;`
//! - `pub use crate::quaternion::UnitQuaternion;` (if a dedicated type exists)
//! - `pub use crate::rn::Rn;` (and/or type aliases like `R3`, `R6`)
//! - `pub use crate::utils::{hat, vee, skew};`
//!
//! ## Connections
//! - Uses: every public module of this crate (`crate::traits`, `crate::so3`,
//!   `crate::se3`, `crate::quaternion`, `crate::rn`, `crate::utils`).
//! - Used by: any downstream crate wanting a one-line import (`trajectory`,
//!   `factor_graph`, `fusion_factors`, `lidar_imu_gnss`).
//!
//! ## Hints
//! - Re-export only stable, frequently used items — a prelude that re-exports
//!   everything defeats its purpose and invites name collisions.
//! - Rustdoc tip: `#[doc(inline)]` on re-exports makes them show up nicely in docs.

pub use crate::quaternion::UnitQuaternion;
pub use crate::rn::{R1, R2, R3, R4, R5, R6, Rn};
pub use crate::se3::pose::SE3;
pub use crate::so3::rotation::SO3;
pub use crate::traits::{LieGroup, Manifold, Tangent};
pub use crate::utils::{R3_DIM, cross, cross_matrix, hat, skew, vee};
