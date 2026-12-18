//! # SO(3) — The Special Orthogonal Group in 3D
//!
//! ## Purpose
//! Implements the special orthogonal group in 3D: rotations represented as 3×3
//! orthogonal matrices with determinant 1. Every rigid transformation's rotation
//! component and every pose variable in `factor_graph` uses SO(3) (or its quaternion
//! alternative).
//!
//! ## What to implement
//! - `pub mod rotation;` — the `SO3` type (3×3 matrix), compose/inverse/act,
//!   `Manifold` + `LieGroup` impls (DIM = 3).
//! - `pub mod exp_log;` — SO(3) exp/log with the matrix exponential and logm.
//! - `pub mod jacobians;` — 3×3 left/right Jacobians and the adjoint matrix.
//! - Re-export `rotation::SO3` here for the ergonomic path `lie::so3::SO3`.
//!
//! ## Connections
//! - Uses: `crate::traits::{manifold, lie_group, tangent}`, `crate::utils`.
//! - Used by: `crate::se3::pose` (rotation part of SE3), `crate::quaternion`
//!   (conversions), `trajectory::split_spline` (control-point type), `sensor_core`
//!   extrinsics, `fusion_factors::lidar::{icp_factor, plane_factor}`.
//!
//! ## Hints
//! - Decide once whether SO3 stores `[[f64; 3]; 3]` or wraps `nalgebra::Matrix3`
//!   or `ndarray::Array2` — start with plain arrays for zero deps.
//! - SO(3) vs quaternions: prefer 3×3 matrices for visualizability and
//!   straightforward exp/log/Jacobian derivations; quaternions are faster but less
//!   transparent. Provide conversions in both directions.

pub mod exp_log;
pub mod jacobians;
pub mod rotation;

pub use rotation::SO3;
