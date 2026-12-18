//! # SE(3) — The Special Euclidean Group in 3D
//!
//! ## Purpose
//! Implements the special Euclidean group in 3D: rotations plus translations, i.e. the
//! poses that make up the continuous trajectory. The split B-spline in
//! `trajectory::split_spline` assembles SE(3) poses from an SO(3) rotation spline and a
//! Euclidean position spline, and pose-type factors (`prior`, `between`, LiDAR ICP) form
//! residuals in its 6-dimensional tangent space.
//!
//! ## What to implement
//! - `pub mod pose;` — the `SE3` type (SO3 + translation), compose/inverse/act,
//!   `Manifold` + `LieGroup` impls (DIM = 6).
//! - `pub mod exp_log;` — SE(3) exp/log with the left-Jacobian-like `V` matrix.
//! - `pub mod jacobians;` — 6×6 left/right Jacobians and the adjoint matrix.
//! - Re-export `pose::SE3` here for the ergonomic path `lie::se3::SE3`.
//!
//! ## Connections
//! - Uses: `crate::so3::{rotation::SO3, exp_log, jacobians}`, `crate::traits::{manifold, lie_group, tangent}`, `crate::utils`.
//! - Used by: `trajectory::split_spline` / `trajectory::continuous` (pose(t)),
//!   `fusion_factors::lidar::{icp_factor, plane_factor}`.
//!
//! ## Hints
//! - Convention to fix crate-wide and document here: `T(t) = T_wb(t)` maps body →
//!   world; angular velocity is expressed in body frame; order `k = 4` (cubic) is
//!   the default so acceleration (2nd derivative) is still continuous.
//! - Read Sommer et al., "Efficient Derivative Computation for Cumulative B-Splines
//!   on Lie Groups" (CVPR 2020) before writing `jacobians` — the
//!   recurrence there structures both files.

pub mod exp_log;
pub mod jacobians;
pub mod pose;

pub use pose::SE3;
