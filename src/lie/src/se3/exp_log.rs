//! # SE(3) Exponential and Logarithm
//!
//! ## Purpose
//! The exp/log maps connect the SE(3) Lie group to its Lie algebra 𝔰𝔢(3).
//! The exponential map for SE(3) takes a 6D tangent vector ξ = [ρ, φ] (translation
//! + rotation) and produces a rigid transformation via the product-of-exponentials
//!   formula: `exp(ξ) = (exp(φ^), V(φ)·ρ)` where V(φ) is the left Jacobian-like
//!   matrix that accounts for the coupling between rotation and translation.
//!
//! ## What to implement
//! - `pub fn exp(xi: &[f64; 6]) -> SE3;` — split ξ into (ρ, φ); rotation via
//!   `so3::exp_log::exp(φ)`; translation via `V(φ)·ρ` where `V` is the left
//!   Jacobian's "translation part" (closed form exists).
//! - `pub fn log(T: &SE3) -> [f64; 6];` — `φ = so3::log(T.rot)`, then solve
//!   `ρ = V(φ)^(-1) · T.trans` for the translation part.
//! - `pub fn exp_taylor(xi: &[f64; 6]) -> SE3` — fallback for φ near 2π.
//!
//! ## Connections
//! - Uses: `crate::so3::{exp_log, jacobians}`, `crate::se3::pose::SE3`.
//! - Used by: `crate::se3::pose` (retract/local), `factor_graph::values`
//!   (retraction of pose variables).
//!
//! ## Hints
//! - V matrix formula: `V(φ) = I + (1−cos(θ))/θ² φ^ + (θ−sin(θ))/θ³ (φ^)^2`
//!   where θ = ||φ|| — recognize this as the same coefficients as the SO(3) left
//!   Jacobian but with a different overall structure.
//! - `V(φ)⁻¹` has a closed form: `I − φ^/2 + (1/θ²)(1−θ·sin(θ)/2/(1−cos(θ)))(φ^)^2`
//!   — implement `V_inv` as a separate function and test it thoroughly.
//! - Test: `exp(log(T)) == T` and `log(exp(xi)) == xi` for ξ not near singularities.

use crate::se3::pose::SE3;
use crate::so3::exp_log as so3_exp_log;
use crate::utils::skew;

/// Computes the matrix exponential for SE(3).
///
/// Maps a tangent vector ξ = [ρ, φ] (Lie algebra element 𝔰𝔢(3)) to a rigid
/// transformation (Lie group element SE(3)).
///
/// Uses the product-of-exponentials formula:
/// exp(ξ) = (exp(φ^), V(φ) · ρ)
/// where V(φ) is the V matrix that accounts for rotation-translation coupling.
///
/// # Arguments
/// * `xi` - A 6D tangent vector [ρx, ρy, ρz, φx, φy, φz]
///
/// # Returns
/// The corresponding rigid transformation
///
/// # Note
/// The tangent vector ordering is [ρ, φ] (translation first, then rotation).
#[must_use]
pub fn exp(xi: &[f64; 6]) -> SE3 {
    // Split xi into translation and rotation parts
    let rho = [xi[0], xi[1], xi[2]]; // translation part
    let phi = [xi[3], xi[4], xi[5]]; // rotation part

    // Compute V matrix
    let v_matrix = v_matrix(&phi);

    // Compute V * rho (this is the translation part)
    let mut trans = [0.0; 3];
    for i in 0..3 {
        trans[i] = v_matrix[i][0] * rho[0] + v_matrix[i][1] * rho[1] + v_matrix[i][2] * rho[2];
    }

    // Compute exp(φ^) (rotation part)
    let rot = so3_exp_log::exp(&phi);

    SE3 { rot, trans }
}

/// Computes the matrix logarithm for SE(3).
///
/// Maps a rigid transformation (Lie group element) to its tangent vector (Lie algebra element).
///
/// Uses the formula:
/// φ = so3::log(T.rot)
/// ρ = V(φ)^(-1) * T.trans
///
/// # Arguments
/// * `T` - A rigid transformation
///
/// # Returns
/// The corresponding tangent vector [ρ, φ]
///
/// # Note
/// The tangent vector ordering is [ρ, φ] (translation first, then rotation).
#[must_use]
pub fn log(t: &SE3) -> [f64; 6] {
    // Extract rotation and translation
    let rot = t.rot;
    let trans = t.trans;

    // Compute φ = log(R)
    let phi = so3_exp_log::log(&rot);
    // Compute V_inv matrix
    let v_inv = v_matrix_inv(&phi);

    // Compute ρ = V_inv * trans
    let mut rho = [0.0; 3];
    for i in 0..3 {
        rho[i] = v_inv[i][0] * trans[0] + v_inv[i][1] * trans[1] + v_inv[i][2] * trans[2];
    }

    [rho[0], rho[1], rho[2], phi[0], phi[1], phi[2]]
}

/// Computes the V matrix for SE(3) exponential.
///
/// V(φ) = I + (1-cos(θ))/θ² * φ^ + (θ-sin(θ))/θ³ * (φ^)^2
/// where θ = ||φ|| and φ^ is the skew-symmetric matrix of φ.
///
/// # Arguments
/// * `phi` - A 3D rotation tangent vector
///
/// # Returns
/// The 3×3 V matrix
fn v_matrix(phi: &[f64; 3]) -> [[f64; 3]; 3] {
    let theta = phi.iter().map(|&x| x * x).sum::<f64>().sqrt();

    // Direct trigonometric differences lose precision at the perturbation
    // sizes used by graph Jacobians. Preserve their translation coupling.
    let theta2 = theta * theta;
    let (coeff1, coeff2) = if theta < 1e-3 {
        (
            0.5 - theta2 / 24. + theta2 * theta2 / 720.,
            1. / 6. - theta2 / 120. + theta2 * theta2 / 5040.,
        )
    } else {
        (
            (1.0 - theta.cos()) / theta2,
            (theta - theta.sin()) / (theta2 * theta),
        )
    };

    let phi_hat = skew(phi);
    let phi_hat_sq = matrix_multiply_3x3(&phi_hat, &phi_hat);

    let mut result = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let ij = if i == j { 1.0 } else { 0.0 };
            result[i][j] = ij + coeff1 * phi_hat[i][j] + coeff2 * phi_hat_sq[i][j];
        }
    }

    result
}

/// Computes the inverse of the V matrix for SE(3) exponential.
///
/// V_inv(φ) = I - φ^/2 + (1/θ²)(1 - θ·sin(θ)/2/(1-cos(θ))) * (φ^)^2
///
/// # Arguments
/// * `phi` - A 3D rotation tangent vector
///
/// # Returns
/// The 3×3 inverse V matrix
fn v_matrix_inv(phi: &[f64; 3]) -> [[f64; 3]; 3] {
    let theta = phi.iter().map(|&x| x * x).sum::<f64>().sqrt();

    if theta < 1e-3 {
        return v_matrix_inv_small(phi);
    }
    let coeff = (1.0 - 0.5 * theta / (0.5 * theta).tan()) / (theta * theta);

    let phi_hat = skew(phi);
    let phi_hat_sq = matrix_multiply_3x3(&phi_hat, &phi_hat);

    let mut result = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let ij = if i == j { 1.0 } else { 0.0 };
            result[i][j] = ij - 0.5 * phi_hat[i][j] + coeff * phi_hat_sq[i][j];
        }
    }

    result
}

/// Computes V_inv for small phi using Taylor series.
fn v_matrix_inv_small(phi: &[f64; 3]) -> [[f64; 3]; 3] {
    let phi_hat = skew(phi);
    let phi_hat_sq = matrix_multiply_3x3(&phi_hat, &phi_hat);
    let theta2 = phi.iter().map(|v| v * v).sum::<f64>();
    let coeff = 1. / 12. + theta2 / 720. + theta2 * theta2 / 30240.;

    let mut result = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let ij = if i == j { 1.0 } else { 0.0 };
            // V_inv ≈ I - φ^/2 + φ^²/12
            result[i][j] = ij - 0.5 * phi_hat[i][j] + coeff * phi_hat_sq[i][j];
        }
    }
    result
}

/// Multiplies two 3×3 matrices.
pub fn matrix_multiply_3x3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut result = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            result[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    result
}
