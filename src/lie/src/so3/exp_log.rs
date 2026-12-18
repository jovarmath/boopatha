//! # SO(3) Exponential and Logarithm
//!
//! ## Purpose
//! The exp/log maps connect the SO(3) Lie group to its Lie algebra 𝔰𝔢(3).
//! The exponential map takes a tangent vector (3D vector) and produces a rotation
//! matrix via the matrix exponential of the skew-symmetric matrix. The logarithm
//! is its inverse: from a rotation matrix, extract the axis-angle representation
//! as a 3D vector.
//!
//! ## What to implement
//! - `pub fn exp(xi: &[f64; 3]) -> SO3;` — `exp([φ₁,φ₂,φ₃]^) = exp(φ^)` where φ^ is
//!   skew-symmetric, computed via Rodrigues formula or Taylor series.
//! - `pub fn log(R: &SO3) -> [f64; 3];` — extract the principal rotation
//!   vector through a canonical quaternion, stable near zero and pi.
//! - Add `exp_taylor` variant if Rodrigues has numerical issues near θ = 2π.
//!
//! ## Connections
//! - Uses: `crate::utils::{skew, vee}`, `crate::so3::rotation::SO3`.
//! - Used by: `crate::so3::rotation` (retract/local), `crate::se3::exp_log`,
//!   `crate::traits::lie_group` (exp/log for LieGroup impl of SO3).
//!
//! ## Hints
//! - Rodrigues formula: `exp(φ^) = I + sin(θ)/θ φ^ + (1−cos(θ))/θ² (φ^)²`
//!   where θ = ||φ||. Works well for θ ∈ [0, π); near 2π the Taylor series or
//!   eigenvalue decomposition may be more accurate.
//! - Two common log formulas: the closed-form above and the series `log(R) =
//!   Σ_{k=0}^∞ (-1)^{k+1} (R−I)^k / (k+1)`. They should agree for θ < 2π.
//! - Test: `exp(log(R)) == R` and `log(exp(xi)) == xi` for `xi` not near 2π.

use crate::so3::rotation::{Matrix3, SO3};
use crate::utils::skew;

/// Computes the matrix exponential for SO(3).
///
/// Maps a tangent vector (Lie algebra element 𝔰𝔢(3)) to a rotation matrix (Lie group SO(3)).
/// Uses Rodrigues' formula:
/// exp(φ^) = I + sin(θ)/θ * φ^ + (1-cos(θ))/θ² * (φ^)²
/// where φ = [φ₁, φ₂, φ₃] and θ = ||φ||.
///
/// # Arguments
/// * `xi` - A 3D tangent vector (Lie algebra element)
///
/// # Returns
/// The corresponding rotation matrix
///
/// # Note
/// For very small xi, uses a Taylor series approximation for numerical stability.
#[must_use]
pub fn exp(xi: &[f64; 3]) -> SO3 {
    let xi_norm = xi.iter().map(|&x| x * x).sum::<f64>().sqrt();

    // Handle small xi using Taylor series for numerical stability
    if xi_norm < 1e-8 {
        // exp(φ^) ≈ I + φ^ + φ^²/2 + φ^³/6
        // For small φ, we use: I + φ^ + φ^²/2
        let phi_hat = skew(xi);
        let phi_hat_sq = matrix_multiply(&phi_hat, &phi_hat);

        let mut result = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let ij = if i == j { 1.0 } else { 0.0 };
                result[i][j] = ij + phi_hat[i][j] + 0.5 * phi_hat_sq[i][j];
            }
        }
        return SO3(result);
    }

    // Rodrigues' formula
    let phi_hat = skew(xi);
    let phi_hat_sq = matrix_multiply(&phi_hat, &phi_hat);

    let sin_theta = xi_norm.sin();
    let cos_theta = xi_norm.cos();
    let sin_theta_over_theta = sin_theta / xi_norm;
    let one_minus_cos_over_theta_sq = (1.0 - cos_theta) / (xi_norm * xi_norm);

    let mut result = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let ij = if i == j { 1.0 } else { 0.0 };
            result[i][j] = ij
                + sin_theta_over_theta * phi_hat[i][j]
                + one_minus_cos_over_theta_sq * phi_hat_sq[i][j];
        }
    }

    SO3(result)
}

/// Computes the matrix logarithm for SO(3).
///
/// Maps a rotation matrix (Lie group element) to its tangent vector (Lie algebra element).
/// Uses a canonical quaternion and `2 atan2(||v||, w)` for the principal
/// rotation angle. This avoids trace/acos cancellation near identity and
/// the vanishing skew part at a half-turn.
///
/// # Arguments
/// * `R` - A rotation matrix
///
/// # Returns
/// The corresponding tangent vector (Lie algebra element)
///
/// # Note
/// For rotation matrices near the identity, uses a Taylor series for numerical stability.
#[must_use]
pub fn log(r: &SO3) -> [f64; 3] {
    let quaternion = crate::quaternion::UnitQuaternion::from(*r);
    let vector = quaternion.vector();
    let norm = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
    let scale = if norm < 1e-8 {
        // 2 asin(norm) / norm = 2 + norm²/3 + O(norm⁴).
        2.0 + norm * norm / 3.0
    } else {
        2.0 * norm.atan2(quaternion.scalar()) / norm
    };
    vector.map(|value| value * scale)
}

/// Multiplies two 3×3 matrices.
fn matrix_multiply(a: &Matrix3, b: &Matrix3) -> Matrix3 {
    let mut result = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            result[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    result
}
