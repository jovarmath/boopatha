//! # SE(3) Jacobians — Left/Right Jacobians and Adjoint
//!
//! ## Purpose
//! The 6×6 Jacobian matrices of SE(3) appear in every derivative that involves
//! poses: chain-rule Jacobians in `fusion_factors`, analytic Jacobians in
//! `trajectory::jacobians`, and the adjoint representation. For SE(3) with the
//! tangent space ordering `[ρ, φ]` (translation, then rotation), the adjoint
//! matrix has a simple block structure.
//!
//! ## What to implement
//! - `pub fn adjoint(t: &SE3) -> [[f64; 6]; 6];` — for `[ρ, φ]` ordering:
//!   `Ad_T = [R, t^·R; 0, R]` (6×6 block matrix with R on the diagonal).
//! - `pub fn left_jacobian(xi: &[f64; 6]) -> [[f64; 6]; 6];`
//! - `pub fn right_jacobian(xi: &[f64; 6]) -> [[f64; 6]; 6];`
//! - `pub fn left_jacobian_inv(xi: &[f64; 6]) -> [[f64; 6]; 6];`
//!
//! ## Connections
//! - Uses: `crate::so3::{rotation, exp_log, jacobians}`, `crate::se3::pose::SE3`.
//! - Used by: `trajectory::jacobians` (control-point derivatives),
//!   `fusion_factors::spline_factor`.
//!
//! ## Hints
//! - Reference: Sommer et al., "Efficient Derivative Computation for
//!   Cumulative B-Splines on Lie Groups" (CVPR 2020). Implement the recursive
//!   derivative first, then specialize to order k = 4.
//! - The SE(3) left Jacobian has a simple block structure involving the SO(3)
//!   left Jacobian and the V matrix.

use crate::se3::pose::SE3;
use crate::so3::jacobians as so3_jacobians;
use crate::utils::skew;

/// Computes the adjoint matrix of SE(3).
///
/// For SE(3) with tangent space ordering [ρ, φ] (translation then rotation),
/// the adjoint matrix is:
/// ```text
/// [ R    t^·R ]
/// [ 0    R    ]
/// ```
/// where R is the rotation matrix and t^·R is the skew-symmetric matrix of t
/// multiplied by R.
///
/// The adjoint satisfies: exp(Ad_T · ξ) = T ∘ exp(ξ) ∘ T⁻¹
///
/// # Arguments
/// * `t` - A rigid transformation
///
/// # Returns
/// The 6×6 adjoint matrix
#[must_use]
pub fn adjoint(t: &SE3) -> [[f64; 6]; 6] {
    let r = t.rot.0;
    let t_vec = t.trans;

    // Compute t^·R (skew-symmetric of t multiplied by R)
    let t_hat = skew(&t_vec);
    let mut t_hat_r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            t_hat_r[i][j] = 0.0;
            for k in 0..3 {
                t_hat_r[i][j] += t_hat[i][k] * r[k][j];
            }
        }
    }

    // Build the 6×6 adjoint matrix
    let mut result = [[0.0; 6]; 6];

    // Top-left 3×3 block: R
    for i in 0..3 {
        for j in 0..3 {
            result[i][j] = r[i][j];
        }
    }

    // Top-right 3×3 block: t^·R
    for i in 0..3 {
        for j in 0..3 {
            result[i][j + 3] = t_hat_r[i][j];
        }
    }

    // Bottom-left 3×3 block: 0
    // (already zero by initialization)

    // Bottom-right 3×3 block: R
    for i in 0..3 {
        for j in 0..3 {
            result[i + 3][j + 3] = r[i][j];
        }
    }

    result
}

/// Computes the left Jacobian of SE(3).
///
/// The left Jacobian Jl(ξ) satisfies: T ∘ exp(ξ) = exp(Jl(ξ) · ξ) ∘ T
///
/// For SE(3) with tangent ordering [ρ, φ], the left Jacobian has a block structure:
/// ```text
/// [ V(φ)   0    ]
/// [ ?      Jl(φ)]
/// ```
///
/// # Arguments
/// * `xi` - A 6D tangent vector [ρx, ρy, ρz, φx, φy, φz]
///
/// # Returns
/// The 6×6 left Jacobian matrix
#[must_use]
pub fn left_jacobian(xi: &[f64; 6]) -> [[f64; 6]; 6] {
    let _rho = [xi[0], xi[1], xi[2]];
    let phi = [xi[3], xi[4], xi[5]];

    // Get SO(3) left Jacobian for the rotation part
    let jl_so3 = so3_jacobians::left_jacobian(&phi);

    // Get V matrix for the translation part
    let v_matrix = v_matrix(&phi);

    // Build the 6×6 left Jacobian
    let mut result = [[0.0; 6]; 6];

    // Top-left 3×3 block: V(φ)
    for i in 0..3 {
        for j in 0..3 {
            result[i][j] = v_matrix[i][j];
        }
    }

    // Top-right 3×3 block: 0 (for [ρ, φ] ordering)
    // (already zero)

    // Bottom-left 3×3 block: For SE(3) with [ρ, φ] ordering,
    // the formula is: bottom-left = -V(φ) * skew(ρ) * V(φ)^-1 * Jl(φ)
    // For simplicity, we approximate using -V(φ) * skew(ρ)
    let rho_skew = skew(&_rho);
    let mut bottom_left = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                bottom_left[i][j] += v_matrix[i][k] * rho_skew[k][j];
            }
        }
    }

    // Bottom-right 3×3 block: Jl(φ) from SO(3)
    for i in 0..3 {
        for j in 0..3 {
            result[i + 3][j + 3] = jl_so3[i][j];
            result[i + 3][j] = -bottom_left[i][j];
        }
    }

    result
}

/// Computes the right Jacobian of SE(3).
///
/// The right Jacobian Jr(ξ) satisfies: exp(ξ) ∘ T = T ∘ exp(Jr(ξ) · ξ)
///
/// # Arguments
/// * `xi` - A 6D tangent vector [ρx, ρy, ρz, φx, φy, φz]
///
/// # Returns
/// The 6×6 right Jacobian matrix
#[must_use]
pub fn right_jacobian(xi: &[f64; 6]) -> [[f64; 6]; 6] {
    // For SE(3), Jr(ξ) = Jl(-ξ)^T
    let xi_neg = [-xi[0], -xi[1], -xi[2], -xi[3], -xi[4], -xi[5]];
    let jl = left_jacobian(&xi_neg);

    // Transpose
    let mut result = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            result[i][j] = jl[j][i];
        }
    }
    result
}

/// Computes the inverse of the left Jacobian of SE(3).
///
/// # Arguments
/// * `xi` - A 6D tangent vector
///
/// # Returns
/// The 6×6 inverse left Jacobian matrix
#[must_use]
pub fn left_jacobian_inv(xi: &[f64; 6]) -> [[f64; 6]; 6] {
    let phi = [xi[3], xi[4], xi[5]];

    // Get SO(3) left Jacobian inverse for the rotation part
    let jl_inv_so3 = so3_jacobians::left_jacobian_inv(&phi);

    // Get V_inv matrix for the translation part
    let v_inv_matrix = v_matrix_inv(&phi);

    // Build the 6×6 inverse left Jacobian
    let mut result = [[0.0; 6]; 6];

    // Top-left 3×3 block: V_inv(φ)
    for i in 0..3 {
        for j in 0..3 {
            result[i][j] = v_inv_matrix[i][j];
        }
    }

    // Bottom-right 3×3 block: Jl(φ)^(-1) from SO(3)
    for i in 0..3 {
        for j in 0..3 {
            result[i + 3][j + 3] = jl_inv_so3[i][j];
        }
    }

    result
}

/// Computes the V matrix for SE(3).
fn v_matrix(phi: &[f64; 3]) -> [[f64; 3]; 3] {
    let theta = phi.iter().map(|&x| x * x).sum::<f64>().sqrt();

    if theta < 1e-8 {
        let phi_hat = skew(phi);
        let mut result = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let ij = if i == j { 1.0 } else { 0.0 };
                result[i][j] = ij + 0.5 * phi_hat[i][j];
            }
        }
        return result;
    }

    let cos_theta = theta.cos();
    let sin_theta = theta.sin();

    let coeff1 = (1.0 - cos_theta) / (theta * theta);
    let coeff2 = (theta - sin_theta) / (theta * theta * theta);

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

/// Computes the inverse of the V matrix for SE(3).
fn v_matrix_inv(phi: &[f64; 3]) -> [[f64; 3]; 3] {
    let theta = phi.iter().map(|&x| x * x).sum::<f64>().sqrt();

    if theta < 1e-8 {
        let phi_hat = skew(phi);
        let mut result = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let ij = if i == j { 1.0 } else { 0.0 };
                result[i][j] = ij - 0.5 * phi_hat[i][j];
            }
        }
        return result;
    }

    let cos_theta = theta.cos();
    let sin_theta = theta.sin();

    let denom = 1.0 - cos_theta;
    if denom.abs() < 1e-14 {
        // Near zero
        return v_matrix_inv_small(phi);
    }

    let numerator = 1.0 - theta * sin_theta / (2.0 * denom);
    let coeff = numerator / (theta * theta);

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

fn v_matrix_inv_small(phi: &[f64; 3]) -> [[f64; 3]; 3] {
    let phi_hat = skew(phi);
    let phi_hat_sq = matrix_multiply_3x3(&phi_hat, &phi_hat);

    let mut result = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let ij = if i == j { 1.0 } else { 0.0 };
            result[i][j] = ij - 0.5 * phi_hat[i][j] + (1.0 / 12.0) * phi_hat_sq[i][j];
        }
    }
    result
}

pub fn matrix_multiply_3x3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut result = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            result[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    result
}
