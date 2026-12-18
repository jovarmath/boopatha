//! # SO(3) Jacobians — Left/Right Jacobians and Adjoint
//!
//! The 3×3 Jacobian matrices of SO(3) appear in every derivative that involves
//! rotations: chain-rule Jacobians in `fusion_factors`, analytic Jacobians in
//! `trajectory::jacobians`, and the adjoint representation.

use crate::utils::skew;

/// Computes the left Jacobian of SO(3).
///
/// The left Jacobian Jl(φ) satisfies: exp(φ^)·v = Jl(φ)·v
///
/// Uses the closed-form formula:
/// Jl(φ) = I + (1-cosθ)/θ² * φ^ + (θ-sinθ)/θ³ * (φ^)^2
/// where θ = ||φ|| and φ^ is the skew-symmetric matrix of φ.
///
/// # Arguments
/// * `phi` - A 3D tangent vector
///
/// # Returns
/// The 3×3 left Jacobian matrix
#[must_use]
pub fn left_jacobian(phi: &[f64; 3]) -> [[f64; 3]; 3] {
    let phi_norm = phi.iter().map(|&x| x * x).sum::<f64>().sqrt();

    // Handle small phi using Taylor series approximation
    if phi_norm < 1e-8 {
        // Jl(φ) ≈ I + φ^/2 + (φ^)^2 / 6
        let phi_hat = skew(phi);
        let phi_hat_sq = matrix_multiply_3x3(&phi_hat, &phi_hat);

        let mut result = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let ij = if i == j { 1.0 } else { 0.0 };
                result[i][j] = ij + 0.5 * phi_hat[i][j] + (1.0 / 6.0) * phi_hat_sq[i][j];
            }
        }
        return result;
    }

    let theta = phi_norm;
    let cos_theta = theta.cos();
    let sin_theta = theta.sin();

    // Precompute coefficients
    let coeff1 = (1.0 - cos_theta) / (theta * theta);
    let coeff2 = (theta - sin_theta) / (theta * theta * theta);

    // Compute φ^ and (φ^)^2
    let phi_hat = skew(phi);
    let phi_hat_sq = matrix_multiply_3x3(&phi_hat, &phi_hat);

    // Build Jl: Jl(φ) = I + coeff1 * φ^ + coeff2 * (φ^)^2
    let mut result = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let ij = if i == j { 1.0 } else { 0.0 };
            result[i][j] = ij + coeff1 * phi_hat[i][j] + coeff2 * phi_hat_sq[i][j];
        }
    }

    result
}

/// Computes the right Jacobian of SO(3).
///
/// The right Jacobian Jr(φ) satisfies: v·exp(φ^) = Jr(φ)·v
///
/// For SO(3), Jr(φ) = Jl(-φ).
///
/// # Arguments
/// * `phi` - A 3D tangent vector
///
/// # Returns
/// The 3×3 right Jacobian matrix
#[must_use]
pub fn right_jacobian(phi: &[f64; 3]) -> [[f64; 3]; 3] {
    // Jr(φ) = Jl(-φ)
    let phi_neg = [-phi[0], -phi[1], -phi[2]];
    left_jacobian(&phi_neg)
}

/// Computes the inverse of the left Jacobian of SO(3).
///
/// The inverse left Jacobian satisfies: Jl(φ)^(-1) * Jl(φ) = I
///
/// Uses explicit matrix inversion for numerical stability.
///
/// # Arguments
/// * `phi` - A 3D tangent vector
///
/// # Returns
/// The 3×3 inverse left Jacobian matrix
#[must_use]
pub fn left_jacobian_inv(phi: &[f64; 3]) -> [[f64; 3]; 3] {
    // Compute the inverse of Jl(phi) using explicit 3x3 matrix inversion
    let jl = left_jacobian(phi);
    matrix_inverse_3x3(&jl)
}

/// Computes the adjoint matrix for SO(3).
///
/// For SO(3), the adjoint is the rotation matrix itself.
///
/// # Arguments
/// * `R` - A rotation matrix
///
/// # Returns
/// The 3×3 adjoint matrix (which is just R for SO(3))
#[must_use]
pub fn adjoint(r: &crate::so3::rotation::SO3) -> [[f64; 3]; 3] {
    r.0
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

/// Computes the determinant of a 3×3 matrix.
fn matrix_determinant_3x3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Computes the inverse of a 3×3 matrix.
/// Uses the adjugate matrix method: inv(A) = adj(A) / det(A)
pub fn matrix_inverse_3x3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let det = matrix_determinant_3x3(m);

    // Handle singular or near-singular matrices
    if det.abs() < 1e-12 {
        // Fall back to transpose for orthogonal-ish matrices
        return std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]));
    }

    let inv_det = 1.0 / det;

    // Compute the adjugate (transpose of cofactor matrix)
    let mut adj = [[0.0; 3]; 3];

    // Cofactor for (0,0)
    adj[0][0] = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    // Cofactor for (1,0)
    adj[0][1] = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    // Cofactor for (2,0)
    adj[0][2] = m[0][1] * m[1][2] - m[0][2] * m[1][1];

    // Cofactor for (0,1)
    adj[1][0] = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    // Cofactor for (1,1)
    adj[1][1] = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    // Cofactor for (2,1)
    adj[1][2] = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);

    // Cofactor for (0,2)
    adj[2][0] = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    // Cofactor for (1,2)
    adj[2][1] = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    // Cofactor for (2,2)
    adj[2][2] = m[0][0] * m[1][1] - m[0][1] * m[1][0];

    // Scale by inverse determinant
    let mut result = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            result[i][j] = adj[i][j] * inv_det;
        }
    }

    result
}
