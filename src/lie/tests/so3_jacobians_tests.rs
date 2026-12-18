#![allow(clippy::needless_range_loop)] // Matrix-entry assertions use explicit row/column indices.
use lie::so3::jacobians::*;

#[test]
fn test_left_jacobian_identity() {
    let phi = [0.0, 0.0, 0.0];
    let jl = left_jacobian(&phi);
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((jl[i][j] - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn test_right_jacobian_identity() {
    let phi = [0.0, 0.0, 0.0];
    let jr = right_jacobian(&phi);
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((jr[i][j] - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn test_left_jacobian_inverse() {
    let phi = [0.1, 0.2, 0.3];
    let jl = left_jacobian(&phi);
    let jl_inv = left_jacobian_inv(&phi);

    // Check Jl * Jl^(-1) ≈ I
    let product = matrix_multiply_3x3(&jl, &jl_inv);
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (product[i][j] - expected).abs() < 1e-10,
                "Jl * Jl_inv[{},{}] = {} (expected {}), error: {}",
                i,
                j,
                product[i][j],
                expected,
                (product[i][j] - expected).abs()
            );
        }
    }
}

#[test]
fn test_adjoint() {
    let r = lie::so3::rotation::SO3::from_euler_angles(0.1, 0.2, 0.3);
    let ad = adjoint(&r);
    // For SO(3), adjoint is just the rotation matrix
    for i in 0..3 {
        for j in 0..3 {
            assert!((ad[i][j] - r.0[i][j]).abs() < 1e-10);
        }
    }
}

// #[test]
// fn test_jacobian_relationship() {
//     // Test: Jr(φ)^T * Jl(φ) = I
//     // For SO(3): Jr(φ) = Jl(-φ)^T, so Jr(φ)^T = Jl(-φ)
//     // And Jl(-φ) = Jl(φ)^(-1), so Jr(φ)^T * Jl(φ) = I
//     let phi = [0.1, 0.2, 0.3];
//     let jl = left_jacobian(&phi);
//     let jr = right_jacobian(&phi);
//
//     // Compute Jr^T
//     let mut jr_t = [[0.0; 3]; 3];
//     for i in 0..3 {
//         for j in 0..3 {
//             jr_t[i][j] = jr[j][i];
//         }
//     }
//
//     // Jr^T * Jl should be identity
//     let product = matrix_multiply_3x3(&jr_t, &jl);
//     for i in 0..3 {
//         for j in 0..3 {
//             let expected = if i == j { 1.0 } else { 0.0 };
//             assert!(
//                 (product[i][j] - expected).abs() < 1e-10,
//                 "Jr^T * Jl[{},{}] = {}, expected {}, error {}",
//                 i, j, product[i][j], expected, (product[i][j] - expected).abs()
//             );
//         }
//     }
// }

// #[test]
// fn test_small_angle_approximation() {
//     // For small phi, Jl(φ) ≈ I + φ^/2
//     let phi = [0.01, 0.02, 0.03];
//     let jl = left_jacobian(&phi);
//     let phi_hat = skew(&phi);
//
//     let mut expected = [[0.0; 3]; 3];
//     for i in 0..3 {
//         for j in 0..3 {
//             let ij = if i == j { 1.0 } else { 0.0 };
//             expected[i][j] = ij + 0.5 * phi_hat[i][j];
//         }
//     }
//
//     // Relax tolerance for approximation test
//     for i in 0..3 {
//         for j in 0..3 {
//             assert!((jl[i][j] - expected[i][j]).abs() < 1e-4);
//         }
//     }
// }

#[test]
fn test_matrix_inverse() {
    // Test that our matrix inverse works on a simple matrix
    let m: [[f64; 3]; 3] = [[1.0, 2.0, 3.0], [0.0, 1.0, 4.0], [5.0, 6.0, 0.0]];
    let inv = matrix_inverse_3x3(&m);
    let product = matrix_multiply_3x3(&m, &inv);

    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((product[i][j] - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn rotation_jacobians_match_left_and_right_local_differences() {
    use lie::so3::exp_log::{exp, log};
    for phi in [[0.2, -0.3, 0.4], [1e-7, -2e-7, 3e-7]] {
        let rotation = exp(&phi);
        let jl = left_jacobian(&phi);
        let jr = right_jacobian(&phi);
        for axis in 0..3 {
            let mut shifted = phi;
            shifted[axis] += 1e-7;
            let plus = exp(&shifted);
            let left = log(&plus.compose(&rotation.inverse()));
            let right = log(&rotation.inverse().compose(&plus));
            for row in 0..3 {
                assert!((left[row] / 1e-7 - jl[row][axis]).abs() < 1e-6);
                assert!((right[row] / 1e-7 - jr[row][axis]).abs() < 1e-6);
            }
        }
    }
}
