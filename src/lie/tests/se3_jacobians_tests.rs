#![allow(clippy::needless_range_loop)] // Matrix-entry assertions use explicit row/column indices.
use lie::se3::jacobians::*;
use lie::se3::pose::SE3;

#[test]
fn test_adjoint_identity() {
    let t = SE3::identity();
    let ad = adjoint(&t);
    for i in 0..6 {
        for j in 0..6 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((ad[i][j] - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn test_left_jacobian_identity() {
    let xi = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let jl = left_jacobian(&xi);
    for i in 0..6 {
        for j in 0..6 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((jl[i][j] - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn test_right_jacobian_identity() {
    let xi = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let jr = right_jacobian(&xi);
    for i in 0..6 {
        for j in 0..6 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((jr[i][j] - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn test_left_jacobian_pure_rotation() {
    let xi = [0.0, 0.0, 0.0, 0.1, 0.2, 0.3];
    let jl = left_jacobian(&xi);
    // Top-left should be V(φ) ≈ I for small φ
    // Bottom-right should be Jl(φ) from SO(3)
    assert!((jl[0][0] - 1.0).abs() < 0.1);
}
