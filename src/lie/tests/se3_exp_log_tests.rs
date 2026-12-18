use lie::se3::exp_log::*;
use lie::se3::pose::SE3;

#[test]
fn small_rotations_preserve_metric_translation_and_log_derivatives() {
    for angle in [0., 1e-10, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2] {
        let xi = [15., -9., 2., angle, -angle * 0.3, angle * 0.7];
        let recovered = log(&exp(&xi));
        for i in 0..6 {
            assert!(
                (xi[i] - recovered[i]).abs() < 2e-11,
                "angle={angle} axis={i}: {}",
                recovered[i]
            );
        }
    }
    let trans = [15., -9., 2.];
    for angle in [1e-9, 1e-7, 1e-6, 1e-5] {
        let p = SE3::from_parts(lie::so3::exp_log::exp(&[0., 0., angle]), trans);
        let r = log(&p);
        // d(V^-1(phi)t)/d(phi_z) = -0.5 * z cross t at zero.
        assert!(((r[0] - trans[0]) / angle + 4.5).abs() < 2e-5);
        assert!(((r[1] - trans[1]) / angle + 7.5).abs() < 2e-5);
    }
}

#[test]
fn test_exp_identity() {
    let xi = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let t = exp(&xi);
    assert!(t.is_identity(1e-10));
}

#[test]
fn test_exp_log_identity() {
    let t = SE3::identity();
    let xi = log(&t);
    let t_back = exp(&xi);
    assert!(t_back.is_identity(1e-10));
}

#[test]
fn test_exp_small() {
    let xi = [0.001, 0.002, 0.003, 0.001, 0.002, 0.003];
    let t = exp(&xi);
    let xi_back = log(&t);
    for i in 0..6 {
        assert!((xi[i] - xi_back[i]).abs() < 1e-8);
    }
}

#[test]
fn test_pure_translation() {
    let xi = [1.0, 2.0, 3.0, 0.0, 0.0, 0.0];
    let t = exp(&xi);
    assert!(t.rot.is_identity(1e-10));
    assert!((t.trans[0] - 1.0).abs() < 1e-10);
    assert!((t.trans[1] - 2.0).abs() < 1e-10);
    assert!((t.trans[2] - 3.0).abs() < 1e-10);
}

#[test]
fn test_pure_rotation() {
    let xi = [0.0, 0.0, 0.0, 0.1, 0.2, 0.3];
    let t = exp(&xi);
    let xi_back = log(&t);
    // Translation part should be zero
    assert!(xi_back[0].abs() < 1e-10);
    assert!(xi_back[1].abs() < 1e-10);
    assert!(xi_back[2].abs() < 1e-10);
    // Rotation part should match
    for i in 0..3 {
        assert!((xi[i + 3] - xi_back[i + 3]).abs() < 1e-8);
    }
}

#[test]
fn test_exp_produces_valid_se3() {
    let xi = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    let t = exp(&xi);
    // SE3 is always valid by construction
    assert!(t.rot.is_valid(1e-10));
}
