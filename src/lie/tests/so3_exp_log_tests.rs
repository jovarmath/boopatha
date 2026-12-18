use lie::so3::exp_log::*;
use lie::so3::rotation::SO3;

#[test]
fn test_exp_identity() {
    let xi = [0.0, 0.0, 0.0];
    let r = exp(&xi);
    assert!(r.is_identity(1e-10));
}

#[test]
fn test_exp_log_identity() {
    let r = SO3::identity();
    let xi = log(&r);
    let r_back = exp(&xi);
    assert!(r_back.is_identity(1e-10));
}

#[test]
fn test_exp_small() {
    let xi = [0.001, 0.002, 0.003];
    let r = exp(&xi);
    let xi_back = log(&r);
    for i in 0..3 {
        assert!((xi[i] - xi_back[i]).abs() < 1e-10);
    }
}

#[test]
fn test_axis_angle_roundtrip() {
    let xi = [0.5, 0.0, 0.0];
    let r = exp(&xi);
    let xi_back = log(&r);
    for i in 0..3 {
        assert!((xi[i] - xi_back[i]).abs() < 1e-10);
    }
}

#[test]
fn test_exp_produces_valid_rotation() {
    let xi = [0.1, 0.2, 0.3];
    let r = exp(&xi);
    assert!(r.is_valid(1e-10));
}

#[test]
fn logarithm_preserves_tiny_rotation_scale() {
    for angle in [1e-12, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-3] {
        let tangent = [angle * 0.6, -angle * 0.8, 0.0];
        let recovered = log(&exp(&tangent));
        for axis in 0..3 {
            assert!((recovered[axis] - tangent[axis]).abs() < angle * 1e-12);
        }
    }
}

#[test]
fn logarithm_handles_half_turns_and_the_principal_branch() {
    for axis in [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.6, -0.8, 0.0],
    ] {
        for offset in [-1e-7, -1e-10, 0.0, 1e-10, 1e-7] {
            let angle = std::f64::consts::PI + offset;
            let rotation = exp(&axis.map(|value| value * angle));
            let recovered = log(&rotation);
            let norm = recovered
                .iter()
                .map(|value| value * value)
                .sum::<f64>()
                .sqrt();
            assert!((norm - (std::f64::consts::PI - offset.abs())).abs() < 1e-12);
            let roundtrip = exp(&recovered);
            for row in 0..3 {
                for col in 0..3 {
                    assert!((roundtrip.0[row][col] - rotation.0[row][col]).abs() < 1e-12);
                }
            }
        }
    }
}
