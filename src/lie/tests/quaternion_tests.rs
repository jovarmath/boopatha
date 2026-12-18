use lie::quaternion::*;
use lie::traits::lie_group::LieGroup;
use lie::traits::manifold::Manifold;

#[test]
fn test_identity() {
    let q = UnitQuaternion::identity();
    assert_eq!(q.0, [1.0, 0.0, 0.0, 0.0]);
}

#[test]
fn test_compose_inverse() {
    let q1 = UnitQuaternion::new([
        std::f64::consts::FRAC_1_SQRT_2,
        0.0,
        std::f64::consts::FRAC_1_SQRT_2,
        0.0,
    ]);
    let q1_inv = q1.inverse();
    let q2 = q1.compose(&q1_inv);
    assert!(q2.is_identity(1e-6));
}

#[test]
fn test_retract_local() {
    let q1 = UnitQuaternion::identity();
    let delta = [0.1, 0.2, 0.3];
    let q2 = q1.retract(&delta);
    let delta_back = q1.local(&q2);
    for i in 0..3 {
        assert!((delta[i] - delta_back[i]).abs() < 1e-6);
    }
}

#[test]
fn test_exp_log() {
    let delta = [0.1, 0.2, 0.3];
    let q = UnitQuaternion::exp(&delta);
    let delta_back = q.log();
    for i in 0..3 {
        assert!((delta[i] - delta_back[i]).abs() < 1e-10);
    }
}

#[test]
fn test_rotate() {
    // 180 degree rotation about z-axis
    let q = UnitQuaternion::new([0.0, 0.0, 0.0, 1.0]); // 180 deg about z
    let v = [1.0, 0.0, 0.0];
    let v_rot = q.rotate(&v);
    // Should be rotated to [-1, 0, 0]
    assert!((v_rot[0] - (-1.0)).abs() < 1e-6);
    assert!(v_rot[1].abs() < 1e-6);
    assert!(v_rot[2].abs() < 1e-6);
}
