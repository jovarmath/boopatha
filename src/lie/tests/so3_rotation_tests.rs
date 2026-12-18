use lie::so3::rotation::*;
use lie::traits::manifold::Manifold;

#[test]
fn test_identity() {
    let r = SO3::identity();
    let expected = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    assert_eq!(r.0, expected);
}

#[test]
fn test_compose_inverse() {
    let r1 = SO3::from_euler_angles(0.1, 0.2, 0.3);
    let r1_inv = r1.inverse();
    let r2 = r1.compose(&r1_inv);
    assert!(r2.is_identity(EPS));
}

#[test]
fn test_act() {
    let r = SO3::rotation_z(std::f64::consts::PI / 2.0);
    let p = [1.0, 0.0, 0.0];
    let p_rot = r.act(&p);
    // 90 degree rotation about z: [1,0,0] -> [0,1,0]
    assert!((p_rot[0] - 0.0).abs() < EPS);
    assert!((p_rot[1] - 1.0).abs() < EPS);
    assert!((p_rot[2] - 0.0).abs() < EPS);
}

#[test]
fn test_retract_local() {
    let r1 = SO3::identity();
    let delta = [0.1, 0.2, 0.3];
    let r2 = r1.retract(&delta);
    let delta_back = r1.local(&r2);
    for i in 0..3 {
        assert!((delta[i] - delta_back[i]).abs() < 1e-6);
    }
}

#[test]
fn test_valid() {
    let r = SO3::identity();
    assert!(r.is_valid(EPS));
}

#[test]
fn test_axis_angle() {
    let axis = [0.0, 0.0, 1.0];
    let angle = std::f64::consts::PI / 2.0;
    let r = SO3::from_axis_angle(axis, angle);
    let p = [1.0, 0.0, 0.0];
    let p_rot = r.act(&p);
    // 90 degree rotation about z
    assert!((p_rot[0] - 0.0).abs() < EPS);
    assert!((p_rot[1] - 1.0).abs() < EPS);
    assert!((p_rot[2] - 0.0).abs() < EPS);
}
