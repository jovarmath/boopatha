use lie::se3::pose::*;
use lie::so3::rotation::SO3;
use lie::traits::manifold::Manifold;

#[test]
fn test_identity() {
    let t = SE3::identity();
    assert!(t.rot.is_identity(1e-10));
    assert!(t.trans == [0.0, 0.0, 0.0]);
}

#[test]
fn test_compose_inverse() {
    let t1 = SE3 {
        rot: SO3::from_euler_angles(0.1, 0.2, 0.3),
        trans: [1.0, 2.0, 3.0],
    };
    let t1_inv = t1.inverse();
    let t2 = t1.compose(&t1_inv);
    assert!(t2.is_identity(1e-6));
}

#[test]
fn test_act() {
    let rot = SO3::rotation_z(std::f64::consts::PI / 2.0);
    let trans = [1.0, 0.0, 0.0];
    let t = SE3 { rot, trans };
    let p = [0.0, 0.0, 0.0];
    let p_trans = t.act(&p);
    // Rotation: [0,0,0] rotated 90 deg about z is still [0,0,0]
    // Then translation: [0,0,0] + [1,0,0] = [1,0,0]
    assert!((p_trans[0] - 1.0).abs() < 1e-10);
    assert!(p_trans[1].abs() < 1e-10);
    assert!(p_trans[2].abs() < 1e-10);
}

#[test]
fn test_act_point() {
    let rot = SO3::identity();
    let trans = [1.0, 2.0, 3.0];
    let t = SE3 { rot, trans };
    let p = [4.0, 5.0, 6.0];
    let p_trans = t.act(&p);
    // Pure translation: p + t
    assert!((p_trans[0] - 5.0).abs() < 1e-10);
    assert!((p_trans[1] - 7.0).abs() < 1e-10);
    assert!((p_trans[2] - 9.0).abs() < 1e-10);
}

#[test]
fn test_retract_local() {
    let t1 = SE3::identity();
    let delta = [0.0, 0.0, 0.0, 0.1, 0.2, 0.3]; // [ρ, φ]
    let t2 = t1.retract(&delta);
    let delta_back = t1.local(&t2);
    for i in 0..6 {
        assert!((delta[i] - delta_back[i]).abs() < 1e-6);
    }
}
