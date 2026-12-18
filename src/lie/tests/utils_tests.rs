use lie::utils::*;

#[test]
fn test_skew_vee_identity() {
    let v = [1.0, 2.0, 3.0];
    let s = skew(&v);
    let v_back = vee(&s);
    // Should be exact for skew-symmetric matrices
    assert!((v[0] - v_back[0]).abs() < 1e-14);
    assert!((v[1] - v_back[1]).abs() < 1e-14);
    assert!((v[2] - v_back[2]).abs() < 1e-14);
}

#[test]
fn test_hat_equals_skew() {
    let v = [1.0, 2.0, 3.0];
    assert_eq!(hat(&v), skew(&v));
}

#[test]
fn test_cross_matrix_equals_skew() {
    let v = [1.0, 2.0, 3.0];
    assert_eq!(cross_matrix(&v), skew(&v));
}

#[test]
fn test_cross_product() {
    let v = [1.0, 0.0, 0.0];
    let w = [0.0, 1.0, 0.0];
    let v_cross_w = cross(&v, &w);
    assert!((v_cross_w[0] - 0.0).abs() < 1e-14);
    assert!((v_cross_w[1] - 0.0).abs() < 1e-14);
    assert!((v_cross_w[2] - 1.0).abs() < 1e-14);
}

#[test]
fn test_cross_matrix_vector() {
    let v = [1.0, 2.0, 3.0];
    let w = [4.0, 5.0, 6.0];
    let cm = cross_matrix(&v);
    // C(v) * w = v × w
    let result = [
        cm[0][0] * w[0] + cm[0][1] * w[1] + cm[0][2] * w[2],
        cm[1][0] * w[0] + cm[1][1] * w[1] + cm[1][2] * w[2],
        cm[2][0] * w[0] + cm[2][1] * w[1] + cm[2][2] * w[2],
    ];
    let expected = cross(&v, &w);
    for i in 0..3 {
        assert!((result[i] - expected[i]).abs() < 1e-14);
    }
}
