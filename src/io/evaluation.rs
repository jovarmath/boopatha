//! Offline receiver comparison. Reference measurements never enter the estimator.
use super::math::{norm, sub};
use crate::Result;
use lie::UnitQuaternion;
use std::path::Path;

/// Load an offline reference as `(unix ns, [x, y, z])` samples.
///
/// Two formats are accepted:
/// - CSV `t,x,y,z` with a header line (`t` in unix seconds), or
/// - a `.traj` file (`#fields t,l,px,py,pz,qx,qy,qz,qw,...`) whose `t` is seconds since UTC
///   midnight of the recording day; `frame_in_body` (the body→reference
///   extrinsic from `/tf_static`, `[tx,ty,tz,qx,qy,qz,qw]`) then converts each
///   reference-frame pose to the body frame using its own quaternion.
pub fn load_reference(
    path: &Path,
    first_pose_ns: i64,
    frame_in_body: Option<[f64; 7]>,
) -> Result<Vec<(i64, [f64; 3])>> {
    let text = std::fs::read_to_string(path)?;
    let mut lines = text.lines();
    let first = lines.next().unwrap_or("");
    if first.starts_with('#') {
        // `.traj`: find the #fields column indices.
        let mut fields: Vec<String> = Vec::new();
        for line in std::iter::once(first).chain(lines.by_ref()) {
            if let Some(rest) = line.strip_prefix("#fields") {
                fields = rest.split(',').map(|f| f.trim().to_owned()).collect();
                break;
            }
        }
        if fields.is_empty() {
            return Err(".traj reference is missing its #fields header".into());
        }
        let col = |name: &str| fields.iter().position(|f| f == name);
        let (it, ip, iq) = (
            col("t").ok_or(".traj reference has no t column")?,
            [col("px"), col("py"), col("pz")],
            [col("qx"), col("qy"), col("qz"), col("qw")],
        );
        if ip.iter().any(Option::is_none) {
            return Err(".traj reference is missing px/py/pz columns".into());
        }
        let has_quat = iq.iter().all(Option::is_some);
        // `t` counts seconds since UTC midnight of the recording day.
        let day_ns = first_pose_ns.div_euclid(86_400_000_000_000) * 86_400_000_000_000;
        // body→reference extrinsic: the lever arm expressed in the reference
        // frame, `t_ref_base = −R_body_refᵀ · t_body_ref`.
        let lever_t = match (frame_in_body, has_quat) {
            (Some(f), true) => {
                let r = UnitQuaternion::new([f[6], f[3], f[4], f[5]]).to_rotation_matrix();
                [
                    -(r[0][0] * f[0] + r[1][0] * f[1] + r[2][0] * f[2]),
                    -(r[0][1] * f[0] + r[1][1] * f[1] + r[2][1] * f[2]),
                    -(r[0][2] * f[0] + r[1][2] * f[1] + r[2][2] * f[2]),
                ]
            }
            _ => [0.; 3],
        };
        let mut out = Vec::new();
        for line in lines {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let values: Vec<f64> = line
                .split(',')
                .map(|v| v.trim().parse::<f64>())
                .collect::<std::result::Result<_, _>>()?;
            if values.len() < fields.len() || values.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let ns = day_ns + (values[it] * 1e9).round() as i64;
            let mut p = [
                values[ip[0].unwrap()],
                values[ip[1].unwrap()],
                values[ip[2].unwrap()],
            ];
            if has_quat {
                let rw = UnitQuaternion::new([
                    values[iq[3].unwrap()],
                    values[iq[0].unwrap()],
                    values[iq[1].unwrap()],
                    values[iq[2].unwrap()],
                ])
                .to_rotation_matrix();
                for i in 0..3 {
                    p[i] += rw[i][0] * lever_t[0] + rw[i][1] * lever_t[1] + rw[i][2] * lever_t[2];
                }
            }
            out.push((ns, p));
        }
        if out.is_empty() {
            return Err(".traj reference contains no usable samples".into());
        }
        Ok(out)
    } else {
        // CSV `t,x,y,z` with a header line.
        let mut out = Vec::new();
        for line in lines {
            let values = line
                .split(',')
                .take(4)
                .map(str::parse::<f64>)
                .collect::<std::result::Result<Vec<_>, _>>()?;
            if values.len() != 4 || values.iter().any(|v| !v.is_finite()) {
                continue;
            }
            out.push((
                (values[0] * 1e9).round() as i64,
                [values[1], values[2], values[3]],
            ));
        }
        if out.is_empty() {
            return Err("reference CSV contains no usable samples".into());
        }
        Ok(out)
    }
}

#[cfg(test)]
pub fn evaluate_file(
    trajectory: &Path,
    reference: &Path,
    prefix_s: f64,
    frame_in_body: Option<[f64; 7]>,
) -> Result<serde_json::Value> {
    let mut poses = Vec::new();
    for line in std::fs::read_to_string(trajectory)?
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
    {
        let row = line
            .split_whitespace()
            .map(str::parse::<f64>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if row.len() != 8 {
            return Err("invalid evaluation pose".into());
        }
        poses.push(((row[0] * 1e9).round() as i64, [row[1], row[2], row[3]]));
    }
    evaluate_with(&poses, reference, prefix_s, frame_in_body)
}

/// `frame_in_body` is the optional body→reference extrinsic
/// `[tx,ty,tz,qx,qy,qz,qw]` used to express `.traj` references in the body
/// frame (see [`load_reference`]).
pub fn evaluate_with(
    poses: &[(i64, [f64; 3])],
    reference: &Path,
    prefix_s: f64,
    frame_in_body: Option<[f64; 7]>,
) -> Result<serde_json::Value> {
    let first = poses.first().ok_or("empty evaluation trajectory")?.0;
    let samples = load_reference(reference, first, frame_in_body)?;
    let mut pairs = Vec::new();
    for (ns, r) in &samples {
        let right = poses.partition_point(|p| p.0 <= *ns);
        if right == 0 || right >= poses.len() {
            continue;
        }
        let a = poses[right - 1];
        let b = poses[right];
        if b.0 - a.0 > 500_000_000 {
            continue;
        }
        let u = (*ns - a.0) as f64 / (b.0 - a.0) as f64;
        let estimate = std::array::from_fn(|i| a.1[i] + u * (b.1[i] - a.1[i]));
        pairs.push((*ns, estimate, *r));
    }
    if pairs.len() < 3 {
        return Err("reference does not overlap the estimated trajectory in time".into());
    }
    // Absolute trajectory error: yaw and translation fitted on every sample
    // (gravity fixes roll and pitch; LiDAR fixes the scale).
    let all: Vec<_> = pairs.iter().collect();
    let (yaw, offset) = align(&all).ok_or("reference samples have insufficient motion")?;
    let ate = errors(&all, yaw, offset);
    let mut result = serde_json::json!({
        "reference_samples": pairs.len(),
        "ate": {
            "alignment": "yaw and translation fitted on all samples; metric scale one",
            "horizontal_rmse_m": ate.0, "vertical_rmse_m": ate.1, "rmse_3d_m": ate.2, "max_error_m": ate.3,
            "alignment_yaw_rad": yaw,
        },
    });
    // Forward accuracy: aligned on a prefix only, evaluated on the rest.
    let (training, held): (Vec<_>, Vec<_>) = pairs
        .iter()
        .partition(|p| (p.0 - first) as f64 * 1e-9 <= prefix_s);
    if training.len() >= 10
        && held.len() >= 20
        && let Some((yaw, offset)) = align(&training)
    {
        let e = errors(&held, yaw, offset);
        result["prefix"] = serde_json::json!({
            "alignment": "yaw and translation fitted on a prefix; evaluated on the rest",
            "alignment_prefix_s": prefix_s, "alignment_samples": training.len(), "held_out_samples": held.len(),
            "held_out_horizontal_rmse_m": e.0, "held_out_vertical_rmse_m": e.1, "held_out_3d_rmse_m": e.2,
            "held_out_max_error_m": e.3, "alignment_yaw_rad": yaw,
        });
    }
    Ok(result)
}

type Pair = (i64, [f64; 3], [f64; 3]);

/// Yaw and translation that map estimates onto the reference (least squares).
fn align(pairs: &[&Pair]) -> Option<(f64, [f64; 3])> {
    let n = pairs.len() as f64;
    let p: [f64; 3] = std::array::from_fn(|i| pairs.iter().map(|x| x.1[i]).sum::<f64>() / n);
    let q: [f64; 3] = std::array::from_fn(|i| pairs.iter().map(|x| x.2[i]).sum::<f64>() / n);
    let (mut cosine, mut sine) = (0., 0.);
    for x in pairs {
        let a = sub(x.1, p);
        let b = sub(x.2, q);
        cosine += a[0] * b[0] + a[1] * b[1];
        sine += a[0] * b[1] - a[1] * b[0];
    }
    if cosine.hypot(sine) < 1e-6 {
        return None;
    }
    let yaw = sine.atan2(cosine);
    Some((yaw, sub(q, rotate(yaw, p))))
}

fn rotate(yaw: f64, v: [f64; 3]) -> [f64; 3] {
    let (s, c) = yaw.sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]
}

/// Horizontal, vertical and 3-D RMSE and the maximum error after alignment.
fn errors(pairs: &[&Pair], yaw: f64, offset: [f64; 3]) -> (f64, f64, f64, f64) {
    let (mut xy, mut z, mut max) = (0., 0., 0f64);
    for x in pairs {
        let r = rotate(yaw, x.1);
        let e = sub(std::array::from_fn(|i| r[i] + offset[i]), x.2);
        xy += e[0] * e[0] + e[1] * e[1];
        z += e[2] * e[2];
        max = max.max(norm(e));
    }
    let n = pairs.len() as f64;
    ((xy / n).sqrt(), (z / n).sqrt(), ((xy + z) / n).sqrt(), max)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn traj_reference_uses_utc_midnight_time_base_and_lever_arm() {
        let dir = std::env::temp_dir().join(format!("boopatha-traj-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let day_ns = 100 * 86_400_000_000_000;
        let path = dir.join("ref.traj");
        std::fs::write(
            &path,
            "#fields t,l,px,py,pz,qx,qy,qz,qw,vx,vy,vz\n\
             100.0,0.0,10.0,20.0,3.0,0.0,0.0,0.0,1.0,0,0,0\n\
             100.5,0.0,11.0,20.0,3.0,0.0,0.0,0.0,1.0,0,0,0\n",
        )
        .unwrap();
        // No lever: t=100s → day_ns + 100e9.
        let s = load_reference(&path, day_ns + 50_000_000_000, None).unwrap();
        assert_eq!(s.len(), 2);
        assert_eq!(s[0].0, day_ns + 100_000_000_000);
        assert_eq!(s[1].1, [11.0, 20.0, 3.0]);
        // Lever arm +x in body, identity reference rotation → base = ref − (1,0,0).
        let s = load_reference(
            &path,
            day_ns + 50_000_000_000,
            Some([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        )
        .unwrap();
        assert!((s[0].1[0] - 9.0).abs() < 1e-9, "{:?}", s[0].1);
        // CSV still works.
        let csv = dir.join("ref.csv");
        std::fs::write(&csv, "t,x,y,z\n1.5,1,2,3\n2.5,4,5,6\n").unwrap();
        let s = load_reference(&csv, day_ns, None).unwrap();
        assert_eq!(s[0], (1_500_000_000, [1.0, 2.0, 3.0]));
        std::fs::remove_dir_all(&dir).unwrap();
    }
    #[test]
    fn ate_aligns_yaw_and_offset_and_needs_no_prefix() {
        let dir = std::env::temp_dir().join(format!("boopatha-ate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Estimate on a circle; reference rotated by 0.7 rad and shifted,
        // with one sample 1 m off in z.
        let poses: Vec<(i64, [f64; 3])> = (0..200)
            .map(|i| {
                let a = i as f64 * 0.05;
                (i as i64 * 100_000_000, [10. * a.cos(), 10. * a.sin(), 0.])
            })
            .collect();
        let mut csv = String::from("t,x,y,z\n");
        for k in 0..19 {
            let (ns, p) = poses[k * 10 + 5];
            let r = rotate(0.7, p);
            let z = if k == 7 { 1. } else { 0. };
            csv += &format!(
                "{},{},{},{}\n",
                ns as f64 * 1e-9,
                r[0] + 300.,
                r[1] - 50.,
                r[2] + 2. + z
            );
        }
        let path = dir.join("ref.csv");
        std::fs::write(&path, csv).unwrap();
        let result = evaluate_with(&poses, &path, 5., None).unwrap();
        let ate = &result["ate"];
        assert!(
            ate["horizontal_rmse_m"].as_f64().unwrap() < 1e-6,
            "{result}"
        );
        let z = 18f64.sqrt() / 19.;
        assert!(
            (ate["vertical_rmse_m"].as_f64().unwrap() - z).abs() < 1e-3,
            "{result}"
        );
        assert!((ate["alignment_yaw_rad"].as_f64().unwrap() - 0.7).abs() < 1e-9);
        // 19 samples: too few for the prefix split, which is then omitted.
        assert!(result.get("prefix").is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }
    #[test]
    #[ignore = "evaluates every TUM trajectory of a saved run against the reference of a profile"]
    fn saved_run_accuracy() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let run = std::path::PathBuf::from(
            std::env::var_os("BOOPATHA_EVALUATION_OUTPUT").expect("set BOOPATHA_EVALUATION_OUTPUT"),
        );
        let profile = std::path::PathBuf::from(
            std::env::var_os("BOOPATHA_PROFILE").expect("set BOOPATHA_PROFILE"),
        );
        let config = crate::io::config::Config::load(&root.join(profile)).unwrap();
        let reference = root.join(config.reference.expect("profile has no reference"));
        let mut report = serde_json::json!({});
        for entry in std::fs::read_dir(&run).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "tum") {
                let rows = std::fs::read_to_string(&path).unwrap().lines().count();
                let duration = |i: usize| {
                    std::fs::read_to_string(&path)
                        .unwrap()
                        .lines()
                        .nth(i)
                        .unwrap()
                        .split_whitespace()
                        .next()
                        .unwrap()
                        .parse::<f64>()
                        .unwrap()
                };
                let prefix = (duration(rows - 1) - duration(0)) / 3.;
                report[path.file_name().unwrap().to_string_lossy().as_ref()] = match evaluate_file(
                    &path,
                    &reference,
                    prefix,
                    config.reference_frame_in_body,
                ) {
                    Ok(r) => r,
                    Err(e) => serde_json::json!({"error": e.to_string()}),
                };
            }
        }
        println!("ACCURACY {}", serde_json::to_string(&report).unwrap());
    }
}
