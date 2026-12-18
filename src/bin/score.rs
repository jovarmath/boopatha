//! Offline common-sample trajectory evaluation with fixed metric scale.
#[path = "../slam/m3.rs"]
mod m3;
use clap::Parser;
use m3::*;
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Track = Vec<(f64, V3)>;

#[derive(Parser)]
struct Args {
    /// TUM files or run directories containing trajectory.tum.
    #[arg(required = true)]
    runs: Vec<PathBuf>,
    /// TUM or t,x,y,z CSV.
    #[arg(long)]
    reference: PathBuf,
    /// Use the NTU VIRAL prism lever arm.
    #[arg(long, conflicts_with = "dataset_info")]
    ntu: bool,
    /// JSON containing the T_body_reference matrix.
    #[arg(long)]
    dataset_info: Option<PathBuf>,
    #[arg(long, default_value_t = 60.)]
    prefix_s: f64,
    #[arg(long, default_value_t = 0.15)]
    max_gap_s: f64,
    #[arg(long)]
    output: Option<PathBuf>,
}
fn load(path: &Path, offset: Option<V3>) -> Result<Track> {
    let mut track = Track::new();
    for (i, line) in fs::read_to_string(path)?.lines().enumerate() {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() || (offset.is_none() && track.is_empty() && line == "t,x,y,z") {
            continue;
        }
        let row = line
            .replace(',', " ")
            .split_whitespace()
            .map(str::parse::<f64>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if row.len() < 4
            || row.iter().any(|x| !x.is_finite())
            || track.last().is_some_and(|p| p.0 >= row[0])
        {
            return Err(format!("{}:{} invalid row or timestamp", path.display(), i + 1).into());
        }
        let mut p = [row[1], row[2], row[3]];
        if let Some(v) = offset {
            if row.len() != 8 {
                return Err("expected eight TUM columns".into());
            }
            let q = [row[4], row[5], row[6]];
            let n = dot(q, q) + row[7] * row[7];
            if (n.sqrt() - 1.).abs() > 1e-3 {
                return Err("non-unit quaternion".into());
            }
            p = add(
                p,
                add(
                    v,
                    scale(cross(q, add(cross(q, v), scale(v, row[7]))), 2. / n),
                ),
            );
        }
        track.push((row[0], p));
    }
    if track.len() < 2 {
        return Err("expected at least two samples".into());
    }
    Ok(track)
}
fn sample(track: &Track, t: f64, gap: f64) -> Option<V3> {
    let i = track.partition_point(|x| x.0 <= t);
    let &(b, q) = track.get(i)?;
    let &(a, p) = track.get(i.checked_sub(1)?)?;
    (b - a <= gap).then(|| add(p, scale(sub(q, p), (t - a) / (b - a))))
}
fn mean(p: &[V3]) -> V3 {
    scale(p.iter().copied().fold([0.; 3], add), 1. / p.len() as f64)
}
// Kabsch alignment, with the reflection removed along the least constrained axis.
fn score(x: &[V3], y: &[V3], fit: usize, start: usize) -> Result<Value> {
    let (a, b) = (mean(&x[..fit]), mean(&y[..fit]));
    let mut h = faer::Mat::<f64>::zeros(3, 3);
    for (&p, &q) in x.iter().zip(y).take(fit) {
        let (p, q) = (sub(p, a), sub(q, b));
        for i in 0..3 {
            for j in 0..3 {
                h[(i, j)] += q[i] * p[j];
            }
        }
    }
    let svd = h.svd().map_err(|_| "alignment SVD failed")?;
    if svd.S().column_vector()[1] < 1e-8 {
        return Err("insufficient independent motion".into());
    }
    let matrix = |m: faer::MatRef<'_, f64>| -> M3 {
        std::array::from_fn(|i| std::array::from_fn(|j| m[(i, j)]))
    };
    let mut u = matrix(svd.U());
    let vt = tr(&matrix(svd.V()));
    let r = mm(&u, &vt);
    if dot(r[0], cross(r[1], r[2])) < 0. {
        for row in &mut u {
            row[2] *= -1.;
        }
    }
    let r = mm(&u, &vt);
    let mut d: Vec<_> = x
        .iter()
        .zip(y)
        .skip(start)
        .map(|(&p, &q)| norm(sub(mv(&r, sub(p, a)), sub(q, b))))
        .collect();
    d.sort_unstable_by(f64::total_cmp);
    let quantile = |p: f64| {
        let i = p * (d.len() - 1) as f64;
        let lo = d[i.floor() as usize];
        lo + (d[i.ceil() as usize] - lo) * i.fract()
    };
    Ok(
        json!({"samples":d.len(),"rmse_m":(d.iter().map(|x|x*x).sum::<f64>()/d.len() as f64).sqrt(),"median_m":quantile(0.5),"p95_m":quantile(0.95),"max_m":d.last()}),
    )
}
fn main() -> Result<()> {
    let args = Args::parse();
    if [args.prefix_s, args.max_gap_s]
        .iter()
        .any(|x| !x.is_finite() || *x <= 0.)
    {
        return Err("prefix and gap must be finite and positive".into());
    }
    let offset = if let Some(path) = args.dataset_info {
        let info: Value = serde_json::from_slice(&fs::read(path)?)?;
        let mut v = [0.; 3];
        for (i, x) in v.iter_mut().enumerate() {
            *x = info["T_body_reference"][i][3]
                .as_f64()
                .ok_or("missing T_body_reference translation")?;
        }
        v
    } else if args.ntu {
        [-0.293656, -0.012288, -0.273095]
    } else {
        [0.; 3]
    };
    let truth = load(&args.reference, None)?;
    let mut tracks = Vec::new();
    for path in &args.runs {
        let file = if path.is_dir() {
            path.join("trajectory.tum")
        } else {
            path.clone()
        };
        tracks.push(load(&file, Some(offset))?);
    }
    let cutoff = tracks.iter().map(|t| t[0].0).fold(f64::INFINITY, f64::min) + args.prefix_s;
    let mut y = Vec::new();
    let mut estimates = vec![Vec::new(); tracks.len()];
    let mut n = 0;
    for &(t, p) in &truth {
        if let Some(row) = tracks
            .iter()
            .map(|r| sample(r, t, args.max_gap_s))
            .collect::<Option<Vec<_>>>()
        {
            y.push(p);
            n += usize::from(t <= cutoff);
            for (x, q) in estimates.iter_mut().zip(row) {
                x.push(q);
            }
        }
    }
    if y.len() < 3 {
        return Err("insufficient common reference overlap".into());
    }
    let mut runs = json!({});
    for (path, x) in args.runs.iter().zip(estimates) {
        let later = if n >= 10 && y.len() - n >= 20 {
            score(&x, &y, n, n).ok()
        } else {
            None
        };
        runs[path.to_str().ok_or("non-UTF8 run path")?] =
            json!({"full_ate":score(&x,&y,y.len(),0)?,"later_flight":later});
    }
    let report = serde_json::to_string_pretty(
        &json!({"runs":runs,"reference":args.reference,"reference_samples_available":truth.len(),"common_reference_samples":y.len(),"prefix_reference_samples":n,"prefix_cutoff_timestamp_s":cutoff,"scale":1,"body_to_reference_point_m":offset,"maximum_interpolation_gap_s":args.max_gap_s}),
    )?;
    if let Some(path) = args.output {
        writeln!(fs::File::create_new(path)?, "{report}")?;
    }
    println!("{report}");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rigid_motion_and_scale() {
        let x = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let y = x.map(|[a, b, c]| [2. - b, 4. + a, c - 1.]);
        assert!(score(&x, &y, 4, 0).unwrap()["rmse_m"].as_f64().unwrap() < 1e-12);
        assert!(
            score(&x, &y.map(|p| scale(p, 2.)), 4, 0).unwrap()["rmse_m"]
                .as_f64()
                .unwrap()
                > 0.1
        );
        assert!(
            score(&x, &x.map(|[a, b, c]| [-a, b, c]), 4, 0).unwrap()["rmse_m"]
                .as_f64()
                .unwrap()
                > 0.1
        );
        assert!(score(&x, &[[0.; 3]; 4], 4, 0).is_err());
    }
    #[test]
    fn gaps() {
        let t = vec![(0., [0.; 3]), (1., [2.; 3])];
        assert_eq!(sample(&t, 0.5, 1.), Some([1.; 3]));
        for stamp in [-1., 1., 2.] {
            assert_eq!(sample(&t, stamp, 1.), None);
        }
        assert_eq!(sample(&t, 0.5, 0.1), None);
    }
}
