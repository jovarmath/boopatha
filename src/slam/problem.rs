//! Dense normal equations of one factor and the square-root form used to
//! collapse frozen LiDAR associations into a prior.
//!
//! A factor touches a few dozen parameters (its spline control points, a
//! bias block, gravity, anchors), so dense algebra costs microseconds. The
//! expensive part is residual/Jacobian evaluation for the thousands of LiDAR
//! returns, which the caller parallelizes into per-thread [`Normal`]
//! accumulators.

/// Maximum Jacobian columns of a single factor: four control points, a bias block, gravity.
pub const MAXC: usize = 33;

#[derive(Clone)]
pub struct Normal {
    pub n: usize,
    /// Row-major `n × n` Gauss–Newton Hessian `Σ wJᵀJ`.
    pub h: Vec<f64>,
    /// Gradient `Σ wJᵀr`.
    pub g: Vec<f64>,
    /// Robust cost.
    pub cost: f64,
}

impl Normal {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            h: vec![0.; n * n],
            g: vec![0.; n],
            cost: 0.,
        }
    }

    /// Add rows `r` (dimension `M`) whose Jacobian columns `a` map to state
    /// columns `cols[a]`; `w` is the IRLS weight, `cost` the robust cost.
    #[inline]
    pub fn add<const M: usize>(
        &mut self,
        r: &[f64; M],
        j: &[[f64; MAXC]; M],
        cols: &[usize],
        w: f64,
        cost: f64,
    ) {
        let n = self.n;
        for (a, &ca) in cols.iter().enumerate() {
            let mut ga = 0.;
            for m in 0..M {
                ga += j[m][a] * r[m];
            }
            self.g[ca] += w * ga;
            let row = &mut self.h[ca * n..ca * n + n];
            for (b, &cb) in cols.iter().enumerate() {
                let mut s = 0.;
                for m in 0..M {
                    s += j[m][a] * j[m][b];
                }
                row[cb] += w * s;
            }
        }
        self.cost += cost;
    }

    /// One scalar row over two contiguous column blocks: `ja` from `ca`
    /// and `jb` from `cb` (the blocks must not overlap).
    #[inline]
    pub fn add_row_split<const A: usize, const B: usize>(
        &mut self,
        r: f64,
        ja: &[f64; A],
        ca: usize,
        jb: &[f64; B],
        cb: usize,
        w: f64,
        cost: f64,
    ) {
        let n = self.n;
        let blocks: [(&[f64], usize); 2] = [(ja, ca), (jb, cb)];
        for (j, c) in blocks {
            for a in 0..j.len() {
                let wa = w * j[a];
                self.g[c + a] += wa * r;
                for (k, d) in blocks {
                    let row = &mut self.h[(c + a) * n + d..(c + a) * n + d + k.len()];
                    for b in 0..k.len() {
                        row[b] += wa * k[b];
                    }
                }
            }
        }
        self.cost += cost;
    }

    pub fn merge(mut self, other: Self) -> Self {
        for (a, b) in self.h.iter_mut().zip(other.h) {
            *a += b;
        }
        for (a, b) in self.g.iter_mut().zip(other.g) {
            *a += b;
        }
        self.cost += other.cost;
        self
    }
}

/// In-place lower Cholesky of a row-major SPD matrix. Returns false if not PD.
#[cfg(test)]
fn cholesky(a: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if !(d > 0.) || !d.is_finite() {
            return false;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / d;
        }
    }
    true
}

#[cfg(test)]
fn cholesky_solve(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= l[k * n + i] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
}

/// Levenberg–Marquardt step (the batch reference of the smoother tests): solve `(H + λ·(diag H + ε)) δ = −g`.
#[cfg(test)]
pub fn solve_damped(normal: &Normal, lambda: f64) -> Option<Vec<f64>> {
    let n = normal.n;
    let mut a = normal.h.clone();
    for i in 0..n {
        let d = a[i * n + i];
        a[i * n + i] = d + lambda * (d + 1e-6) + 1e-9;
    }
    if !cholesky(&mut a, n) {
        return None;
    }
    let mut x: Vec<f64> = normal.g.iter().map(|v| -v).collect();
    cholesky_solve(&a, n, &mut x);
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Symmetric eigendecomposition (ascending eigenvalues, column eigenvectors, row-major).
fn eigh(a: &[f64], n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let m = faer::Mat::<f64>::from_fn(n, n, |i, j| 0.5 * (a[i * n + j] + a[j * n + i]));
    let evd = m.self_adjoint_eigen(faer::Side::Lower).ok()?;
    let s = evd.S().column_vector();
    let u = evd.U();
    let values = (0..n).map(|i| s[i]).collect();
    let mut vectors = vec![0.; n * n];
    for i in 0..n {
        for j in 0..n {
            vectors[i * n + j] = u[(i, j)];
        }
    }
    Some((values, vectors))
}

/// Marginalize the first `m` columns of `(H, g)` by a Schur complement:
/// `H' = H_kk − H_km H_mm⁻¹ H_mk`, `g' = g_k − H_km H_mm⁻¹ g_m`.
pub fn schur(normal: &Normal, m: usize) -> Option<Normal> {
    let n = normal.n;
    let k = n - m;
    let h = &normal.h;
    let mut hmm: Vec<f64> = (0..m * m).map(|i| h[(i / m) * n + i % m]).collect();
    let trace: f64 = (0..m).map(|i| hmm[i * m + i]).sum();
    for i in 0..m {
        hmm[i * m + i] += 1e-12 * trace.max(1e-12) / m.max(1) as f64;
    }
    if !cholesky_any(&mut hmm, m) {
        return None;
    }
    // X = H_mm⁻¹ [H_mk | g_m], column by column.
    let mut out = Normal::new(k);
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(k + 1);
    for c in 0..=k {
        let mut b: Vec<f64> = (0..m)
            .map(|i| if c < k { h[i * n + m + c] } else { normal.g[i] })
            .collect();
        cholesky_solve_any(&hmm, m, &mut b);
        cols.push(b);
    }
    for a in 0..k {
        for b in 0..k {
            let mut v = h[(m + a) * n + m + b];
            for i in 0..m {
                v -= h[(m + a) * n + i] * cols[b][i];
            }
            out.h[a * k + b] = v;
        }
        let mut v = normal.g[m + a];
        for i in 0..m {
            v -= h[(m + a) * n + i] * cols[k][i];
        }
        out.g[a] = v;
    }
    // Symmetrize against round-off.
    for a in 0..k {
        for b in a + 1..k {
            let v = 0.5 * (out.h[a * k + b] + out.h[b * k + a]);
            out.h[a * k + b] = v;
            out.h[b * k + a] = v;
        }
    }
    Some(out)
}

fn cholesky_any(a: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if !(d > 0.) {
            return false;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut v = a[i * n + j];
            for k in 0..j {
                v -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = v / d;
        }
    }
    true
}

fn cholesky_solve_any(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let mut v = b[i];
        for k in 0..i {
            v -= l[i * n + k] * b[k];
        }
        b[i] = v / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut v = b[i];
        for k in i + 1..n {
            v -= l[k * n + i] * b[k];
        }
        b[i] = v / l[i * n + i];
    }
}

/// Square-root information `½‖r₀ + J δ‖²` over the kept columns.
#[derive(Clone, Debug)]
pub struct SqrtInfo {
    /// Row-major `rows × n`.
    pub j: Vec<f64>,
    pub r0: Vec<f64>,
    pub rows: usize,
    pub n: usize,
}

/// Square-root form of `(H, g)`: `J = √Λ Uᵀ`, `r₀ = Λ^{-½} Uᵀ g`, so that
/// `½‖r₀ + J δ‖² = ½δᵀHδ + gᵀδ + const`. Directions without information are
/// dropped.
pub fn sqrt_info(normal: &Normal) -> Option<SqrtInfo> {
    let n = normal.n;
    let (val, vec) = eigh(&normal.h, n)?;
    let max = val.iter().fold(0f64, |a, &b| a.max(b));
    let mut j = Vec::new();
    let mut r0 = Vec::new();
    for (e, &lam) in val.iter().enumerate() {
        if lam <= 1e-14 * max.max(1e-30) {
            continue;
        }
        let sq = lam.sqrt();
        for i in 0..n {
            j.push(sq * vec[i * n + e]);
        }
        r0.push((0..n).map(|i| vec[i * n + e] * normal.g[i]).sum::<f64>() / sq);
    }
    Some(SqrtInfo {
        rows: r0.len(),
        j,
        r0,
        n,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
    }

    fn random_problem(n: usize, rows: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Normal) {
        let mut s = seed;
        let j: Vec<f64> = (0..rows * n).map(|_| rnd(&mut s)).collect();
        let r: Vec<f64> = (0..rows).map(|_| rnd(&mut s)).collect();
        let mut normal = Normal::new(n);
        for i in 0..rows {
            let mut jj = [[0.; MAXC]; 1];
            for c in 0..n {
                jj[0][c] = j[i * n + c];
            }
            let cols: Vec<usize> = (0..n).collect();
            normal.add(&[r[i]], &jj, &cols, 1., 0.5 * r[i] * r[i]);
        }
        (j, r, normal)
    }

    /// Marginalizing the first `m` variables keeps the optimum of the rest
    /// and its covariance: the reduced system's solution equals the tail of
    /// the full solution, and its inverse the tail block of the full
    /// inverse.
    #[test]
    fn schur_complement_marginalizes_exactly() {
        let (n, m) = (12, 5);
        let (_, _, normal) = random_problem(n, 40, 7);
        let reduced = schur(&normal, m).unwrap();
        assert_eq!(reduced.n, n - m);
        let full = solve_damped(&normal, 0.).unwrap();
        let tail = solve_damped(&reduced, 0.).unwrap();
        for i in 0..n - m {
            assert!(
                (full[m + i] - tail[i]).abs() < 1e-6,
                "x[{i}]: {} vs {}",
                full[m + i],
                tail[i]
            );
        }
        let column = |nrm: &Normal, c: usize| {
            let mut e = Normal::new(nrm.n);
            e.h.clone_from(&nrm.h);
            e.g[c] = 1.;
            solve_damped(&e, 0.).unwrap()
        };
        for c in 0..n - m {
            let (a, b) = (column(&normal, m + c), column(&reduced, c));
            for r in 0..n - m {
                let (x, y) = (a[m + r], b[r]);
                assert!(
                    (x - y).abs() < 1e-6 * x.abs().max(1.),
                    "cov[{r},{c}]: {x} vs {y}"
                );
            }
        }
    }

    #[test]
    fn sqrt_info_reproduces_the_normal_equations() {
        let n = 14;
        let (_, _, normal) = random_problem(n, 50, 11);
        let info = sqrt_info(&normal).unwrap();
        for a in 0..n {
            let g: f64 = (0..info.rows).map(|r| info.j[r * n + a] * info.r0[r]).sum();
            assert!((g - normal.g[a]).abs() < 1e-8, "g[{a}]");
            for b in 0..n {
                let h: f64 = (0..info.rows)
                    .map(|r| info.j[r * n + a] * info.j[r * n + b])
                    .sum();
                assert!((h - normal.h[a * n + b]).abs() < 1e-8, "H[{a},{b}]");
            }
        }
    }
}
