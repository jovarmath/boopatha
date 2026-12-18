use super::m3::*;
pub const ORIGIN_NS: i64 = 1_600_000_000_000_000_000;

/// Smoothly starting motion: still for 1.5 s, then walking/turning.
pub fn truth(t: f64) -> (M3, V3) {
    let still = std::env::var_os("SIM_STILL").is_some();
    let s = if still {
        0.
    } else {
        ((t - 1.5) / 2.).clamp(0., 1.)
    };
    let ramp = s * s * (3. - 2. * s);
    let u = (t - 1.5).max(0.);
    let p = [
        ramp * (3. * (0.35 * u).sin()),
        ramp * (2.5 * (0.23 * u).sin() + 0.4 * u),
        ramp * 0.15 * (1.1 * u).sin(),
    ];
    let r = exp([
        ramp * 0.06 * (1.7 * u).sin(),
        ramp * 0.05 * (1.3 * u).cos() - 0.05 * ramp,
        ramp * (0.6 * (0.4 * u).sin() + 0.25 * u),
    ]);
    (r, p)
}

/// Room [-10,10]×[-10,12]×[-1.5,4] with three pillars.
pub fn raycast(o: V3, d: V3) -> Option<f64> {
    let (lo, hi) = ([-10., -10., -1.5], [10., 12., 4.]);
    let mut best = f64::INFINITY;
    for i in 0..3 {
        if d[i].abs() > 1e-9 {
            let t = if d[i] > 0. {
                (hi[i] - o[i]) / d[i]
            } else {
                (lo[i] - o[i]) / d[i]
            };
            if t > 0. {
                best = best.min(t);
            }
        }
    }
    for (c, h) in [
        ([4., 3., 0.], [0.4, 0.6]),
        ([-5., -2., 0.], [0.8, 0.3]),
        ([1., -6., 0.], [0.5, 0.5]),
    ] {
        let (blo, bhi) = (
            [c[0] - h[0], c[1] - h[1], -1.5],
            [c[0] + h[0], c[1] + h[1], 4.],
        );
        let (mut t0, mut t1) = (0f64, f64::INFINITY);
        let mut hit = true;
        for i in 0..3 {
            if d[i].abs() < 1e-12 {
                if o[i] < blo[i] || o[i] > bhi[i] {
                    hit = false;
                }
                continue;
            }
            let (a, b) = ((blo[i] - o[i]) / d[i], (bhi[i] - o[i]) / d[i]);
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        }
        if hit && t0 <= t1 && t0 > 0.1 {
            best = best.min(t0);
        }
    }
    best.is_finite().then_some(best)
}

pub fn derivatives(t: f64) -> (V3, V3) {
    let h = 1e-4;
    let (r, _) = truth(t);
    let (ra, pa) = truth(t - h);
    let (rb, pb) = truth(t + h);
    let (_, p) = truth(t);
    let omega = scale(log(&mtm(&ra, &rb)), 0.5 / h);
    let acc = scale(add(sub(pb, scale(p, 2.)), pa), 1. / (h * h));
    let _ = r;
    (omega, acc)
}
