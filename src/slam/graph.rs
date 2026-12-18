//! Back end: a pose graph over submap anchors in the map frame.
//!
//! The front end (`estimator.rs`) tracks in its own odometry frame and hands
//! over one pose per submap: the anchor `O_s`, constant once created. The
//! graph estimates the map-frame anchors `A_s` from
//!
//! * **odometry** between consecutive anchors (`O_{s−1}⁻¹ O_s`), with a
//!   noise that grows with the distance travelled;
//! * **tilt**: the IMU observes gravity absolutely, so an anchor's roll and
//!   pitch are measured, not integrated. A loop closure may move and turn
//!   the map about the vertical, but never tip it;
//! * **loop closures** (ICP between submaps) with *dynamic covariance
//!   scaling* (Agarwal et al. 2013): a loop that disagrees with everything
//!   else after optimization loses its weight smoothly, so one false match
//!   cannot bend the map;
//! * **fixed** anchors that hold the map frame (the first submap, prior maps).
//!
//! Solved by Gauss–Newton with the sparse elimination of [`Isam2`] (batch,
//! minimum-degree ordering): cost is linear in the chain plus the fill-in of
//! the loops.
use super::factors::{Pose, between, compose, inverse};
use super::isam2::{Deltas, FactorId, Isam2, Key, Layout, Linear, Linearize};
use super::m3::*;
use super::problem::{MAXC, Normal};
use std::collections::HashSet;

#[derive(Clone, Copy, Debug)]
pub struct GraphParams {
    pub odom_sigma_m: f64,
    pub odom_drift: f64,
    pub odom_sigma_deg: f64,
    pub odom_drift_deg_per_m: f64,
    pub tilt_sigma_deg: f64,
    pub loop_sigma_m: f64,
    pub loop_sigma_deg: f64,
    /// A loop whose whitened residual, in units of `loop_sigma_m`, stays
    /// above this after optimization conflicts with the rest of the graph
    /// (m). Directions the registration did not observe do not count.
    pub loop_reject_m: f64,
}

/// A loop closure: anchor `b` observed from anchor `a` at `z`.
#[derive(Clone, Debug)]
pub struct Loop {
    pub a: usize,
    pub b: usize,
    pub z: Pose,
    /// Square-root information rows over the residual `[δθ, δt]` (from the
    /// registration): a match along a corridor constrains only the
    /// directions the geometry observes. `None`: isotropic loop noise.
    pub sqrt_info: Option<Vec<[f64; 6]>>,
}

pub struct Graph {
    p: GraphParams,
    /// Map-frame estimate of every anchor.
    pub anchors: Vec<Pose>,
    /// Front-end pose of every anchor (odometry frame, constant).
    pub odom: Vec<Pose>,
    /// Unit "down" (gravity direction) in the odometry frame.
    down: Vec<V3>,
    fixed: Vec<bool>,
    /// Part of the trajectory (not a prior map).
    chained: Vec<bool>,
    /// Predecessor in the odometry chain.
    prev: Vec<Option<usize>>,
    /// Distance travelled from the chain start to each anchor (m).
    pub path_m: Vec<f64>,
    pub loops: Vec<Loop>,
    /// Loops kept by the last optimization (false: rejected as outliers).
    pub loop_active: Vec<bool>,
    pub optimizations: usize,
    chain_last: Option<usize>,
}

#[derive(Clone, Copy)]
enum F {
    Fixed(usize),
    Odom(usize),
    Tilt(usize),
    Loop(usize),
}

impl Graph {
    pub fn new(p: GraphParams) -> Self {
        Self {
            p,
            anchors: Vec::new(),
            odom: Vec::new(),
            down: Vec::new(),
            fixed: Vec::new(),
            chained: Vec::new(),
            prev: Vec::new(),
            path_m: Vec::new(),
            loops: Vec::new(),
            loop_active: Vec::new(),
            optimizations: 0,
            chain_last: None,
        }
    }

    pub fn len(&self) -> usize {
        self.anchors.len()
    }

    /// Add an anchor at odometry pose `odom`. `chain`: a trajectory submap,
    /// linked by odometry to the previous one (the first is fixed: the map
    /// frame starts as the odometry frame). Otherwise a fixed prior map.
    pub fn add(&mut self, odom: Pose, down: V3, chain: bool) -> usize {
        let s = self.anchors.len();
        let prev = if chain { self.chain_last } else { None };
        let (anchor, path) = match prev {
            Some(j) => {
                let rel = compose(&inverse(&self.odom[j]), &odom);
                (
                    compose(&self.anchors[j], &rel),
                    self.path_m[j] + norm(rel.1),
                )
            }
            None => (odom, 0.),
        };
        if chain {
            self.chain_last = Some(s);
        }
        self.anchors.push(anchor);
        self.odom.push(odom);
        self.down.push(scale(down, 1. / norm(down)));
        self.fixed.push(prev.is_none());
        self.chained.push(chain);
        self.prev.push(prev);
        self.path_m.push(path);
        s
    }

    /// The gravity direction in the odometry frame is one quantity that the
    /// front end keeps refining; every tilt factor uses the latest
    /// estimate, so submaps created before it converged are re-levelled.
    pub fn set_down(&mut self, down: V3) {
        let u = scale(down, 1. / norm(down));
        for d in &mut self.down {
            *d = u;
        }
    }

    /// Map-frame correction of the odometry frame at anchor `s`: `A_s O_s⁻¹`.
    pub fn correction(&self, s: usize) -> Pose {
        compose(&self.anchors[s], &inverse(&self.odom[s]))
    }

    pub fn add_loop(&mut self, l: Loop) {
        self.loops.push(l);
        self.loop_active.push(true);
    }

    /// Residual of loop `l` at the estimate: (translation m, rotation °).
    pub fn loop_residual(&self, l: usize) -> (f64, f64) {
        let lc = &self.loops[l];
        let e = compose(
            &inverse(&lc.z),
            &compose(&inverse(&self.anchors[lc.a]), &self.anchors[lc.b]),
        );
        (norm(e.1), norm(log(&e.0)).to_degrees())
    }

    fn odom_weights(&self, s: usize) -> [f64; 6] {
        let j = self.prev[s].unwrap();
        let d = norm(compose(&inverse(&self.odom[j]), &self.odom[s]).1);
        let a = 1. / (self.p.odom_sigma_deg + self.p.odom_drift_deg_per_m * d).to_radians();
        let m = 1. / (self.p.odom_sigma_m + self.p.odom_drift * d);
        [a, a, a, m, m, m]
    }
    fn loop_weights(&self) -> [f64; 6] {
        let a = 1. / self.p.loop_sigma_deg.to_radians();
        let m = 1. / self.p.loop_sigma_m;
        [a, a, a, m, m, m]
    }

    fn factors(&self) -> Vec<F> {
        let mut out = Vec::new();
        for s in 0..self.len() {
            if self.fixed[s] {
                out.push(F::Fixed(s));
            }
            if self.prev[s].is_some() {
                out.push(F::Odom(s));
            }
            if self.chained[s] {
                out.push(F::Tilt(s));
            }
        }
        out.extend((0..self.loops.len()).map(F::Loop));
        out
    }

    fn keys(&self, f: F) -> Vec<Key> {
        match f {
            F::Fixed(s) | F::Tilt(s) => vec![Key::Anchor(s)],
            F::Odom(s) => vec![Key::Anchor(self.prev[s].unwrap()), Key::Anchor(s)],
            F::Loop(l) => vec![Key::Anchor(self.loops[l].a), Key::Anchor(self.loops[l].b)],
        }
    }

    /// Whitened residual and Jacobians (columns over `keys(f)`).
    fn residual(&self, f: F, scales: &[f64]) -> (Vec<f64>, Vec<[f64; MAXC]>) {
        let six =
            |r: [f64; 6], ja: Option<[[f64; 6]; 6]>, jb: [[f64; 6]; 6], w: [f64; 6], s: f64| {
                let mut rr = Vec::with_capacity(6);
                let mut jj = Vec::with_capacity(6);
                for row in 0..6 {
                    let k = w[row] * s;
                    rr.push(r[row] * k);
                    let mut j = [0.; MAXC];
                    match ja {
                        Some(ja) => {
                            for c in 0..6 {
                                j[c] = ja[row][c] * k;
                                j[6 + c] = jb[row][c] * k;
                            }
                        }
                        None => {
                            for c in 0..6 {
                                j[c] = jb[row][c] * k;
                            }
                        }
                    }
                    jj.push(j);
                }
                (rr, jj)
            };
        match f {
            F::Fixed(s) => {
                let (r, _, jb) = between(&self.odom[s], &self.anchors[s], &(I3, [0.; 3]));
                if !self.chained[s] {
                    return six(r, None, jb, [1e4; 6], 1.);
                }
                // The start of the trajectory fixes position and heading
                // only (the gauge); its roll and pitch come from gravity
                // like every other submap's. Rotation rows: the component
                // about the body-frame gravity direction.
                let v = mtv(&self.anchors[s].0, self.down[s]);
                let mut rr = Vec::with_capacity(4);
                let mut jj = Vec::with_capacity(4);
                let w = 1e4;
                rr.push(w * dot(v, [r[0], r[1], r[2]]));
                let mut j = [0.; MAXC];
                for c in 0..6 {
                    j[c] = w * (0..3).map(|i| v[i] * jb[i][c]).sum::<f64>();
                }
                jj.push(j);
                for row in 3..6 {
                    rr.push(w * r[row]);
                    let mut j = [0.; MAXC];
                    for c in 0..6 {
                        j[c] = w * jb[row][c];
                    }
                    jj.push(j);
                }
                (rr, jj)
            }
            F::Odom(s) => {
                let j = self.prev[s].unwrap();
                let z = compose(&inverse(&self.odom[j]), &self.odom[s]);
                let (r, ja, jb) = between(&self.anchors[j], &self.anchors[s], &z);
                six(r, Some(ja), jb, self.odom_weights(s), 1.)
            }
            F::Loop(l) => {
                let lc = &self.loops[l];
                let (r, ja, jb) = between(&self.anchors[lc.a], &self.anchors[lc.b], &lc.z);
                match &lc.sqrt_info {
                    None => six(r, Some(ja), jb, self.loop_weights(), scales[l]),
                    Some(rows) => {
                        let mut rr = Vec::with_capacity(rows.len());
                        let mut jj = Vec::with_capacity(rows.len());
                        for w in rows {
                            let k = scales[l];
                            rr.push(k * (0..6).map(|c| w[c] * r[c]).sum::<f64>());
                            let mut j = [0.; MAXC];
                            for c in 0..6 {
                                j[c] = k * (0..6).map(|i| w[i] * ja[i][c]).sum::<f64>();
                                j[6 + c] = k * (0..6).map(|i| w[i] * jb[i][c]).sum::<f64>();
                            }
                            jj.push(j);
                        }
                        (rr, jj)
                    }
                }
            }
            F::Tilt(s) => {
                // r = R_Aᵀu − R_Oᵀu; ∂/∂δθ (right) = [R_Aᵀu]×.
                let u = self.down[s];
                let v = mtv(&self.anchors[s].0, u);
                let r = sub(v, mtv(&self.odom[s].0, u));
                let w = 1. / self.p.tilt_sigma_deg.to_radians();
                let sk = skew(v);
                let mut rr = Vec::with_capacity(3);
                let mut jj = Vec::with_capacity(3);
                for row in 0..3 {
                    rr.push(r[row] * w);
                    let mut j = [0.; MAXC];
                    for c in 0..3 {
                        j[c] = sk[row][c] * w;
                    }
                    jj.push(j);
                }
                (rr, jj)
            }
        }
    }

    fn cost(&self, scales: &[f64]) -> f64 {
        self.factors()
            .iter()
            .map(|&f| {
                0.5 * self
                    .residual(f, scales)
                    .0
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
            })
            .sum()
    }

    /// Gauss–Newton (with step halving) at fixed loop weights.
    fn solve(&mut self, scales: &[f64], max_iterations: usize) -> usize {
        let factors = self.factors();
        let mut it = 0;
        while it < max_iterations {
            it += 1;
            let mut isam = Isam2::default();
            for (i, &f) in factors.iter().enumerate() {
                isam.add_factor(i, self.keys(f));
            }
            let model = Model {
                g: self,
                factors: &factors,
                scales,
            };
            let mut d = Deltas {
                anchor: vec![[0.; 6]; self.len()],
                ..Default::default()
            };
            isam.update(&model, &HashSet::new(), &mut d);
            let before = self.cost(scales);
            let start = self.anchors.clone();
            let mut step = None;
            for alpha in [1., 0.5, 0.25, 0.1] {
                for s in 0..self.len() {
                    let x = d.anchor[s];
                    let (r, p) = start[s];
                    self.anchors[s] = (
                        retract(&r, [alpha * x[0], alpha * x[1], alpha * x[2]]),
                        add(p, [alpha * x[3], alpha * x[4], alpha * x[5]]),
                    );
                }
                if self.cost(scales) <= before {
                    step = Some(
                        d.anchor
                            .iter()
                            .flatten()
                            .fold(0f64, |a, v| a.max(alpha * v.abs())),
                    );
                    break;
                }
            }
            match step {
                None => {
                    self.anchors = start;
                    break;
                }
                Some(s) if s < 1e-7 => break,
                _ => {}
            }
        }
        it
    }

    fn conflicting(&self, l: usize) -> bool {
        let ones = vec![1.; self.loops.len()];
        let chi2: f64 = self
            .residual(F::Loop(l), &ones)
            .0
            .iter()
            .map(|v| v * v)
            .sum();
        chi2.sqrt() * self.p.loop_sigma_m > self.p.loop_reject_m
    }

    /// Optimize with every active loop; while some loop still conflicts with
    /// the rest, switch off the one whose removal leaves the lowest total
    /// cost (greedy consensus). A verified but false match in
    /// repetitive structure is outvoted by the odometry and the other loops
    /// instead of bending the map. Returns the Gauss–Newton iterations.
    pub fn optimize(&mut self, max_iterations: usize) -> usize {
        self.optimizations += 1;
        let scales = |active: &[bool]| -> Vec<f64> {
            active.iter().map(|&a| if a { 1. } else { 0. }).collect()
        };
        let mut iterations = self.solve(&scales(&self.loop_active), max_iterations);
        for _ in 0..self.loops.len() {
            let bad: Vec<usize> = (0..self.loops.len())
                .filter(|&l| self.loop_active[l] && self.conflicting(l))
                .collect();
            // A lone loop has nothing to be outvoted by: it stands on its
            // verification.
            if bad.is_empty() || self.loop_active.iter().filter(|a| **a).count() < 2 {
                break;
            }
            let start = self.anchors.clone();
            let mut best: Option<(usize, f64, Vec<Pose>)> = None;
            for &l in &bad {
                self.anchors = start.clone();
                let mut active = self.loop_active.clone();
                active[l] = false;
                iterations += self.solve(&scales(&active), max_iterations);
                // The removal that leaves the most consistent graph.
                let worst = self.cost(&scales(&active));
                if best.as_ref().is_none_or(|b| worst < b.1) {
                    best = Some((l, worst, self.anchors.clone()));
                }
            }
            let (l, _, anchors) = best.unwrap();
            self.loop_active[l] = false;
            self.anchors = anchors;
        }
        iterations
    }
}

struct Model<'a> {
    g: &'a Graph,
    factors: &'a [F],
    scales: &'a [f64],
}

impl Linearize for Model<'_> {
    fn linearize(&self, f: FactorId) -> Linear {
        let fac = self.factors[f];
        let layout = Layout::new(self.g.keys(fac));
        let mut normal = Normal::new(layout.n);
        let (r, j) = self.g.residual(fac, self.scales);
        let cols: Vec<usize> = (0..layout.n).collect();
        for (row, jr) in r.iter().zip(&j) {
            normal.add(&[*row], &[*jr], &cols, 1., 0.5 * row * row);
        }
        Linear { layout, normal }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> GraphParams {
        GraphParams {
            odom_sigma_m: 0.02,
            odom_drift: 0.01,
            odom_sigma_deg: 0.05,
            odom_drift_deg_per_m: 0.5,
            tilt_sigma_deg: 0.1,
            loop_sigma_m: 0.05,
            loop_sigma_deg: 0.2,
            loop_reject_m: 1.,
        }
    }

    /// Ground truth: a square of side 10 m, one anchor every 2.5 m.
    fn square() -> Vec<Pose> {
        let mut out = Vec::new();
        for side in 0..4 {
            let yaw = side as f64 * std::f64::consts::FRAC_PI_2;
            let r = exp([0., 0., yaw]);
            let start = [[0., 0., 0.], [10., 0., 0.], [10., 10., 0.], [0., 10., 0.]][side];
            for k in 0..4 {
                out.push((r, add(start, mv(&r, [2.5 * k as f64, 0., 0.]))));
            }
        }
        out
    }

    fn drifted(truth: &[Pose]) -> Vec<Pose> {
        // Odometry with a yaw drift of 0.5° per step.
        let mut out = vec![truth[0]];
        for i in 1..truth.len() {
            let rel = compose(&inverse(&truth[i - 1]), &truth[i]);
            let rel = (mm(&rel.0, &exp([0., 0., 1.5f64.to_radians()])), rel.1);
            out.push(compose(&out[i - 1], &rel));
        }
        out
    }

    fn error(g: &Graph, truth: &[Pose]) -> f64 {
        g.anchors
            .iter()
            .zip(truth)
            .map(|(a, t)| norm(sub(a.1, t.1)))
            .fold(0., f64::max)
    }

    #[test]
    fn loop_closure_removes_drift_and_a_false_loop_is_outvoted() {
        let truth = square();
        let odom = drifted(&truth);
        let mut g = Graph::new(params());
        for o in &odom {
            g.add(*o, [0., 0., -1.], true);
        }
        let open = error(&g, &truth);
        assert!(open > 1.0, "open-loop error {open}");
        let n = truth.len();
        // True loop: the last anchor observed from the first.
        g.add_loop(Loop {
            a: 0,
            b: n - 1,
            z: compose(&inverse(&truth[0]), &truth[n - 1]),
            sqrt_info: None,
        });
        g.optimize(30);
        let closed = error(&g, &truth);
        assert!(closed < 0.25 * open, "closed {closed} open {open}");
        // A false loop claiming anchors 4 and 12 coincide.
        g.add_loop(Loop {
            a: 4,
            b: 12,
            z: (I3, [0.; 3]),
            sqrt_info: None,
        });
        g.optimize(30);
        let robust = error(&g, &truth);
        assert!(robust < 0.5 * open, "false loop bent the graph: {robust}");
        assert!(!g.loop_active[1], "false loop kept");
        assert!(g.loop_active[0], "true loop rejected");
        // Tilt stays where the IMU puts it.
        for (a, o) in g.anchors.iter().zip(&g.odom) {
            let tilt = norm(sub(mtv(&a.0, [0., 0., -1.]), mtv(&o.0, [0., 0., -1.])));
            assert!(tilt < 2e-3, "tilt changed by {tilt}");
        }
    }
}
