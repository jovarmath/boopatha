//! Place recognition: a rotation-invariant polar height descriptor of a
//! submap (in the spirit of Scan Context, Kim & Kim 2018), computed on the
//! whole aggregated submap rather than a single scan, so sparse sensors
//! (16 rings, non-repetitive patterns) still describe a dense place.
//!
//! The submap is gravity-levelled and binned in `RINGS × SECTORS` polar cells
//! around its anchor; a cell holds the highest point above
//! `-HEIGHT_OFFSET`. Matching compares column (sector) profiles under every
//! cyclic sector shift, which also yields the relative yaw. A ring key (the
//! occupancy of each ring, invariant to yaw) pre-selects candidates.
use super::m3::*;

pub const RINGS: usize = 20;
pub const SECTORS: usize = 60;
const MAX_RANGE: f64 = 40.;
const HEIGHT_OFFSET: f64 = 3.;
/// Candidates kept by the ring-key pre-selection.
const SHORTLIST: usize = 10;

#[derive(Clone, Debug)]
pub struct Descriptor {
    /// Row-major `RINGS × SECTORS`.
    cells: Vec<f32>,
    ring_key: [f32; RINGS],
}

impl Descriptor {
    /// From gravity-levelled points (z up) centered on the anchor.
    pub fn new(points: &[V3]) -> Self {
        let mut cells = vec![0f32; RINGS * SECTORS];
        for p in points {
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            if r >= MAX_RANGE || r < 0.5 {
                continue;
            }
            let ring = ((r / MAX_RANGE) * RINGS as f64) as usize;
            let angle = p[1].atan2(p[0]).rem_euclid(std::f64::consts::TAU);
            let sector = ((angle / std::f64::consts::TAU) * SECTORS as f64) as usize % SECTORS;
            let v = (p[2] + HEIGHT_OFFSET).max(0.) as f32;
            let c = &mut cells[ring * SECTORS + sector];
            *c = c.max(v);
        }
        let mut ring_key = [0f32; RINGS];
        for (r, key) in ring_key.iter_mut().enumerate() {
            let row = &cells[r * SECTORS..(r + 1) * SECTORS];
            *key = row.iter().filter(|v| **v > 0.).count() as f32 / SECTORS as f32;
        }
        Self { cells, ring_key }
    }

    fn column(&self, sector: usize) -> impl Iterator<Item = f32> + '_ {
        (0..RINGS).map(move |r| self.cells[r * SECTORS + sector])
    }

    /// Distance in [0, 1] and the sector shift `k` that minimizes it: column
    /// `i` of `self` is compared with column `i + k` of `other`. If `other`
    /// is `self` rotated by `+ψ` about z, `k ≈ ψ / sector width`.
    pub fn distance(&self, other: &Self) -> (f64, usize) {
        let norms = |d: &Self| -> Vec<f32> {
            (0..SECTORS)
                .map(|i| d.column(i).map(|v| v * v).sum::<f32>().sqrt())
                .collect()
        };
        let (na, nb) = (norms(self), norms(other));
        let mut best = (f64::INFINITY, 0);
        for k in 0..SECTORS {
            let (mut sum, mut count) = (0f64, 0usize);
            for i in 0..SECTORS {
                let j = (i + k) % SECTORS;
                if na[i] == 0. || nb[j] == 0. {
                    continue;
                }
                let dot: f32 = self
                    .column(i)
                    .zip(other.column(j))
                    .map(|(a, b)| a * b)
                    .sum();
                sum += 1. - f64::from(dot / (na[i] * nb[j]));
                count += 1;
            }
            // Require overlap in at least a third of the sectors.
            if count * 3 >= SECTORS {
                let d = sum / count as f64;
                if d < best.0 {
                    best = (d, k);
                }
            }
        }
        best
    }

    /// The best match among `candidates`: (index, distance, yaw ψ of `self`
    /// relative to the candidate, rad), after ring-key pre-selection.
    pub fn best<'a>(
        &self,
        candidates: impl Iterator<Item = (usize, &'a Descriptor)>,
    ) -> Option<(usize, f64, f64)> {
        let mut list: Vec<(f32, usize, &Descriptor)> = candidates
            .map(|(j, d)| {
                let key: f32 = self
                    .ring_key
                    .iter()
                    .zip(&d.ring_key)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum();
                (key, j, d)
            })
            .collect();
        list.sort_by(|a, b| a.0.total_cmp(&b.0));
        list.truncate(SHORTLIST);
        list.into_iter()
            .map(|(_, j, d)| {
                let (dist, k) = d.distance(self);
                let yaw = k as f64 * std::f64::consts::TAU / SECTORS as f64;
                (j, dist, yaw)
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic place: walls and boxes at irregular positions.
    fn place(seed: u64) -> Vec<V3> {
        let mut state = seed;
        let mut rnd = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut out = Vec::new();
        for _ in 0..25 {
            let (cx, cy) = (rnd() * 60. - 30., rnd() * 60. - 30.);
            let (w, h) = (1. + rnd() * 4., rnd() * 6.);
            for i in 0..20 {
                for k in 0..10 {
                    let a = i as f64 / 20.;
                    out.push([cx + w * a, cy + w * (1. - a), -1.5 + h * k as f64 / 10.]);
                }
            }
        }
        for i in 0..2000 {
            let a = i as f64 * 0.01;
            out.push([20. * a.cos(), 20. * a.sin(), -1.5]);
        }
        out
    }

    #[test]
    fn recognizes_a_rotated_place_and_its_yaw() {
        let a = place(1);
        let yaw = 1.0f64;
        let r = exp([0., 0., yaw]);
        // Revisited with a different heading and a small offset.
        let revisit: Vec<V3> = a.iter().map(|p| add(mv(&r, *p), [0.4, -0.3, 0.])).collect();
        let da = Descriptor::new(&a);
        let db = Descriptor::new(&revisit);
        let others: Vec<Descriptor> = (2..8).map(|s| Descriptor::new(&place(s))).collect();
        let mut candidates: Vec<(usize, &Descriptor)> =
            others.iter().enumerate().map(|(i, d)| (i + 1, d)).collect();
        candidates.push((0, &da));
        let (j, dist, found) = db.best(candidates.into_iter()).unwrap();
        assert_eq!(j, 0, "matched the wrong place (distance {dist})");
        let err = (found - yaw).rem_euclid(std::f64::consts::TAU);
        let err = err.min(std::f64::consts::TAU - err);
        assert!(err < 0.12, "yaw {found} vs {yaw}");
        let wrong = others
            .iter()
            .map(|d| db.distance(d).0)
            .fold(f64::INFINITY, f64::min);
        assert!(dist < wrong, "true {dist} vs best wrong {wrong}");
    }
}
