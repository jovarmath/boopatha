//! Hashed point map with k-nearest-neighbour local plane fitting
//! (the FAST-LIO / iVox recipe, which is robust for sparse 16–32 beam LiDAR).
//! Every point carries a tag: the submap it belongs to in the tracking map.
use super::m3::*;
use crate::io::{
    math::eigen3,
    spatial::{CellMap, CellSet},
};

pub struct Plane {
    pub normal: V3,
    pub center: V3,
    /// Variance of the fitted plane offset at the query (m²).
    pub variance: f64,
    /// Tag shared by most of the supporting points (ties: the nearest).
    pub tag: u32,
}

#[derive(Clone)]
pub struct PointMap {
    /// Hash cell edge; must be ≥ the search radius.
    cell: f64,
    /// Map resolution: at most one point per sub-voxel of this edge.
    resolution: f64,
    cells: CellMap<Vec<(V3, u32)>>,
    occupied: CellSet,
    points: usize,
}

const K: usize = 5;
const MAX_POINTS_PER_CELL: usize = 400;

fn key(p: V3, edge: f64) -> [i64; 3] {
    p.map(|v| (v / edge).floor() as i64)
}

impl PointMap {
    pub fn new(cell: f64, resolution: f64) -> Self {
        Self {
            cell,
            resolution,
            cells: CellMap::default(),
            occupied: CellSet::default(),
            points: 0,
        }
    }
    pub fn len(&self) -> usize {
        self.points
    }

    pub fn insert(&mut self, points: impl IntoIterator<Item = V3>) {
        self.insert_tagged(points.into_iter().map(|p| (p, 0)));
    }

    /// Insert points with their tags; a voxel keeps its first point.
    pub fn insert_tagged(&mut self, points: impl IntoIterator<Item = (V3, u32)>) {
        for (p, tag) in points {
            if p.iter().any(|v| !v.is_finite()) || !self.occupied.insert(key(p, self.resolution)) {
                continue;
            }
            let cell = self.cells.entry(key(p, self.cell)).or_default();
            if cell.len() < MAX_POINTS_PER_CELL {
                cell.push((p, tag));
                self.points += 1;
            }
        }
    }

    /// Plane through the `K` nearest map points within `radius`, if they are planar.
    pub fn plane(&self, p: V3, radius: f64, thickness: f64) -> Option<Plane> {
        let c = key(p, self.cell);
        let mut best = [(f64::INFINITY, [0.; 3], 0u32); K];
        let r2 = radius * radius;
        // Exact k-NN over the 27 surrounding cells, visited nearest first:
        // a cell farther from `p` than the current K-th neighbour (or the
        // radius) cannot contribute and is skipped without a lookup.
        let gap = |a: usize, o: i64| -> f64 {
            let lo = (c[a] + o) as f64 * self.cell;
            let d = if p[a] < lo {
                lo - p[a]
            } else if p[a] > lo + self.cell {
                p[a] - lo - self.cell
            } else {
                0.
            };
            d * d
        };
        let g: [[f64; 3]; 3] =
            std::array::from_fn(|a| std::array::from_fn(|i| gap(a, i as i64 - 1)));
        let mut order = [(0f64, [0i64; 3]); 27];
        let mut n = 0;
        for x in 0..3 {
            for y in 0..3 {
                for z in 0..3 {
                    let d2 = g[0][x] + g[1][y] + g[2][z];
                    if d2 < r2 {
                        order[n] = (d2, [x as i64 - 1, y as i64 - 1, z as i64 - 1]);
                        n += 1;
                    }
                }
            }
        }
        let order = &mut order[..n];
        order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for &(d2, [x, y, z]) in order.iter() {
            if d2 >= best[K - 1].0 {
                break;
            }
            let Some(cell) = self.cells.get(&[c[0] + x, c[1] + y, c[2] + z]) else {
                continue;
            };
            for &(q, tag) in cell {
                let d = sub(q, p);
                let d2 = dot(d, d);
                if d2 < r2 && d2 < best[K - 1].0 {
                    let mut i = K - 1;
                    while i > 0 && best[i - 1].0 > d2 {
                        best[i] = best[i - 1];
                        i -= 1;
                    }
                    best[i] = (d2, q, tag);
                }
            }
        }
        if !best[K - 1].0.is_finite() {
            return None;
        }
        let center = best
            .iter()
            .fold([0.; 3], |a, b| add(a, b.1))
            .map(|v| v / K as f64);
        let mut cov = [[0.; 3]; 3];
        for (_, q, _) in &best {
            let d = sub(*q, center);
            for i in 0..3 {
                for j in 0..3 {
                    cov[i][j] += d[i] * d[j] / K as f64;
                }
            }
        }
        let (e, v) = eigen3(cov);
        let normal = [v[0][0], v[1][0], v[2][0]];
        // Reject lines (two small eigenvalues) and thick neighbourhoods.
        if e[1] < 4. * e[0].max(1e-6)
            || best
                .iter()
                .any(|(_, q, _)| dot(normal, sub(*q, center)).abs() > thickness)
        {
            return None;
        }
        let votes = |t: u32| best.iter().filter(|b| b.2 == t).count();
        let tag = best
            .iter()
            .map(|b| b.2)
            .max_by_key(|&t| {
                (
                    votes(t),
                    std::cmp::Reverse(best.iter().position(|b| b.2 == t)),
                )
            })
            .unwrap();
        Some(Plane {
            normal,
            center,
            variance: e[0].max(0.) / K as f64 + e[0].max(0.),
            tag,
        })
    }

    /// All stored points (for display).
    pub fn points(&self) -> impl Iterator<Item = &V3> {
        self.cells.values().flatten().map(|(p, _)| p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fits_plane_and_rejects_line() {
        let mut map = PointMap::new(1.0, 0.05);
        let mut pts = Vec::new();
        for i in 0..20 {
            for j in 0..20 {
                pts.push([i as f64 * 0.1, j as f64 * 0.1, 0.3 * i as f64 * 0.1]);
            }
        }
        map.insert(pts);
        let plane = map.plane([1.0, 1.0, 0.3 + 0.05], 1.0, 0.1).unwrap();
        let n = [-0.3, 0., 1.];
        let n = scale(n, 1. / norm(n));
        assert!(dot(plane.normal, n).abs() > 0.999);
        let mut line = PointMap::new(1.0, 0.05);
        line.insert((0..20).map(|i| [i as f64 * 0.1, 0., 0.]));
        assert!(line.plane([1.0, 0.01, 0.], 1.0, 0.1).is_none());
    }
}
