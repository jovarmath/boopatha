//! Incremental smoothing and mapping (iSAM2) on a Bayes tree.
//!
//! The estimator registers every factor with the keys it touches and keeps
//! its own linearization points; the problem is held in `Δ` coordinates
//! (estimate = `lin ⊕ Δ`), so every linearized factor is `½ΔᵀHΔ + gᵀΔ`.
//!
//! An update follows Kaess et al., *iSAM2* (IJRR 2012):
//! 1. Keys of new, removed or changed factors (relinearized or re-associated)
//!    are *marked*. Their cliques and every ancestor up to the root are
//!    removed: that is the *top* of the tree. The subtrees hanging below it
//!    are *orphans*; they keep their conditionals and their cached message
//!    (the marginal of the subtree on its separator).
//! 2. The factors lying entirely on top variables are re-linearized; factors
//!    that also touch orphan variables are already summarized by an orphan's
//!    message and stay untouched.
//! 3. The top variables are reordered by a constrained minimum-degree
//!    heuristic, the most recently touched keys last, so the next update
//!    that touches them again only reaches a small top.
//! 4. Symbolic elimination builds the new cliques (relaxed supernodes up to
//!    [`MAX_FRONTAL`] dimensions); orphans are reattached to the clique that
//!    eliminates the first variable of their separator; the new cliques are
//!    eliminated numerically bottom-up.
//! 5. The top is solved by back-substitution from the root; the orphans are
//!    refreshed later by [`Isam2::propagate`], descending only where
//!    separator values changed by more than the wildfire threshold.
//!
//! Loop closures need nothing special: a factor between an old and a new
//! variable marks both, the path from the old variable to the root is
//! re-eliminated once, and the reordering moves the old variable towards the
//! root for the factors that follow it.
use super::problem::Normal;
use rayon::prelude::*;
use std::collections::{BTreeSet, HashMap, HashSet};

/// Maximum frontal dimension of a clique built by relaxed supernode merging.
pub const MAX_FRONTAL: usize = 60;

/// A state block of the SLAM estimator.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum Key {
    /// Spline control point `[δθ, δp]` (global index).
    Cp(usize),
    /// IMU bias block `[b_g, b_a]` of one sweep group.
    Bias(usize),
    /// Gravity direction (rotation; the component about g₀ is a gauge).
    Gravity,
    /// Submap anchor pose `[δθ, δp]`.
    Anchor(usize),
}

impl Key {
    pub fn dim(self) -> usize {
        match self {
            Key::Gravity => 3,
            _ => 6,
        }
    }
}

/// Column layout of an ordered set of keys.
#[derive(Clone, Debug, Default)]
pub struct Layout {
    pub keys: Vec<Key>,
    pub offs: Vec<usize>,
    pub n: usize,
}

impl Layout {
    pub fn new(keys: Vec<Key>) -> Self {
        let mut offs = Vec::with_capacity(keys.len());
        let mut n = 0;
        for k in &keys {
            offs.push(n);
            n += k.dim();
        }
        Self { keys, offs, n }
    }
    pub fn find(&self, key: Key) -> Option<usize> {
        self.keys
            .iter()
            .position(|k| *k == key)
            .map(|i| self.offs[i])
    }
    /// First column of `key`; the key must be present.
    pub fn col(&self, key: Key) -> usize {
        self.find(key)
            .unwrap_or_else(|| panic!("{key:?} not in layout {:?}", self.keys))
    }
    /// Columns of every key, in order.
    pub fn cols(&self, keys: &[Key]) -> Vec<usize> {
        keys.iter()
            .flat_map(|k| {
                let c = self.col(*k);
                c..c + k.dim()
            })
            .collect()
    }
}

/// A linear(ized) factor `½ΔᵀHΔ + gᵀΔ` over `layout`.
pub struct Linear {
    pub layout: Layout,
    pub normal: Normal,
}

/// Per-key `Δ` storage.
#[derive(Clone, Default, Debug)]
pub struct Deltas {
    pub cp: Vec<[f64; 6]>,
    pub bias: Vec<[f64; 6]>,
    pub gravity: [f64; 3],
    pub anchor: Vec<[f64; 6]>,
}

impl Deltas {
    pub fn get(&self, key: Key) -> &[f64] {
        match key {
            Key::Cp(i) => &self.cp[i],
            Key::Bias(i) => &self.bias[i],
            Key::Gravity => &self.gravity,
            Key::Anchor(i) => &self.anchor[i],
        }
    }
    pub fn get_mut(&mut self, key: Key) -> &mut [f64] {
        match key {
            Key::Cp(i) => &mut self.cp[i],
            Key::Bias(i) => &mut self.bias[i],
            Key::Gravity => &mut self.gravity,
            Key::Anchor(i) => &mut self.anchor[i],
        }
    }
    /// Gather the values of `layout` into one vector.
    pub fn gather(&self, layout: &Layout) -> Vec<f64> {
        let mut out = Vec::with_capacity(layout.n);
        for k in &layout.keys {
            out.extend_from_slice(self.get(*k));
        }
        out
    }
    fn scatter(&mut self, layout: &Layout, x: &[f64]) {
        for (i, k) in layout.keys.iter().enumerate() {
            let o = layout.offs[i];
            self.get_mut(*k).copy_from_slice(&x[o..o + k.dim()]);
        }
    }
}

pub type FactorId = usize;

/// The caller's factors, linearized at its linearization point.
pub trait Linearize: Sync {
    /// Factor `f` over exactly the keys it was registered with (any order).
    fn linearize(&self, f: FactorId) -> Linear;
}

/// `p(frontal | separator)` and the message of the subtree on the separator.
struct Clique {
    frontal: Layout,
    sep: Layout,
    parent: Option<usize>,
    children: Vec<usize>,
    /// Row-major `f × f` lower Cholesky factor of `H_FF`.
    l: Vec<f64>,
    /// Row-major `f × s`: `L⁻¹ H_FS`.
    ls: Vec<f64>,
    /// `L⁻¹ g_F`.
    y: Vec<f64>,
    /// Schur complement on `sep` (the cached factor of iSAM2).
    msg: Normal,
}

impl Clique {
    /// Frontal solution given the separator values in `d`.
    fn solve(&self, d: &Deltas) -> Vec<f64> {
        let (f, s) = (self.frontal.n, self.sep.n);
        let xs = d.gather(&self.sep);
        let mut x = vec![0.; f];
        for i in 0..f {
            let mut v = -self.y[i];
            let row = &self.ls[i * s..(i + 1) * s];
            for j in 0..s {
                v -= row[j] * xs[j];
            }
            x[i] = v;
        }
        backward(&self.l, f, &mut x);
        x
    }
}

/// Diagnostics of the tree.
#[derive(Clone, Copy, Default, Debug)]
pub struct Stats {
    pub updates: usize,
    /// Cliques re-eliminated (cumulative).
    pub reeliminated: usize,
    /// Cliques of the largest update.
    pub largest_update: usize,
    /// Largest separator dimension of a re-eliminated clique.
    pub largest_separator: usize,
    /// Cumulative Σ (frontal + separator)³ of re-eliminated cliques, an
    /// elimination cost proxy (in units of 10⁶).
    pub mflop: f64,
}

/// Keys and factors re-eliminated by an [`Isam2::update`].
#[derive(Default)]
pub struct Update {
    pub keys: Vec<Key>,
    pub factors: Vec<FactorId>,
}

#[derive(Default)]
pub struct Isam2 {
    /// Keys of every registered factor (`None`: removed).
    factor_keys: Vec<Option<Vec<Key>>>,
    /// Factors touching each key.
    index: HashMap<Key, Vec<FactorId>>,
    cliques: Vec<Option<Clique>>,
    free: Vec<usize>,
    roots: Vec<usize>,
    /// The clique in which each key is frontal.
    owner: HashMap<Key, usize>,
    marked: HashSet<Key>,
    /// Roots of the subtrees below the top of the last update.
    orphans: Vec<usize>,
    pub stats: Stats,
}

/// A clique under construction.
struct Proto {
    id: usize,
    frontal: Vec<u32>,
    sep: Vec<u32>,
    vars: HashSet<u32>,
    frontal_dim: usize,
    parent: Option<usize>,
    children: Vec<usize>,
    orphans: Vec<usize>,
    factors: Vec<usize>,
}

impl Isam2 {
    fn clique(&self, id: usize) -> &Clique {
        self.cliques[id].as_ref().expect("live clique")
    }

    /// Register factor `id` over `keys`; marks them.
    pub fn add_factor(&mut self, id: FactorId, keys: Vec<Key>) {
        if self.factor_keys.len() <= id {
            self.factor_keys.resize(id + 1, None);
        }
        assert!(
            self.factor_keys[id].is_none(),
            "factor {id} registered twice"
        );
        for k in &keys {
            self.index.entry(*k).or_default().push(id);
            self.marked.insert(*k);
        }
        self.factor_keys[id] = Some(keys);
    }

    /// Unregister factor `id`; marks its keys.
    pub fn remove_factor(&mut self, id: FactorId) {
        if let Some(keys) = self.factor_keys.get_mut(id).and_then(Option::take) {
            for k in keys {
                if let Some(v) = self.index.get_mut(&k) {
                    v.retain(|f| *f != id);
                }
                self.marked.insert(k);
            }
        }
    }

    /// Change the keys of factor `id` (e.g. new associations).
    pub fn replace_factor(&mut self, id: FactorId, keys: Vec<Key>) {
        self.remove_factor(id);
        self.add_factor(id, keys);
    }

    /// Factor `id` changed its value (relinearized or re-associated).
    pub fn touch_factor(&mut self, id: FactorId) {
        if let Some(Some(keys)) = self.factor_keys.get(id) {
            self.marked.extend(keys.iter().copied());
        }
    }

    /// The linearization point of `key` moved: every factor on it changes.
    pub fn touch_key(&mut self, key: Key) {
        let factors = self.index.get(&key).cloned().unwrap_or_default();
        for f in factors {
            self.touch_factor(f);
        }
    }

    pub fn factor_keys(&self, id: FactorId) -> Option<&[Key]> {
        self.factor_keys.get(id).and_then(|k| k.as_deref())
    }

    pub fn factors_of(&self, key: Key) -> &[FactorId] {
        self.index.get(&key).map_or(&[], |v| v.as_slice())
    }

    pub fn has_marked(&self) -> bool {
        !self.marked.is_empty()
    }

    /// Number of live cliques.
    pub fn len(&self) -> usize {
        self.cliques.len() - self.free.len()
    }

    /// Bytes held by conditionals and cached messages.
    pub fn memory_bytes(&self) -> usize {
        self.cliques
            .iter()
            .flatten()
            .map(|c| 8 * (c.l.len() + c.ls.len() + c.y.len() + c.msg.h.len() + c.msg.g.len()))
            .sum()
    }

    fn alloc(&mut self) -> usize {
        if let Some(id) = self.free.pop() {
            id
        } else {
            self.cliques.push(None);
            self.cliques.len() - 1
        }
    }

    /// Re-eliminate the top of the tree for the marked keys and solve it
    /// (writing `Δ` of the top keys). `last` are the keys to order last
    /// (the most recently touched ones).
    pub fn update(&mut self, lin: &impl Linearize, last: &HashSet<Key>, d: &mut Deltas) -> Update {
        if self.marked.is_empty() {
            self.orphans.clear();
            self.orphans.extend(self.roots.iter().copied());
            return Update::default();
        }
        // 1. The top: marked cliques and their ancestors.
        let mut removed: Vec<usize> = Vec::new();
        let mut is_removed: HashSet<usize> = HashSet::new();
        for k in &self.marked {
            let mut c = self.owner.get(k).copied();
            while let Some(id) = c {
                if !is_removed.insert(id) {
                    break;
                }
                removed.push(id);
                c = self.clique(id).parent;
            }
        }
        let mut top: Vec<Key> = removed
            .iter()
            .flat_map(|&c| self.clique(c).frontal.keys.iter().copied())
            .chain(self.marked.iter().copied())
            .filter(|k| self.index.get(k).is_some_and(|f| !f.is_empty()))
            .collect();
        top.sort_unstable();
        top.dedup();
        let at: HashMap<Key, u32> = top
            .iter()
            .enumerate()
            .map(|(i, k)| (*k, i as u32))
            .collect();
        let mut orphans = Vec::new();
        for &c in &removed {
            for &ch in &self.clique(c).children {
                if !is_removed.contains(&ch) {
                    orphans.push(ch);
                }
            }
        }
        for &c in &removed {
            let cl = self.cliques[c].take().unwrap();
            for k in &cl.frontal.keys {
                self.owner.remove(k);
            }
            self.free.push(c);
        }
        self.roots.retain(|r| !is_removed.contains(r));

        // 2. Factors entirely on top variables.
        let mut factors: Vec<FactorId> = Vec::new();
        let mut seen: HashSet<FactorId> = HashSet::new();
        for k in &top {
            for &f in &self.index[k] {
                if seen.insert(f)
                    && self.factor_keys[f]
                        .as_ref()
                        .unwrap()
                        .iter()
                        .all(|k| at.contains_key(k))
                {
                    factors.push(f);
                }
            }
        }
        factors.sort_unstable();
        let lins: Vec<Linear> = factors.par_iter().map(|&f| lin.linearize(f)).collect();
        let factor_vars: Vec<Vec<u32>> = factors
            .iter()
            .map(|&f| {
                self.factor_keys[f]
                    .as_ref()
                    .unwrap()
                    .iter()
                    .map(|k| at[k])
                    .collect()
            })
            .collect();
        let orphan_vars: Vec<Vec<u32>> = orphans
            .iter()
            .map(|&o| self.clique(o).sep.keys.iter().map(|k| at[k]).collect())
            .collect();

        // 3. Constrained minimum-degree ordering with symbolic elimination.
        let n = top.len();
        let dims: Vec<usize> = top.iter().map(|k| k.dim()).collect();
        let mut adj: Vec<HashSet<u32>> = vec![HashSet::new(); n];
        for vars in factor_vars.iter().chain(&orphan_vars) {
            for &a in vars {
                for &b in vars {
                    if a != b {
                        adj[a as usize].insert(b);
                    }
                }
            }
        }
        let group: Vec<u8> = top.iter().map(|k| u8::from(last.contains(k))).collect();
        let mut degree: Vec<usize> = (0..n)
            .map(|v| adj[v].iter().map(|&u| dims[u as usize]).sum())
            .collect();
        let mut queue: BTreeSet<(u8, usize, u32)> =
            (0..n).map(|v| (group[v], degree[v], v as u32)).collect();
        let mut order: Vec<u32> = Vec::with_capacity(n);
        let mut pos = vec![usize::MAX; n];
        let mut sep: Vec<Vec<u32>> = vec![Vec::new(); n];
        while let Some((_, _, v)) = queue.pop_first() {
            let v = v as usize;
            pos[v] = order.len();
            order.push(v as u32);
            let nb: Vec<u32> = adj[v].drain().collect();
            for &a in &nb {
                let a = a as usize;
                queue.remove(&(group[a], degree[a], a as u32));
                adj[a].remove(&(v as u32));
                degree[a] -= dims[v];
            }
            for i in 0..nb.len() {
                for j in i + 1..nb.len() {
                    let (a, b) = (nb[i] as usize, nb[j] as usize);
                    if adj[a].insert(b as u32) {
                        degree[a] += dims[b];
                    }
                    if adj[b].insert(a as u32) {
                        degree[b] += dims[a];
                    }
                }
            }
            for &a in &nb {
                let a = a as usize;
                queue.insert((group[a], degree[a], a as u32));
            }
            sep[v] = nb;
        }

        // 4. Bayes tree of the top (reverse elimination order).
        let mut protos: Vec<Proto> = Vec::new();
        let mut proto_of = vec![usize::MAX; n];
        for &v in order.iter().rev() {
            let v = v as usize;
            let s = &sep[v];
            let parent = s
                .iter()
                .min_by_key(|&&u| pos[u as usize])
                .map(|&u| proto_of[u as usize]);
            match parent {
                Some(p) if protos[p].frontal_dim + dims[v] <= MAX_FRONTAL => {
                    // Every separator lies within the parent's variables, so
                    // absorbing `v` is exact (relaxed supernode).
                    let pr = &mut protos[p];
                    pr.frontal.insert(0, v as u32);
                    pr.vars.insert(v as u32);
                    pr.frontal_dim += dims[v];
                    proto_of[v] = p;
                }
                _ => {
                    let id = self.alloc();
                    let mut vars: HashSet<u32> = s.iter().copied().collect();
                    vars.insert(v as u32);
                    let k = protos.len();
                    protos.push(Proto {
                        id,
                        frontal: vec![v as u32],
                        sep: s.clone(),
                        vars,
                        frontal_dim: dims[v],
                        parent,
                        children: Vec::new(),
                        orphans: Vec::new(),
                        factors: Vec::new(),
                    });
                    if let Some(p) = parent {
                        protos[p].children.push(k);
                    }
                    proto_of[v] = k;
                }
            }
        }
        let first = |vars: &[u32]| {
            vars.iter()
                .copied()
                .min_by_key(|&u| pos[u as usize])
                .map(|u| proto_of[u as usize])
        };
        for (i, vars) in factor_vars.iter().enumerate() {
            let p = first(vars).expect("factor without keys");
            debug_assert!(vars.iter().all(|v| protos[p].vars.contains(v)));
            protos[p].factors.push(i);
        }
        let mut new_roots: Vec<usize> = Vec::new();
        for (i, vars) in orphan_vars.iter().enumerate() {
            match first(vars) {
                Some(p) => protos[p].orphans.push(orphans[i]),
                None => new_roots.push(orphans[i]),
            }
        }

        // 5. Numeric elimination, children before parents.
        let mut msgs: Vec<Option<Normal>> = (0..protos.len()).map(|_| None).collect();
        for k in (0..protos.len()).rev() {
            let pr = &protos[k];
            let frontal = Layout::new(pr.frontal.iter().map(|&v| top[v as usize]).collect());
            let sep_layout = Layout::new(pr.sep.iter().map(|&v| top[v as usize]).collect());
            let all = Layout::new(
                frontal
                    .keys
                    .iter()
                    .chain(sep_layout.keys.iter())
                    .copied()
                    .collect(),
            );
            let mut h = Normal::new(all.n);
            for &i in &pr.factors {
                embed(&mut h, &all, &lins[i].normal, &lins[i].layout);
            }
            for &o in &pr.orphans {
                let c = self.clique(o);
                embed(&mut h, &all, &c.msg, &c.sep);
            }
            for &ch in &pr.children {
                let m = msgs[ch].take().unwrap();
                let l = Layout::new(protos[ch].sep.iter().map(|&v| top[v as usize]).collect());
                embed(&mut h, &all, &m, &l);
            }
            let (clique, msg) = eliminate(frontal, sep_layout, &h);
            msgs[k] = Some(msg.clone());
            let parent = pr.parent.map(|p| protos[p].id);
            let mut children: Vec<usize> = pr.children.iter().map(|&c| protos[c].id).collect();
            children.extend(pr.orphans.iter().copied());
            for &o in &pr.orphans {
                self.cliques[o].as_mut().unwrap().parent = Some(pr.id);
            }
            for key in &clique.frontal.keys {
                self.owner.insert(*key, pr.id);
            }
            self.cliques[pr.id] = Some(Clique {
                parent,
                children,
                msg,
                ..clique
            });
            if parent.is_none() {
                new_roots.push(pr.id);
            }
        }
        for &r in &new_roots {
            if let Some(c) = self.cliques[r].as_mut() {
                c.parent = None;
            }
        }
        self.roots.extend(new_roots);

        // 6. Solve the top, parents first.
        for pr in &protos {
            let c = self.cliques[pr.id].as_ref().unwrap();
            let n = (c.frontal.n + c.sep.n) as f64;
            let sep = c.sep.n;
            let x = c.solve(d);
            d.scatter(&c.frontal, &x);
            self.stats.mflop += n * n * n * 1e-6;
            self.stats.largest_separator = self.stats.largest_separator.max(sep);
        }
        self.orphans = orphans;
        self.marked.clear();
        self.stats.updates += 1;
        self.stats.reeliminated += protos.len();
        self.stats.largest_update = self.stats.largest_update.max(protos.len());
        Update { keys: top, factors }
    }

    /// Back-substitute into the subtrees below the last top (the orphans),
    /// descending into a clique only while a separator value changed by at
    /// least `wildfire` (every clique when `None`). Returns the keys written.
    pub fn propagate(&self, d: &mut Deltas, wildfire: Option<f64>) -> Vec<Key> {
        let mut written = Vec::new();
        let mut changed: HashSet<Key> = HashSet::new();
        let mut stack: Vec<usize> = self
            .orphans
            .iter()
            .copied()
            .filter(|&o| self.cliques.get(o).is_some_and(Option::is_some))
            .collect();
        while let Some(id) = stack.pop() {
            let c = self.clique(id);
            let x = c.solve(d);
            if let Some(eps) = wildfire {
                for (i, k) in c.frontal.keys.iter().enumerate() {
                    let o = c.frontal.offs[i];
                    let old = d.get(*k);
                    if (0..k.dim()).any(|j| (old[j] - x[o + j]).abs() >= eps) {
                        changed.insert(*k);
                    }
                }
            }
            d.scatter(&c.frontal, &x);
            written.extend(c.frontal.keys.iter().copied());
            for &ch in &c.children {
                if wildfire.is_none()
                    || self.clique(ch).sep.keys.iter().any(|k| changed.contains(k))
                {
                    stack.push(ch);
                }
            }
        }
        written
    }

    /// Value of the cached messages of the orphans at `d`: with the top
    /// factors, the objective minimized by the last update (up to a constant).
    pub fn boundary_cost(&self, d: &Deltas) -> f64 {
        self.orphans
            .iter()
            .filter_map(|&o| self.cliques.get(o).and_then(Option::as_ref))
            .map(|c| {
                let x = d.gather(&c.sep);
                let n = c.sep.n;
                let mut v = 0.;
                for i in 0..n {
                    let row = &c.msg.h[i * n..(i + 1) * n];
                    let hx: f64 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
                    v += x[i] * (0.5 * hx + c.msg.g[i]);
                }
                v
            })
            .sum()
    }
}

/// Eliminate the leading `frontal` block of `h` (over `frontal ++ sep`).
fn eliminate(frontal: Layout, sep: Layout, h: &Normal) -> (Clique, Normal) {
    let n = h.n;
    let (f, s) = (frontal.n, sep.n);
    let l = cholesky_block(&h.h, n, f);
    // ls = L⁻¹ H_FS (column by column), y = L⁻¹ g_F.
    let mut ls = vec![0.; f * s];
    let mut col = vec![0.; f];
    for j in 0..s {
        for i in 0..f {
            col[i] = h.h[i * n + f + j];
        }
        forward(&l, f, &mut col);
        for i in 0..f {
            ls[i * s + j] = col[i];
        }
    }
    let mut y: Vec<f64> = h.g[..f].to_vec();
    forward(&l, f, &mut y);
    let mut msg = Normal::new(s);
    for a in 0..s {
        let mut ga = h.g[f + a];
        for i in 0..f {
            ga -= ls[i * s + a] * y[i];
        }
        msg.g[a] = ga;
        for b in a..s {
            let mut v = h.h[(f + a) * n + f + b];
            for i in 0..f {
                v -= ls[i * s + a] * ls[i * s + b];
            }
            msg.h[a * s + b] = v;
            msg.h[b * s + a] = v;
        }
    }
    msg.cost = h.cost;
    (
        Clique {
            frontal,
            sep,
            parent: None,
            children: Vec::new(),
            l,
            ls,
            y,
            msg: Normal::new(0),
        },
        msg,
    )
}

/// Add the factor `src` (over `from`) into `dst` (over `to`).
fn embed(dst: &mut Normal, to: &Layout, src: &Normal, from: &Layout) {
    let map: Vec<(usize, usize, usize)> = from
        .keys
        .iter()
        .enumerate()
        .map(|(i, k)| (from.offs[i], to.col(*k), k.dim()))
        .collect();
    let (n, m) = (dst.n, src.n);
    for &(si, di, ni) in &map {
        for a in 0..ni {
            dst.g[di + a] += src.g[si + a];
            for &(sj, dj, nj) in &map {
                let s = &src.h[(si + a) * m + sj..(si + a) * m + sj + nj];
                let d = &mut dst.h[(di + a) * n + dj..(di + a) * n + dj + nj];
                for b in 0..nj {
                    d[b] += s[b];
                }
            }
        }
    }
    dst.cost += src.cost;
}

/// Lower Cholesky of the leading `f × f` block of row-major `a` (stride `n`),
/// written to a compact `f × f` buffer. Adds a small ridge until positive.
fn cholesky_block(a: &[f64], n: usize, f: usize) -> Vec<f64> {
    let scale = (0..f).map(|i| a[i * n + i].abs()).fold(0., f64::max);
    let mut ridge = 1e-9;
    loop {
        let mut l = vec![0.; f * f];
        let mut ok = true;
        'outer: for j in 0..f {
            let mut d = a[j * n + j] + ridge;
            for k in 0..j {
                d -= l[j * f + k] * l[j * f + k];
            }
            if !(d > 0.) || !d.is_finite() {
                ok = false;
                break 'outer;
            }
            let d = d.sqrt();
            l[j * f + j] = d;
            for i in j + 1..f {
                let mut s = a[i * n + j];
                for k in 0..j {
                    s -= l[i * f + k] * l[j * f + k];
                }
                l[i * f + j] = s / d;
            }
        }
        if ok {
            return l;
        }
        ridge = if ridge < 1e-12 * scale {
            1e-12 * scale
        } else {
            ridge * 100.
        };
        assert!(ridge.is_finite() && ridge < 1e30, "cholesky failed");
    }
}

/// Solve `L x = b` in place.
fn forward(l: &[f64], f: usize, b: &mut [f64]) {
    for i in 0..f {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * f + k] * b[k];
        }
        b[i] = s / l[i * f + i];
    }
}
/// Solve `Lᵀ x = b` in place.
fn backward(l: &[f64], f: usize, b: &mut [f64]) {
    for i in (0..f).rev() {
        let mut s = b[i];
        for k in i + 1..f {
            s -= l[k * f + i] * b[k];
        }
        b[i] = s / l[i * f + i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slam::problem::solve_damped;

    fn rnd(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
    }

    /// Random dense factor over `keys` with `rows` residuals.
    fn random_factor(keys: Vec<Key>, rows: usize, seed: &mut u64) -> Linear {
        let layout = Layout::new(keys);
        let n = layout.n;
        let mut normal = Normal::new(n);
        for _ in 0..rows {
            let j: Vec<f64> = (0..n).map(|_| rnd(seed)).collect();
            let r = rnd(seed);
            for a in 0..n {
                normal.g[a] += j[a] * r;
                for b in 0..n {
                    normal.h[a * n + b] += j[a] * j[b];
                }
            }
            normal.cost += 0.5 * r * r;
        }
        Linear { layout, normal }
    }

    #[derive(Default)]
    struct Problem {
        factors: Vec<Option<Linear>>,
    }
    impl Linearize for Problem {
        fn linearize(&self, f: FactorId) -> Linear {
            let l = self.factors[f].as_ref().unwrap();
            Linear {
                layout: l.layout.clone(),
                normal: l.normal.clone(),
            }
        }
    }
    impl Problem {
        fn add(&mut self, isam: &mut Isam2, f: Linear) -> FactorId {
            let id = self.factors.len();
            isam.add_factor(id, f.layout.keys.clone());
            self.factors.push(Some(f));
            id
        }
        fn keys(&self) -> Vec<Key> {
            let mut keys: Vec<Key> = self
                .factors
                .iter()
                .flatten()
                .flat_map(|f| f.layout.keys.iter().copied())
                .collect();
            keys.sort();
            keys.dedup();
            keys
        }
        fn batch(&self) -> (Layout, Vec<f64>) {
            let all = Layout::new(self.keys());
            let mut h = Normal::new(all.n);
            for f in self.factors.iter().flatten() {
                embed(&mut h, &all, &f.normal, &f.layout);
            }
            let x = solve_damped(&h, 0.).unwrap();
            (all, x)
        }
        fn objective(&self, d: &Deltas) -> f64 {
            self.factors.iter().flatten().map(|f| quadratic(f, d)).sum()
        }
    }

    fn quadratic(f: &Linear, d: &Deltas) -> f64 {
        let x = d.gather(&f.layout);
        let n = f.layout.n;
        (0..n)
            .map(|i| {
                let hx: f64 = (0..n).map(|j| f.normal.h[i * n + j] * x[j]).sum();
                x[i] * (0.5 * hx + f.normal.g[i])
            })
            .sum()
    }

    fn deltas(ncp: usize, nanchor: usize) -> Deltas {
        Deltas {
            cp: vec![[0.; 6]; ncp],
            anchor: vec![[0.; 6]; nanchor],
            ..Default::default()
        }
    }

    fn assert_matches_batch(p: &Problem, d: &Deltas, tol: f64) {
        let (all, x) = p.batch();
        let got = d.gather(&all);
        for (i, (a, b)) in got.iter().zip(&x).enumerate() {
            assert!((a - b).abs() < tol, "column {i}: {a} vs {b}");
        }
    }

    /// One sweep of a chronological problem: CPs `k..k+3`, gravity and,
    /// every few sweeps, an anchor.
    fn sweep(k: usize, seed: &mut u64) -> Linear {
        let mut keys: Vec<Key> = (k..k + 4).map(Key::Cp).collect();
        keys.push(Key::Gravity);
        keys.push(Key::Anchor(k / 5));
        random_factor(keys, 40, seed)
    }

    fn last_keys(k: usize) -> HashSet<Key> {
        let mut last: HashSet<Key> = (k..k + 4).map(Key::Cp).collect();
        last.insert(Key::Gravity);
        last.insert(Key::Anchor(k / 5));
        last
    }

    #[test]
    fn incremental_updates_match_the_batch_solution() {
        let mut s = 3;
        let mut isam = Isam2::default();
        let mut p = Problem::default();
        let mut d = deltas(64, 16);
        for k in 0..40 {
            p.add(&mut isam, sweep(k, &mut s));
            isam.update(&p, &last_keys(k), &mut d);
            isam.propagate(&mut d, None);
            assert_matches_batch(&p, &d, 1e-7);
        }
        // Chronological updates only re-eliminate a small top.
        assert!(
            isam.stats.reeliminated < 12 * isam.stats.updates,
            "{:?}",
            isam.stats
        );
    }

    #[test]
    fn loop_closures_and_changed_factors_match_the_batch_solution() {
        let mut s = 11;
        let mut isam = Isam2::default();
        let mut p = Problem::default();
        let mut d = deltas(80, 20);
        let mut ids = Vec::new();
        for k in 0..60 {
            ids.push(p.add(&mut isam, sweep(k, &mut s)));
            // Revisits: factors between the newest CPs and an old anchor.
            if k >= 30 && k % 3 == 0 {
                let old = Key::Anchor((k - 30) / 5);
                let f = random_factor(vec![Key::Cp(k + 1), old], 8, &mut s);
                p.add(&mut isam, f);
            }
            // Relinearization of an old sweep: new values, same keys.
            if k % 7 == 6 {
                let j = ids[k / 2];
                p.factors[j] = Some(sweep(k / 2, &mut s));
                isam.touch_factor(j);
            }
            // Re-association with a different key set.
            if k % 11 == 10 {
                let j = ids[k - 3];
                let mut f = sweep(k - 3, &mut s);
                f = random_factor(
                    f.layout
                        .keys
                        .iter()
                        .copied()
                        .filter(|k| !matches!(k, Key::Anchor(_)))
                        .collect(),
                    40,
                    &mut s,
                );
                isam.replace_factor(j, f.layout.keys.clone());
                p.factors[j] = Some(f);
            }
            isam.update(&p, &last_keys(k), &mut d);
            isam.propagate(&mut d, None);
            assert_matches_batch(&p, &d, 1e-6);
        }
        // Removing a factor.
        isam.remove_factor(ids[10]);
        p.factors[ids[10]] = None;
        isam.update(&p, &last_keys(59), &mut d);
        isam.propagate(&mut d, None);
        assert_matches_batch(&p, &d, 1e-6);
    }

    #[test]
    fn boundary_messages_summarize_the_orphans() {
        // Top factors + orphan messages = full objective up to a constant,
        // once the orphan variables are at their conditional optimum.
        let mut s = 5;
        let mut isam = Isam2::default();
        let mut p = Problem::default();
        let mut d = deltas(40, 8);
        for k in 0..30 {
            p.add(&mut isam, sweep(k, &mut s));
            isam.update(&p, &last_keys(k), &mut d);
            isam.propagate(&mut d, None);
        }
        let id = p.add(&mut isam, sweep(30, &mut s));
        let up = isam.update(&p, &last_keys(30), &mut d);
        assert!(up.factors.contains(&id));
        isam.propagate(&mut d, None);
        let restricted = |d: &Deltas| {
            up.factors
                .iter()
                .map(|&f| quadratic(p.factors[f].as_ref().unwrap(), d))
                .sum::<f64>()
                + isam.boundary_cost(d)
        };
        let base = (p.objective(&d), restricted(&d));
        for trial in 0..5 {
            let mut q = d.clone();
            for k in &up.keys {
                for v in q.get_mut(*k) {
                    *v += 0.01 * rnd(&mut s);
                }
            }
            // Orphan variables follow their conditionals.
            let mut full = q.clone();
            isam.propagate(&mut full, None);
            let a = p.objective(&full) - base.0;
            let b = restricted(&q) - base.1;
            assert!((a - b).abs() < 1e-8 * (1. + a.abs()), "{trial}: {a} vs {b}");
        }
    }

    #[test]
    fn wildfire_stops_where_nothing_changes() {
        let mut s = 13;
        let mut isam = Isam2::default();
        let mut p = Problem::default();
        let mut d = deltas(64, 16);
        for k in 0..50 {
            p.add(&mut isam, sweep(k, &mut s));
            isam.update(&p, &last_keys(k), &mut d);
        }
        isam.propagate(&mut d, None);
        // Nothing changed: the wildfire visits only the orphans themselves.
        let written = isam.propagate(&mut d, Some(1e-9));
        assert!(written.len() < 20, "visited {}", written.len());
        assert_matches_batch(&p, &d, 1e-7);
    }
}
