//! Continuous-time LiDAR–inertial SLAM, split into a bounded front end and a
//! pose-graph back end ([`Graph`]).
//!
//! **Front end (odometry frame).** A non-uniform cumulative cubic B-spline on
//! SO(3)×R³ whose knot spacing follows the IMU motion intensity, one IMU
//! bias block per LiDAR sweep and the gravity direction, estimated by
//! incremental smoothing ([`Isam2`]) from raw IMU samples, a bias random
//! walk, a weak jerk prior and point-to-plane factors of every return at its
//! own time. States older than `marginalize_lag_s` behind the active window
//! are *marginalized* into one square-root prior, so memory and update cost
//! stay bounded however long the recording.
//!
//! **Map.** A sequence of *submaps*, each storing its returns in the frame of
//! an anchor (the front-end pose at the submap start). The back end
//! estimates every anchor in the map frame from odometry, IMU tilt and loop
//! closures; the map is the submaps placed at those anchors.
//!
//! **Tracking.** Sweeps are registered against a tracking map assembled from
//! the *trusted* submaps around the current pose (recent ones, and old ones
//! linked by a loop closure), each placed relative to the current submap by
//! the back end. A loop closure therefore corrects the geometry that the
//! following sweeps track against (map reuse) without a jump in the
//! front end.
//!
//! **Loop closure.** When a submap is complete, old submaps within a
//! drift-dependent radius, and the best match of a rotation-invariant place
//! descriptor, are registered against it by multi-hypothesis ICP. Accepted
//! matches become graph factors; the graph rejects matches that the rest of
//! it outvotes.
use super::factors::{self, Pose, act, between, compose, inverse, through_spline};
use super::graph::{Graph, GraphParams, Loop};
use super::isam2::{Deltas, FactorId, Isam2, Key, Layout, Linear, Linearize};
use super::map::PointMap;
use super::{
    m3::*,
    problem::{self, MAXC, Normal, SqrtInfo},
    registration,
    spline::{SpanCache, Spline},
};
use crate::io::spatial::CellSet;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};
use std::ops::Range;

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct Params {
    /// Adaptive knot spacing: `max / (1 + |ω|/ω_ref + |a_dyn|/a_ref)`,
    /// clamped to `[min, max]`, from the IMU over each new interval.
    pub min_knot_spacing_s: f64,
    pub max_knot_spacing_s: f64,
    pub knot_omega_ref_rad_s: f64,
    pub knot_accel_ref_m_s2: f64,
    /// Active window behind the newest sweep end (s): its returns are
    /// re-associated and its states relinearized on every iteration.
    pub window_s: f64,
    /// Map hash cell (m); also the neighbour search radius.
    pub map_voxel_m: f64,
    /// Map resolution: one stored point per voxel of this edge (m).
    pub map_resolution_m: f64,
    /// Maximum distance of the k nearest neighbours from their fitted plane (m).
    pub plane_thickness_m: f64,
    /// Feature downsampling voxel (m) and cap per sweep.
    pub feature_voxel_m: f64,
    pub max_features: usize,
    /// Tracking range (m); returns farther away neither register nor map.
    pub max_range_m: f64,
    /// Gauss–Newton iterations (with re-association) per sweep.
    pub max_iterations: usize,
    /// A group is re-associated in a later iteration only once its pose
    /// has moved this far since its last association (m, degrees).
    pub reassociate_m: f64,
    pub reassociate_deg: f64,
    /// Multiplier of the discrete IMU noise σ (model error of a cubic spline).
    pub imu_noise_scale: f64,
    /// Time constant (s) of the measured high-frequency IMU noise. Each IMU
    /// residual is weighted by the larger of the nominal σ and this
    /// measured σ, so vibration (rotors, engines) is down-weighted instead
    /// of being absorbed by the biases. 0 disables.
    pub imu_vibration_tau_s: f64,
    /// Range noise of one return (m).
    pub lidar_sigma_m: f64,
    /// Cauchy scale on whitened point residuals.
    pub cauchy: f64,
    /// Fraction of a frozen sweep's LiDAR residuals counted as independent
    /// when its associations are collapsed into a prior. Neighbouring
    /// returns share their map plane and its fitting error, so counting
    /// thousands of them as independent is overconfident. Active (tracking)
    /// factors keep full weight; this scales only the collapsed priors,
    /// without moving the robust (outlier) threshold.
    pub lidar_info_scale: f64,
    /// Front-end states this long behind the active window are
    /// marginalized (s).
    pub marginalize_lag_s: f64,
    /// IMU duration for initialization (s).
    pub init_s: f64,
    /// Interval of the saved trajectory (s).
    pub output_interval_s: f64,
    /// Jerk prior scales (m/s³, rad/s³).
    pub jerk_m_s3: f64,
    pub jerk_rad_s3: f64,
    /// Fluid relinearization thresholds on `Δ`: rotations of control points
    /// and anchors (rad), their positions (m) and the gravity direction
    /// (rad). IMU biases enter linearly and are never relinearized.
    pub relinearize_rad: f64,
    pub relinearize_m: f64,
    pub relinearize_gravity_rad: f64,
    /// Wildfire threshold of back-substitution into old states, and the
    /// interval of a complete back-substitution and relinearization check (s).
    pub wildfire: f64,
    pub full_backsub_s: f64,
    /// A new submap starts when the pose has moved this far from the current
    /// submap's anchor (m, degrees) or after this long (s).
    pub submap_distance_m: f64,
    pub submap_angle_deg: f64,
    pub submap_duration_s: f64,
    /// Trusted submaps whose anchor lies within this distance of the current
    /// pose form the tracking map (m).
    pub tracking_radius_m: f64,
    /// Tie between a live anchor and the spline pose at its time (m,
    /// degrees).
    pub anchor_sigma_m: f64,
    pub anchor_sigma_deg: f64,
    /// Back-end odometry noise between consecutive anchors: a constant plus
    /// a part proportional to the distance between them (m + fraction,
    /// degrees + degrees per metre).
    pub odom_sigma_m: f64,
    pub odom_drift: f64,
    pub odom_sigma_deg: f64,
    pub odom_drift_deg_per_m: f64,
    /// Noise of the IMU-observed roll and pitch of every anchor (degrees).
    pub tilt_sigma_deg: f64,
    /// Submaps younger than this are trusted without a loop closure; older
    /// ones are loop candidates (s).
    pub loop_min_age_s: f64,
    /// Disable loop detection for controlled comparisons without changing anchor retirement.
    pub enable_loops: bool,
    /// Search radius around the completed submap's anchor (m), widened by
    /// `loop_drift` times the distance travelled since the candidate, up to
    /// `loop_radius_max_m`.
    pub loop_radius_m: f64,
    pub loop_drift: f64,
    pub loop_radius_max_m: f64,
    /// Registration hypotheses cover horizontal offsets up to this far from
    /// the estimated relative pose, in steps of the coarse ICP radius (m);
    /// widened in the same way up to `loop_search_max_m`.
    pub loop_search_m: f64,
    pub loop_search_max_m: f64,
    /// Largest rotation a loop may correct relative to the estimate
    /// (degrees). LiDAR–inertial yaw drift is a few degrees; a match that
    /// claims more (e.g. the opposite heading in a symmetric corridor) is
    /// an aliased place.
    pub loop_max_rotation_deg: f64,
    /// Drift consistency: a loop may correct at most `loop_gate_m +
    /// loop_drift × path` metres and `loop_gate_deg +
    /// loop_drift_deg_per_m × path` degrees, path being the distance
    /// travelled since the candidate. A larger correction is more than
    /// odometry can have drifted: an aliased place (e.g. the floor below in
    /// a stairwell), however well it registers.
    pub loop_gate_m: f64,
    pub loop_gate_deg: f64,
    pub loop_drift_deg_per_m: f64,
    /// Place recognition: a candidate whose descriptor distance (0–1) is
    /// below this is registered even when the pose estimate puts it far
    /// away. 0 disables it.
    pub place_max_distance: f64,
    /// Rejection of ambiguous matches: the winner must explain at least
    /// this many more source points than any hypothesis that converged to a
    /// different pose.
    pub loop_min_margin_points: usize,
    /// Rejection of degenerate matches: smallest over largest eigenvalue of
    /// the translation information of the final ICP.
    pub loop_min_conditioning: f64,
    /// Target of the loop registration: candidate ± this many submaps.
    pub loop_neighbors: usize,
    /// Pairwise consistency with recent loops into the same neighbourhood:
    /// loops whose newer submap is at most this many submaps back are
    /// compared, and the new measurement must agree with one of them within
    /// these tolerances.
    pub loop_consistency_submaps: usize,
    pub loop_consistency_m: f64,
    pub loop_consistency_deg: f64,
    /// ICP acceptance: inlier fraction and RMS of inliers (m).
    pub icp_min_inliers: f64,
    pub icp_max_rmse_m: f64,
    /// Noise of a loop-closure factor (m, degrees).
    pub loop_sigma_m: f64,
    pub loop_sigma_deg: f64,
    /// A loop whose whitened residual (in units of `loop_sigma_m`) stays
    /// above this after optimization conflicts with the rest of the graph
    /// and may be outvoted (m).
    pub loop_reject_m: f64,
    /// Exported map voxel (m).
    pub export_voxel_m: f64,
}
impl Params {
    fn graph(&self) -> GraphParams {
        GraphParams {
            odom_sigma_m: self.odom_sigma_m,
            odom_drift: self.odom_drift,
            odom_sigma_deg: self.odom_sigma_deg,
            odom_drift_deg_per_m: self.odom_drift_deg_per_m,
            tilt_sigma_deg: self.tilt_sigma_deg,
            loop_sigma_m: self.loop_sigma_m,
            loop_sigma_deg: self.loop_sigma_deg,
            loop_reject_m: self.loop_reject_m,
        }
    }
}

impl Default for Params {
    fn default() -> Self {
        Self {
            min_knot_spacing_s: 0.025,
            max_knot_spacing_s: 0.1,
            knot_omega_ref_rad_s: 1.0,
            knot_accel_ref_m_s2: 4.0,
            window_s: 0.2,
            map_voxel_m: 1.0,
            map_resolution_m: 0.2,
            plane_thickness_m: 0.1,
            feature_voxel_m: 0.4,
            max_features: 2000,
            max_range_m: 60.,
            max_iterations: 6,
            reassociate_m: 0.003,
            reassociate_deg: 0.015,
            imu_noise_scale: 1.0,
            imu_vibration_tau_s: 0.2,
            lidar_sigma_m: 0.05,
            cauchy: 1.0,
            lidar_info_scale: 0.1,
            marginalize_lag_s: 2.0,
            init_s: 1.0,
            output_interval_s: 0.05,
            jerk_m_s3: 500.,
            jerk_rad_s3: 200.,
            relinearize_rad: 1e-2,
            relinearize_m: 5e-2,
            relinearize_gravity_rad: 5e-3,
            wildfire: 1e-5,
            full_backsub_s: 1.0,
            submap_distance_m: 10.,
            submap_angle_deg: 60.,
            submap_duration_s: 20.,
            tracking_radius_m: 60.,
            anchor_sigma_m: 1e-3,
            anchor_sigma_deg: 0.01,
            odom_sigma_m: 0.02,
            odom_drift: 0.005,
            odom_sigma_deg: 0.05,
            odom_drift_deg_per_m: 0.01,
            tilt_sigma_deg: 0.1,
            loop_min_age_s: 30.,
            enable_loops: true,
            loop_radius_m: 15.,
            loop_drift: 0.02,
            loop_radius_max_m: 40.,
            loop_search_m: 6.,
            loop_search_max_m: 12.,
            loop_max_rotation_deg: 15.,
            loop_gate_m: 1.,
            loop_gate_deg: 1.,
            loop_drift_deg_per_m: 0.02,
            place_max_distance: 0.3,
            loop_min_margin_points: 100,
            loop_min_conditioning: 1e-3,
            loop_neighbors: 2,
            loop_consistency_submaps: 10,
            loop_consistency_m: 1.0,
            loop_consistency_deg: 2.0,
            icp_min_inliers: 0.35,
            icp_max_rmse_m: 0.1,
            loop_sigma_m: 0.05,
            loop_sigma_deg: 0.2,
            loop_reject_m: 1.0,
            export_voxel_m: 0.1,
        }
    }
}

/// IMU noise model (continuous-time densities, SI).
#[derive(Clone, Copy, Debug)]
pub struct Noise {
    pub gyro_density: f64,
    pub accel_density: f64,
    pub gyro_walk: f64,
    pub accel_walk: f64,
    pub gravity: f64,
}

#[derive(Clone, Copy)]
struct ImuSample {
    t: f64,
    gyro: V3,
    accel: V3,
    /// Measured high-frequency noise σ (gyro, accel) around this sample:
    /// signal the spline cannot follow (vibration), see `push_imu`.
    hf: (f64, f64),
}
struct Sweep {
    t1: f64,
    /// Body-frame returns with acquisition time, sorted by time.
    points: Vec<(f64, V3)>,
    /// Indices of the downsampled registration features.
    features: Vec<usize>,
    /// Already in the map (bootstrap sweep): never a factor.
    mapped: bool,
}
#[derive(Clone, Copy)]
enum Value {
    Pose(M3, V3),
    Bias([f64; 6]),
    Gravity(M3),
}
/// A square-root factor `½‖r₀ + J (x ⊟ x₀)‖²` anchored at `x0`.
struct Prior {
    blocks: Vec<Key>,
    x0: Vec<Value>,
    info: SqrtInfo,
}
/// A return associated with a plane of the tracking map: in the frame of a
/// live submap's anchor (`submap: Some`), or in the odometry frame for a
/// frozen submap placed by the back end (`None`).
#[derive(Clone, Copy)]
struct Assoc {
    t: f64,
    x: V3,
    normal: V3,
    center: V3,
    sigma: f64,
    submap: Option<usize>,
}

/// Values of every state block: used both for the linearization point and
/// for the estimate `lin ⊕ Δ`.
#[derive(Clone)]
struct State {
    spline: Spline,
    bias: Vec<[f64; 6]>,
    gravity_rot: M3,
    /// Front-end (odometry-frame) anchor of every submap; only live ones
    /// are variables.
    anchors: Vec<Pose>,
}

/// The factors of one sweep interval `[t0, t1)`; group `k` owns bias block `k`.
struct Group {
    t0: f64,
    t1: f64,
    /// Control points touched by the factors of the interval.
    cps: Range<usize>,
    /// Re-associated and relinearized every iteration.
    active: bool,
    assoc: Vec<Assoc>,
    /// Live anchors of the LiDAR factor (sorted).
    anchors: Vec<usize>,
    /// Frozen LiDAR information of an inactive group.
    collapsed: Option<Prior>,
    local: FactorId,
    lidar: FactorId,
}

enum Factor {
    /// IMU, bias walk, jerk (and the initial prior) of a group.
    Local(usize),
    /// Point-to-plane factors of a group (active or collapsed).
    Lidar(usize),
    /// Everything marginalized so far, on the oldest live states.
    Marginal,
    /// A live anchor tied to the spline pose at its submap's start.
    Tie(usize),
    /// The first submap's anchor held at its initial pose (map gauge).
    Fixed(usize, Pose),
}

/// Completed submaps' points, kept in one file each under `dir` and
/// memory-mapped: the OS keeps resident only the pages that tracking and
/// loop search read, and may drop them again, so the heap holds only the
/// open submap however long the recording is.
struct Spill {
    dir: std::path::PathBuf,
}

/// A piece of the map in the frame of its anchor.
pub struct Submap {
    /// Anchor time (s since the IMU origin).
    pub t: f64,
    /// Tracking points (map resolution) and export points, anchor frame.
    pub points: Vec<[f32; 3]>,
    pub export: Vec<[f32; 3]>,
    /// Once paged out: the mapped file, tracking points then export points,
    /// and the number of tracking points.
    paged: Option<(memmap2::Mmap, usize)>,
    seen: Option<(CellSet, CellSet)>,
    /// Trusted for tracking after a verified loop closure (or a prior map).
    pub linked: bool,
    fixed: bool,
    /// Its anchor is still a front-end variable.
    live: bool,
    /// Place descriptor, computed when the submap is complete.
    descriptor: Option<super::place::Descriptor>,
}

impl Submap {
    fn new(t: f64) -> Self {
        Self {
            t,
            points: Vec::new(),
            export: Vec::new(),
            paged: None,
            seen: Some(Default::default()),
            linked: false,
            fixed: false,
            live: false,
            descriptor: None,
        }
    }
    fn insert(&mut self, local: &[V3], resolution: f64, export_voxel: f64) {
        let Some((seen, seen_export)) = &mut self.seen else {
            return;
        };
        for p in local {
            let f = p.map(|v| v as f32);
            if seen.insert(p.map(|v| (v / resolution).floor() as i64)) {
                self.points.push(f);
            }
            if seen_export.insert(p.map(|v| (v / export_voxel).floor() as i64)) {
                self.export.push(f);
            }
        }
    }
    /// Release the voxel sets once the submap is complete.
    fn close(&mut self) {
        self.seen = None;
    }
    fn mapped(&self) -> Option<(&[[f32; 3]], usize)> {
        self.paged.as_ref().map(|(m, n)| {
            // SAFETY: page-aligned little-endian f32 triples written by
            // `page_out`; the file is private to this run and never rewritten.
            let all: &[[f32; 3]] =
                unsafe { std::slice::from_raw_parts(m.as_ptr().cast(), m.len() / 12) };
            (all, *n)
        })
    }
    /// Tracking points (anchor frame).
    pub fn points(&self) -> &[[f32; 3]] {
        match self.mapped() {
            Some((all, n)) => &all[..n],
            None => &self.points,
        }
    }
    /// Export points (anchor frame).
    pub fn export(&self) -> &[[f32; 3]] {
        match self.mapped() {
            Some((all, n)) => &all[n..],
            None => &self.export,
        }
    }
    /// Move the points of a completed submap to `path` and map it.
    fn page_out(&mut self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write;
        const { assert!(cfg!(target_endian = "little")) };
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        let mut w = std::io::BufWriter::new(file);
        for p in self.points.iter().chain(&self.export) {
            for v in p {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        let file = w.into_inner().map_err(|e| e.into_error())?;
        if self.points.len() + self.export.len() == 0 {
            return Ok(());
        }
        // SAFETY: written above and never modified while mapped.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        assert_eq!(map.as_ptr().align_offset(4), 0);
        self.paged = Some((map, self.points.len()));
        self.points = Vec::new();
        self.export = Vec::new();
        Ok(())
    }
}

/// The odometry-frame map that sweeps are registered against: each member
/// submap placed relative to the current one by the back end.
/// A loop candidate of a completed submap: initial guess `T_cs`, search
/// radius and the target neighbourhood `lo..hi`.
struct LoopAttempt {
    c: usize,
    init: Pose,
    search: f64,
    by_place: bool,
    lo: usize,
    hi: usize,
}

/// What a background loop search needs, copied out of the estimator: the
/// target submaps (placement relative to the candidate, points) and the
/// source points.
struct LoopInput {
    target: Vec<(Pose, Vec<[f32; 3]>)>,
    source: Vec<[f32; 3]>,
    init: Pose,
    offsets: Vec<V3>,
}

/// Registration of each attempt (or none) and its target-building and
/// search times (ms).
type LoopResults = Vec<(Option<registration::Search>, f64, f64)>;

struct PendingLoops {
    s: usize,
    attempts: Vec<LoopAttempt>,
    handle: std::thread::JoinHandle<LoopResults>,
}

const LOOP_RADII: [f64; 4] = [2.0, 1.0, 0.5, 0.25];

fn run_loop_search(inputs: Vec<LoopInput>) -> LoopResults {
    inputs
        .into_iter()
        .map(|input| {
            let clock = std::time::Instant::now();
            let points: Vec<V3> = input
                .target
                .iter()
                .flat_map(|(rel, pts)| pts.iter().map(move |q| act(rel, q.map(f64::from))))
                .collect();
            let target = registration::Target::new(&points, &LOOP_RADII);
            drop(points);
            let target_ms = clock.elapsed().as_secs_f64() * 1e3;
            let clock = std::time::Instant::now();
            let mut seen = CellSet::default();
            let source: Vec<V3> = input
                .source
                .iter()
                .map(|q| q.map(f64::from))
                .filter(|x| seen.insert(x.map(|v| (v / 0.5).floor() as i64)))
                .collect();
            let found = registration::search(&target, &source, input.init, &input.offsets, 20);
            (found, target_ms, clock.elapsed().as_secs_f64() * 1e3)
        })
        .collect()
}

struct Tracking {
    map: PointMap,
    /// Submap, placement and whether its anchor is a front-end variable.
    members: Vec<(usize, Pose, bool)>,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Stats {
    pub sweeps: usize,
    pub correspondences: usize,
    pub iterations: usize,
    pub point_rmse_m: f64,
    pub elapsed_ms: f64,
    /// Knot spacing chosen for the newest interval (s).
    pub knot_spacing_s: f64,
    /// States relinearized outside the active window (cumulative).
    pub relinearized: usize,
    pub submaps: usize,
    pub tracked_submaps: usize,
    pub tracking_rebuilds: usize,
    pub loop_attempts: usize,
    pub loops: usize,
    /// Verified matches rejected by the pairwise consistency check.
    pub loop_rejected_inconsistent: usize,
    /// Accepted loops later outvoted in the graph.
    pub loop_outvoted: usize,
    /// Loops found by place recognition (not by pose proximity).
    pub loop_by_place: usize,
    /// Front-end groups marginalized.
    pub marginalized: usize,
    /// Submap anchors handed from the front end to the back end.
    pub retired_anchors: usize,
    /// Cumulative wall time per stage (ms).
    pub profile: Profile,
}

#[derive(Default, Debug, Clone, Copy, Serialize)]
pub struct Profile {
    pub warm_ms: f64,
    pub assoc_ms: f64,
    pub update_ms: f64,
    pub cost_ms: f64,
    /// Deactivation, map insertion, loop detection, settling and tracking.
    pub finalize_ms: f64,
    pub collapse_ms: f64,
    pub insert_ms: f64,
    pub loop_ms: f64,
    /// Parts of `loop_ms`: building registration targets, and the search.
    pub loop_target_ms: f64,
    pub loop_search_ms: f64,
    pub settle_ms: f64,
    pub tracking_ms: f64,
    pub marginalize_ms: f64,
    pub lm_trials: usize,
}

/// Read-only view of the factors at one set of values.
struct Model<'a> {
    st: &'a State,
    p: &'a Params,
    noise: &'a Noise,
    sigma: (f64, f64),
    gravity0: V3,
    imu: &'a [ImuSample],
    groups: &'a [Group],
    factors: &'a [Factor],
    submaps: &'a [Submap],
    init_prior: Option<&'a Prior>,
    marginal: Option<&'a Prior>,
    lidar: bool,
}

/// A [`Model`] over the estimator's fields at `$st` (field-wise borrows, so
/// the smoother and `Δ` stay mutable).
macro_rules! model {
    ($s:ident, $st:expr) => {
        Model {
            st: $st,
            p: &$s.p,
            noise: &$s.noise,
            sigma: ($s.sigma_g, $s.sigma_a),
            gravity0: $s.gravity0,
            imu: &$s.imu,
            groups: &$s.groups,
            factors: &$s.factors,
            submaps: &$s.submaps,
            init_prior: $s.init_prior.as_ref(),
            marginal: $s.marginal.as_ref(),
            lidar: $s.use_lidar,
        }
    };
}

pub struct Estimator {
    p: Params,
    noise: Noise,
    origin: i64,
    lidar_rot: M3,
    lidar_pos: V3,
    min_range: f64,
    /// Gravity is `gravity_rot · [0, 0, −g]`.
    gravity0: V3,
    sigma_g: f64,
    sigma_a: f64,
    /// Running variance of the IMU second differences (gyro, accel).
    hf_var: (f64, f64),
    spill: Option<Spill>,
    /// Loop searches of the last completed submap, running in the background.
    pending: Option<PendingLoops>,
    est: Option<State>,
    lin: Option<State>,
    delta: Deltas,
    isam: Isam2,
    factors: Vec<Factor>,
    imu: Vec<ImuSample>,
    sweeps: VecDeque<Sweep>,
    /// Start of the active window.
    horizon: f64,
    init_prior: Option<Prior>,
    /// Prior from the marginalized states, and its factor.
    marginal: Option<Prior>,
    marginal_id: Option<FactorId>,
    /// First group that is not marginalized.
    first_live: usize,
    /// Most recently retired submap: the back end's reference for placing
    /// frozen submaps in the odometry frame.
    reference: Option<usize>,
    groups: Vec<Group>,
    /// Back end: map-frame anchors, odometry, tilt and loop closures.
    pub graph: Graph,
    pub submaps: Vec<Submap>,
    tracking: Tracking,
    seed: Vec<V3>,
    use_lidar: bool,
    last_full: f64,
    /// World points of the newest sweep (for display).
    pub last_scan: Vec<V3>,
    /// Map-frame trajectory samples (ns, R, p): as they leave the active
    /// window (online), replaced by the smoothed estimate in
    /// [`Self::finish`].
    pub trajectory: Vec<(i64, M3, V3)>,
    /// The same samples in the odometry frame, with the submap current at
    /// the time.
    odom_trajectory: Vec<(f64, Pose, usize)>,
    next_output: f64,
    pub stats: Stats,
    pub last_pose: Option<(i64, M3, V3)>,
    init_time: f64,
}

impl Estimator {
    pub fn new(p: Params, noise: Noise, lidar_to_body: (M3, V3), min_range: f64) -> Self {
        // The dense matrices are small: faer's own parallelism would give
        // every worker thread a ~17 MB matrix-multiply scratch buffer for good.
        faer::set_global_parallelism(faer::Par::Seq);
        Self {
            noise,
            origin: i64::MIN,
            lidar_rot: lidar_to_body.0,
            lidar_pos: lidar_to_body.1,
            min_range,
            gravity0: [0., 0., -noise.gravity],
            sigma_g: 0.,
            sigma_a: 0.,
            hf_var: (0., 0.),
            spill: None,
            pending: None,
            est: None,
            lin: None,
            delta: Deltas::default(),
            isam: Isam2::default(),
            factors: Vec::new(),
            imu: Vec::new(),
            sweeps: VecDeque::new(),
            horizon: 0.,
            init_prior: None,
            marginal: None,
            marginal_id: None,
            first_live: 0,
            reference: None,
            groups: Vec::new(),
            graph: Graph::new(p.graph()),
            submaps: Vec::new(),
            tracking: Tracking {
                map: PointMap::new(p.map_voxel_m, p.map_resolution_m),
                members: Vec::new(),
            },
            seed: Vec::new(),
            use_lidar: true,
            last_full: f64::NEG_INFINITY,
            last_scan: Vec::new(),
            trajectory: Vec::new(),
            odom_trajectory: Vec::new(),
            next_output: 0.,
            stats: Stats::default(),
            last_pose: None,
            init_time: f64::INFINITY,
            p,
        }
    }

    /// A prior map in the world frame (tests): a fixed, trusted submap.
    #[cfg(test)]
    pub fn seed_map(&mut self, points: Vec<V3>) {
        self.seed = points;
    }

    pub fn biases(&self) -> Option<[f64; 6]> {
        self.est.as_ref().and_then(|s| s.bias.last().copied())
    }
    fn time(&self, ns: i64) -> f64 {
        (ns - self.origin) as f64 * 1e-9
    }
    fn ns(&self, t: f64) -> i64 {
        self.origin + (t * 1e9).round() as i64
    }
    fn est(&self) -> &State {
        self.est.as_ref().unwrap()
    }
    fn lin(&self) -> &State {
        self.lin.as_ref().unwrap()
    }
    /// Common rotation that levels the estimated gravity to −z for output.
    pub fn leveling(&self) -> M3 {
        self.est.as_ref().map_or(I3, |s| tr(&s.gravity_rot))
    }
    /// Map-frame estimate of submap `s`'s anchor.
    pub fn anchor(&self, s: usize) -> Pose {
        self.graph.anchors[s]
    }
    /// Points of the tracking map (for display).
    pub fn tracking_points(&self) -> impl Iterator<Item = &V3> {
        self.tracking.map.points()
    }
    pub fn tracking_len(&self) -> usize {
        self.tracking.map.len()
    }
    /// Anchor positions of the active loop closures (for display).
    pub fn loop_edges(&self) -> Vec<(V3, V3)> {
        let g = &self.graph;
        (0..g.loops.len())
            .filter(|&l| g.loop_active[l])
            .map(|l| (g.anchors[g.loops[l].a].1, g.anchors[g.loops[l].b].1))
            .collect()
    }
    /// Submap pairs `(old, new)` of every accepted loop closure and whether
    /// the graph kept it.
    pub fn loop_closures(&self) -> Vec<(usize, usize, bool)> {
        let g = &self.graph;
        (0..g.loops.len())
            .map(|l| (g.loops[l].a, g.loops[l].b, g.loop_active[l]))
            .collect()
    }
    /// Residual of every loop closure at the estimate: (translation m, rotation °).
    pub fn loop_residuals(&self) -> Vec<(f64, f64)> {
        (0..self.graph.loops.len())
            .map(|l| self.graph.loop_residual(l))
            .collect()
    }
    /// Unit gravity direction in the odometry frame.
    fn down(&self) -> V3 {
        let g = mv(&self.est().gravity_rot, self.gravity0);
        scale(g, 1. / norm(g))
    }
    /// Submaps whose anchor is still a front-end variable.
    pub fn live_anchors(&self) -> usize {
        self.submaps.iter().filter(|m| m.live).count()
    }
    /// Dimension of the marginal prior.
    pub fn marginal_dim(&self) -> usize {
        self.marginal.as_ref().map_or(0, |p| p.info.n)
    }
    /// Approximate heap use by component (MB), for diagnostics.
    pub fn memory_breakdown(&self) -> String {
        let mb = |b: usize| b as f64 / 1e6;
        let pts: usize = self.submaps.iter().map(|m| m.points.capacity() * 12).sum();
        let paged: usize = self
            .submaps
            .iter()
            .filter_map(|m| m.paged.as_ref())
            .map(|p| p.0.len())
            .sum();
        let exp: usize = self.submaps.iter().map(|m| m.export.capacity() * 12).sum();
        let seen: usize = self
            .submaps
            .iter()
            .filter_map(|m| m.seen.as_ref())
            .map(|(a, b)| (a.capacity() + b.capacity()) * 25)
            .sum();
        let groups = self.groups.len() * std::mem::size_of::<Group>()
            + self
                .groups
                .iter()
                .map(|g| g.assoc.capacity() * std::mem::size_of::<Assoc>())
                .sum::<usize>();
        let anon = std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|t| {
                t.lines()
                    .find(|l| l.starts_with("RssAnon"))
                    .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
            })
            .unwrap_or(0.)
            / 1e3;
        format!(
            "mem: anon {anon:.0} paged {:.0} submap_points {:.0} export {:.0} seen {:.0} tracking_pts {} ({:.0}) imu {:.0} groups {:.0} ({}) factors {} odom_traj {:.0} traj {:.0} isam {:.0} cps {}",
            mb(paged),
            mb(pts),
            mb(exp),
            mb(seen),
            self.tracking.map.len(),
            mb(self.tracking.map.len() * 40),
            mb(self.imu.capacity() * std::mem::size_of::<ImuSample>()),
            mb(groups),
            self.groups.len(),
            self.factors.len(),
            mb(self.odom_trajectory.capacity() * 100),
            mb(self.trajectory.capacity() * 100),
            mb(self.isam.memory_bytes()),
            self.est.as_ref().map_or(0, |s| s.spline.len()),
        )
    }
    /// Bytes held by the Bayes tree.
    pub fn smoother_memory_bytes(&self) -> usize {
        self.isam.memory_bytes()
    }
    pub fn cliques(&self) -> usize {
        self.isam.len()
    }
    pub fn smoother_stats(&self) -> super::isam2::Stats {
        self.isam.stats
    }

    /// IMU samples with time in `[t0, t1)`.
    fn imu_range(&self, t0: f64, t1: f64) -> &[ImuSample] {
        imu_range(&self.imu, t0, t1)
    }
    /// Index of the group whose interval contains `t` (clamped).
    fn group_of(&self, t: f64) -> usize {
        self.groups
            .partition_point(|g| g.t1 <= t)
            .min(self.groups.len().saturating_sub(1))
    }

    pub fn push_imu(&mut self, ns: i64, gyro: V3, accel: V3) {
        if self.origin == i64::MIN {
            self.origin = ns;
        }
        let t = self.time(ns);
        if self.imu.last().is_some_and(|s| s.t >= t) {
            return;
        }
        let hf = self.vibration(t, gyro, accel);
        self.imu.push(ImuSample { t, gyro, accel, hf });
        if self.est.is_none() {
            // Keep only what initialization can use.
            let keep = self.imu.partition_point(|s| s.t < t - 4. * self.p.init_s);
            if keep > 1024 {
                self.imu.drain(..keep);
            }
        } else if self.groups.last().is_some_and(|g| t < g.t1) {
            // A late sample changes an existing group.
            let k = self.group_of(t);
            self.isam.touch_factor(self.groups[k].local);
        }
    }

    /// High-frequency noise σ (gyro, accel) at a new sample. The second
    /// difference of white noise has variance 6σ², while motion the spline
    /// can represent contributes almost nothing at IMU rates; its running
    /// mean (time constant `imu_vibration_tau_s`) measures what the IMU
    /// factors must treat as noise.
    fn vibration(&mut self, t: f64, gyro: V3, accel: V3) -> (f64, f64) {
        let tau = self.p.imu_vibration_tau_s;
        let n = self.imu.len();
        if tau <= 0. || n < 2 {
            return (0., 0.);
        }
        let (a, b) = (&self.imu[n - 2], &self.imu[n - 1]);
        if t - a.t > 0.1 {
            return (self.hf_var.0.sqrt(), self.hf_var.1.sqrt());
        }
        let d2 = |x: V3, y: V3, z: V3| -> f64 { norm(add(sub(x, scale(y, 2.)), z)).powi(2) / 18. };
        let (vg, va) = (d2(a.gyro, b.gyro, gyro), d2(a.accel, b.accel, accel));
        let w = ((t - b.t) / tau).clamp(0., 1.);
        if self.hf_var == (0., 0.) {
            self.hf_var = (vg, va);
        } else {
            self.hf_var.0 += w * (vg - self.hf_var.0);
            self.hf_var.1 += w * (va - self.hf_var.1);
        }
        (self.hf_var.0.sqrt(), self.hf_var.1.sqrt())
    }

    /// Process one LiDAR sweep. Returns false while waiting for initialization.
    pub fn push_sweep(&mut self, start_ns: i64, end_ns: i64, raw: &[(u32, [f32; 3])]) -> bool {
        if self.origin == i64::MIN {
            return false;
        }
        let clock = std::time::Instant::now();
        let (t0, t1) = (self.time(start_ns), self.time(end_ns));
        if !(t1 > t0) {
            return false;
        }
        let mut points: Vec<(f64, V3)> = raw
            .iter()
            .filter(|(_, p)| p.iter().all(|v| v.is_finite()))
            .map(|&(offset, p)| {
                let x = add(mv(&self.lidar_rot, p.map(f64::from)), self.lidar_pos);
                (self.time(start_ns + i64::from(offset)), x)
            })
            .filter(|(_, x)| {
                let r = norm(*x);
                r >= self.min_range && r <= self.p.max_range_m
            })
            .collect();
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        if self.est.is_none() && !self.initialize(t0, t1) {
            return false;
        }
        let horizon = self.horizon;
        points.retain(|(t, _)| *t >= horizon);
        let features = downsample(&points, self.p.feature_voxel_m, self.p.max_features);
        // Extend the trajectory with motion-adaptive knots, and open a new
        // group with its bias block.
        let end = self.est().spline.end_time();
        if end < t1 {
            let dt = self.knot_spacing(end, t1);
            let n = ((t1 - end) / dt).ceil().max(1.) as usize;
            for k in 1..=n {
                let t = if k == n {
                    t1
                } else {
                    end + (t1 - end) * k as f64 / n as f64
                };
                let est = self.est.as_mut().unwrap();
                est.spline.push_knot(t);
                let g = est.spline.len() - 1;
                let (r, p) = (*est.spline.rot(g), *est.spline.pos(g));
                self.lin.as_mut().unwrap().spline.push_cp(t, r, p);
                self.delta.cp.push([0.; 6]);
            }
            self.stats.knot_spacing_s = (t1 - end) / n as f64;
            let b = *self.est().bias.last().unwrap();
            self.est.as_mut().unwrap().bias.push(b);
            self.lin.as_mut().unwrap().bias.push(b);
            self.delta.bias.push([0.; 6]);
            let t0 = self.groups.last().unwrap().t1;
            let t1 = self.est().spline.end_time();
            self.push_group(t0, t1);
        }
        let bootstrap = self.tracking.map.len() == 0;
        self.sweeps.push_back(Sweep {
            t1,
            points,
            features,
            mapped: false,
        });
        self.optimize();
        if bootstrap {
            let sweep = self.sweeps.back_mut().unwrap();
            sweep.mapped = true;
            let spline = &self.est.as_ref().unwrap().spline;
            let world: Vec<V3> = sweep
                .points
                .iter()
                .map(|&(t, x)| act(&spline.pose(t), x))
                .collect();
            self.insert_points(&world);
        }
        let finalize = std::time::Instant::now();
        self.deactivate(t1 - self.p.window_s);
        let settle = std::time::Instant::now();
        self.settle(t1, false);
        self.stats.profile.settle_ms += settle.elapsed().as_secs_f64() * 1e3;
        self.stats.profile.finalize_ms += finalize.elapsed().as_secs_f64() * 1e3;
        {
            let spline = &self.est().spline;
            let sweep = self.sweeps.back().unwrap();
            self.last_scan = sweep
                .features
                .iter()
                .map(|&i| {
                    let (t, x) = sweep.points[i];
                    act(&spline.pose(t), x)
                })
                .collect();
        }
        let (r, p) = self.est().spline.pose(t1);
        self.last_pose = Some((end_ns, r, p));
        self.stats.sweeps += 1;
        self.stats.submaps = self.submaps.len();
        self.stats.elapsed_ms = clock.elapsed().as_secs_f64() * 1e3;
        true
    }

    /// Gravity from the mean specific force, gyro bias from a still start.
    fn initialize(&mut self, t0: f64, t1: f64) -> bool {
        let window: Vec<ImuSample> = self
            .imu
            .iter()
            .filter(|s| s.t <= t0 && s.t > t0 - self.p.init_s)
            .copied()
            .collect();
        if window.len() < 20 || window[window.len() - 1].t - window[0].t < 0.8 * self.p.init_s {
            return false;
        }
        let n = window.len() as f64;
        let mean = |f: fn(&ImuSample) -> V3| {
            window
                .iter()
                .fold([0.; 3], |a, s| add(a, f(s)))
                .map(|v| v / n)
        };
        let (acc, gyro) = (mean(|s| s.accel), mean(|s| s.gyro));
        let gyro_spread = window
            .iter()
            .map(|s| norm(sub(s.gyro, gyro)).powi(2))
            .sum::<f64>()
            / n;
        let still = gyro_spread.sqrt() < 0.05 && (norm(acc) - self.noise.gravity).abs() < 0.3;
        let rate = (n - 1.) / (window[window.len() - 1].t - window[0].t);
        self.sigma_g = self.noise.gyro_density * rate.sqrt() * self.p.imu_noise_scale;
        self.sigma_a = self.noise.accel_density * rate.sqrt() * self.p.imu_noise_scale;
        // R₀ maps the measured "up" (specific force at rest) to world +z.
        let up = scale(acc, 1. / norm(acc));
        let axis = cross(up, [0., 0., 1.]);
        let s = norm(axis);
        let angle = s.atan2(up[2]);
        let r0 = if s > 1e-9 {
            exp(scale(axis, angle / s))
        } else if up[2] > 0. {
            I3
        } else {
            exp([std::f64::consts::PI, 0., 0.])
        };
        let segments = ((t1 - t0) / self.p.max_knot_spacing_s).ceil().max(1.) as usize;
        let spline = Spline::uniform(t0, (t1 - t0) / segments as f64, segments, r0, [0.; 3]);
        let bg = if still { gyro } else { [0.; 3] };
        let bias0 = [bg[0], bg[1], bg[2], 0., 0., 0.];
        // Gauge (position, yaw), initial biases and gravity direction.
        let tilt = if still { 0.02 } else { 0.15 };
        let gyro_sigma = if still { 0.003 } else { 0.05 };
        let sig = [
            1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, gyro_sigma, gyro_sigma, gyro_sigma, 0.2, 0.2, 0.2,
            tilt, tilt, 1.,
        ];
        let m = sig.len();
        let mut j = vec![0.; m * m];
        for i in 0..m {
            j[i * m + i] = 1. / sig[i];
        }
        self.init_prior = Some(Prior {
            blocks: vec![Key::Cp(0), Key::Bias(0), Key::Gravity],
            x0: vec![
                Value::Pose(r0, [0.; 3]),
                Value::Bias(bias0),
                Value::Gravity(I3),
            ],
            info: SqrtInfo {
                j,
                r0: vec![0.; m],
                rows: m,
                n: m,
            },
        });
        self.imu.retain(|s| s.t >= t0);
        self.horizon = t0;
        self.init_time = t0;
        self.next_output = t0;
        self.last_full = t0;
        let state = State {
            spline,
            bias: vec![bias0],
            gravity_rot: I3,
            anchors: Vec::new(),
        };
        self.delta = Deltas {
            cp: vec![[0.; 6]; state.spline.len()],
            bias: vec![[0.; 6]],
            ..Default::default()
        };
        let end = state.spline.end_time();
        self.est = Some(state.clone());
        self.lin = Some(state);
        self.push_group(t0, end);
        if !self.seed.is_empty() {
            // Prior map: a fixed submap in the world (= odometry) frame.
            let down = self.down();
            self.graph.add((I3, [0.; 3]), down, false);
            self.add_anchor((I3, [0.; 3]));
            let mut map = Submap::new(t0);
            map.fixed = true;
            map.linked = true;
            let seed = std::mem::take(&mut self.seed);
            map.insert(&seed, self.p.map_resolution_m, self.p.export_voxel_m);
            map.close();
            self.submaps.push(map);
        }
        // The first trajectory submap fixes the map frame to the odometry
        // frame at the start.
        self.new_submap(t0);
        self.refresh_tracking(true);
        eprintln!(
            "SLAM initialized: {} start, gravity tilt {:.2}°, gyro bias {:?}",
            if still { "still" } else { "moving" },
            angle.to_degrees(),
            bg
        );
        true
    }

    /// Register a new factor with the smoother.
    fn add_factor(&mut self, f: Factor) -> FactorId {
        let id = self.factors.len();
        self.factors.push(f);
        let keys = self.factor_keys(id);
        self.isam.add_factor(id, keys);
        id
    }

    fn factor_keys(&self, id: FactorId) -> Vec<Key> {
        match self.factors[id] {
            Factor::Local(k) => self.local_layout(k).keys,
            Factor::Lidar(k) => self.lidar_layout(k).keys,
            Factor::Marginal => self.marginal.as_ref().unwrap().blocks.clone(),
            Factor::Tie(s) => {
                let first = self.lin().spline.first_index(self.submaps[s].t);
                let mut keys = vec![Key::Anchor(s)];
                keys.extend((first..first + 4).map(Key::Cp));
                keys
            }
            Factor::Fixed(s, _) => vec![Key::Anchor(s)],
        }
    }

    fn local_layout(&self, k: usize) -> Layout {
        local_layout(&self.groups[k], k)
    }
    fn lidar_layout(&self, k: usize) -> Layout {
        lidar_layout(&self.groups[k])
    }

    fn push_group(&mut self, t0: f64, t1: f64) {
        let spline = &self.lin().spline;
        let lo = spline.first_index(t0);
        let hi = spline.first_index(t1 - 1e-9) + 3;
        let k = self.groups.len();
        self.groups.push(Group {
            t0,
            t1,
            cps: lo..hi + 1,
            active: true,
            assoc: Vec::new(),
            anchors: Vec::new(),
            collapsed: None,
            local: usize::MAX,
            lidar: usize::MAX,
        });
        self.groups[k].local = self.add_factor(Factor::Local(k));
        self.groups[k].lidar = self.add_factor(Factor::Lidar(k));
    }

    /// Start a submap anchored at the front-end pose at `t`; the back end
    /// places it after the previous one.
    fn new_submap(&mut self, t: f64) {
        let pose = self.est().spline.pose(t);
        let down = self.down();
        let first = !self.submaps.iter().any(|m| !m.fixed);
        let s = self.graph.add(pose, down, true);
        debug_assert_eq!(s, self.submaps.len());
        self.add_anchor(pose);
        let mut map = Submap::new(t);
        map.live = true;
        self.submaps.push(map);
        self.add_factor(Factor::Tie(s));
        if first {
            // The first submap fixes the map frame, as the start pose fixes
            // the trajectory. Its anchor is tied to the spline at t0, which
            // blends the first control points; without this, the bootstrap
            // map can slide with a poorly initialized (moving-start)
            // trajectory and the LiDAR cannot pull it back.
            self.add_factor(Factor::Fixed(s, pose));
        }
    }

    /// A front-end anchor at `pose` (a variable while its submap is live).
    fn add_anchor(&mut self, pose: Pose) {
        self.est.as_mut().unwrap().anchors.push(pose);
        self.lin.as_mut().unwrap().anchors.push(pose);
        self.delta.anchor.push([0.; 6]);
    }

    /// Copy the live front-end anchors into the back end's odometry.
    fn sync_graph(&mut self) {
        let est = self.est.as_ref().unwrap();
        for (s, m) in self.submaps.iter().enumerate() {
            if m.live {
                self.graph.odom[s] = est.anchors[s];
            }
        }
        let down = self.down();
        self.graph.set_down(down);
    }

    /// Knot spacing for `(t0, t1]` from the IMU motion intensity in that interval.
    fn knot_spacing(&self, t0: f64, t1: f64) -> f64 {
        let bias = self.biases().unwrap_or([0.; 6]);
        let g = self.noise.gravity;
        let (mut w, mut a, mut n) = (0., 0., 0.);
        for s in self.imu_range(t0 - 0.02, t1 + 1e-12) {
            if s.t <= t0 - 0.02 {
                continue;
            }
            w += norm(sub(s.gyro, [bias[0], bias[1], bias[2]]));
            a += (norm(sub(s.accel, [bias[3], bias[4], bias[5]])) - g).abs();
            n += 1.;
        }
        let (min, max) = (self.p.min_knot_spacing_s, self.p.max_knot_spacing_s);
        if n == 0. {
            return max;
        }
        let activity =
            1. + w / n / self.p.knot_omega_ref_rad_s + a / n / self.p.knot_accel_ref_m_s2;
        (max / activity).clamp(min, max)
    }

    // ------------------------------------------------------------- states
    /// `est[key] = lin[key] ⊕ Δ[key]`.
    fn apply(&mut self, key: Key) {
        let d = self.delta.get(key);
        let lin = self.lin.as_ref().unwrap();
        let est = self.est.as_mut().unwrap();
        match key {
            Key::Cp(g) => est.spline.set(
                g,
                retract(lin.spline.rot(g), [d[0], d[1], d[2]]),
                add(*lin.spline.pos(g), [d[3], d[4], d[5]]),
            ),
            Key::Bias(k) => {
                for i in 0..6 {
                    est.bias[k][i] = lin.bias[k][i] + d[i];
                }
            }
            // Rotation about g₀ is unobservable and not applied.
            Key::Gravity => est.gravity_rot = retract(&lin.gravity_rot, [d[0], d[1], 0.]),
            Key::Anchor(s) => {
                let (r, p) = lin.anchors[s];
                est.anchors[s] = (retract(&r, [d[0], d[1], d[2]]), add(p, [d[3], d[4], d[5]]));
            }
        }
    }
    /// Move the linearization point of `key` to its estimate (`Δ = 0`).
    fn relinearize(&mut self, key: Key) {
        let est = self.est.as_ref().unwrap();
        let lin = self.lin.as_mut().unwrap();
        match key {
            Key::Cp(g) => lin.spline.set(g, *est.spline.rot(g), *est.spline.pos(g)),
            Key::Bias(k) => lin.bias[k] = est.bias[k],
            Key::Gravity => lin.gravity_rot = est.gravity_rot,
            Key::Anchor(s) => lin.anchors[s] = est.anchors[s],
        }
        self.delta.get_mut(key).fill(0.);
    }
    /// Whether `Δ[key]` exceeds the fluid relinearization threshold.
    fn exceeds(&self, key: Key) -> bool {
        let d = self.delta.get(key);
        let max = |r: Range<usize>| d[r].iter().fold(0f64, |a, v| a.max(v.abs()));
        match key {
            Key::Cp(_) | Key::Anchor(_) => {
                max(0..3) > self.p.relinearize_rad || max(3..6) > self.p.relinearize_m
            }
            Key::Bias(_) => false,
            Key::Gravity => max(0..2) > self.p.relinearize_gravity_rad,
        }
    }

    fn model<'a>(&'a self, st: &'a State) -> Model<'a> {
        model!(self, st)
    }

    // --------------------------------------------------------- association
    fn associate(&self, k: usize) -> Vec<Assoc> {
        let g = &self.groups[k];
        let spline = &self.est().spline;
        let end = spline.end_time();
        let candidates: Vec<(f64, V3)> = self
            .sweeps
            .iter()
            .filter(|s| !s.mapped)
            .flat_map(|s| s.features.iter().map(|&i| s.points[i]))
            .filter(|(t, _)| *t >= g.t0 && *t < g.t1 && *t <= end)
            .collect();
        let sigma2 = self.p.lidar_sigma_m.powi(2);
        let (radius, thick) = (self.p.map_voxel_m, self.p.plane_thickness_m);
        let members = &self.tracking.members;
        candidates
            .par_chunks(128)
            .flat_map_iter(|chunk| {
                let mut cache = None;
                chunk
                    .iter()
                    .map(move |&(t, x)| (act(&spline.pose_with(t, &mut cache), x), t, x))
                    .collect::<Vec<_>>()
            })
            .filter_map(|(world, t, x)| {
                let plane = self.tracking.map.plane(world, radius, thick)?;
                let (s, (rb, pb), live) = members[plane.tag as usize];
                let angular = 0.0005 * norm(x);
                let sigma = (sigma2 + angular * angular + plane.variance).sqrt();
                Some(if live {
                    Assoc {
                        t,
                        x,
                        normal: mtv(&rb, plane.normal),
                        center: mtv(&rb, sub(plane.center, pb)),
                        sigma,
                        submap: Some(s),
                    }
                } else {
                    Assoc {
                        t,
                        x,
                        normal: plane.normal,
                        center: plane.center,
                        sigma,
                        submap: None,
                    }
                })
            })
            .collect()
    }

    /// Install new associations of active group `k`, re-registering its
    /// LiDAR factor if the set of live anchors changed.
    fn set_associations(&mut self, k: usize, assoc: Vec<Assoc>) {
        let mut anchors: Vec<usize> = assoc.iter().filter_map(|a| a.submap).collect();
        anchors.sort_unstable();
        anchors.dedup();
        let g = &mut self.groups[k];
        g.assoc = assoc;
        if anchors != g.anchors {
            g.anchors = anchors;
            let keys = self.lidar_layout(k).keys;
            self.isam.replace_factor(self.groups[k].lidar, keys);
        }
    }

    // ---------------------------------------------------------------- solver
    /// One incremental Gauss–Newton update with fixed associations:
    /// relinearize, re-eliminate the top of the Bayes tree, solve it and
    /// accept the step with a backtracking line search. Returns the step norm.
    fn iterate(&mut self, lidar: bool) -> Option<f64> {
        self.use_lidar = lidar;
        let clock = std::time::Instant::now();
        // Active factors are relinearized every iteration; keys only they
        // touch move their linearization point to the estimate, others only
        // past the fluid threshold (which pulls in all their factors).
        let window: Vec<FactorId> = self
            .groups
            .iter()
            .filter(|g| g.active)
            .flat_map(|g| [g.local, g.lidar])
            .collect();
        let mut active: HashSet<FactorId> = window.iter().copied().collect();
        let mut work = window.clone();
        let mut seen: HashSet<Key> = HashSet::new();
        let mut relin: Vec<Key> = Vec::new();
        while let Some(f) = work.pop() {
            let keys = self.isam.factor_keys(f).unwrap_or(&[]).to_vec();
            for k in keys {
                if !seen.insert(k) {
                    continue;
                }
                let factors = self.isam.factors_of(k);
                if factors.iter().all(|g| active.contains(g)) {
                    relin.push(k);
                } else if self.exceeds(k) {
                    relin.push(k);
                    self.stats.relinearized += 1;
                    for &g in factors {
                        if active.insert(g) {
                            work.push(g);
                        }
                    }
                }
            }
        }
        for k in relin {
            self.relinearize(k);
        }
        for &f in &active {
            self.isam.touch_factor(f);
        }
        let last: HashSet<Key> = window
            .iter()
            .flat_map(|&f| self.isam.factor_keys(f).unwrap_or(&[]).iter().copied())
            .collect();
        let before = self.delta.clone();
        let up = {
            let model = model!(self, self.lin.as_ref().unwrap());
            self.isam.update(&model, &last, &mut self.delta)
        };
        self.stats.profile.update_ms += clock.elapsed().as_secs_f64() * 1e3;
        if up.keys.is_empty() {
            return Some(0.);
        }
        let clock = std::time::Instant::now();
        let cost = |this: &Self, d: &Deltas| {
            let model = this.model(this.est());
            let f: f64 = up.factors.par_iter().map(|&f| model.cost(f)).sum();
            f + this.isam.boundary_cost(d)
        };
        let before_cost = cost(self, &before);
        self.stats.profile.cost_ms += clock.elapsed().as_secs_f64() * 1e3;
        let current: Vec<Vec<f64>> = up.keys.iter().map(|k| before.get(*k).to_vec()).collect();
        let solved: Vec<Vec<f64>> = up
            .keys
            .iter()
            .map(|k| self.delta.get(*k).to_vec())
            .collect();
        let step2: f64 = current
            .iter()
            .zip(&solved)
            .flat_map(|(c, s)| c.iter().zip(s).map(|(a, b)| (a - b) * (a - b)))
            .sum();
        for alpha in [1., 0.5, 0.25, 0.1] {
            self.stats.profile.lm_trials += 1;
            for (i, key) in up.keys.iter().enumerate() {
                let d = self.delta.get_mut(*key);
                for j in 0..d.len() {
                    d[j] = current[i][j] + alpha * (solved[i][j] - current[i][j]);
                }
                self.apply(*key);
            }
            let clock = std::time::Instant::now();
            let after = cost(self, &self.delta);
            self.stats.profile.cost_ms += clock.elapsed().as_secs_f64() * 1e3;
            if std::env::var_os("SLAM_DEBUG").is_some() {
                eprintln!(
                    "  gn lidar={lidar} top={} factors={} α={alpha} cost {before_cost:.1} -> {after:.1} step={:.2e}",
                    up.keys.len(),
                    up.factors.len(),
                    step2.sqrt()
                );
            }
            if after <= before_cost {
                return Some(alpha * step2.sqrt());
            }
        }
        for (i, key) in up.keys.iter().enumerate() {
            self.delta.get_mut(*key).copy_from_slice(&current[i]);
            self.apply(*key);
        }
        None
    }

    fn optimize(&mut self) {
        // Inertial warm start places the newly added control points.
        let warm = std::time::Instant::now();
        let p0 = self.stats.profile;
        for _ in 0..3 {
            if self.iterate(false).is_none_or(|s| s < 1e-6) {
                break;
            }
        }
        self.stats.profile = Profile {
            lm_trials: self.stats.profile.lm_trials,
            ..p0
        };
        self.stats.profile.warm_ms += warm.elapsed().as_secs_f64() * 1e3;
        if self.tracking.map.len() == 0 {
            return;
        }
        let active: Vec<usize> = (0..self.groups.len())
            .filter(|&k| self.groups[k].active)
            .collect();
        let mut associated: Vec<Option<Pose>> = vec![None; active.len()];
        for it in 0..self.p.max_iterations {
            let clock = std::time::Instant::now();
            for (i, &k) in active.iter().enumerate() {
                let g = &self.groups[k];
                let pose = self.est().spline.pose(0.5 * (g.t0 + g.t1));
                if let Some(before) = associated[i] {
                    let moved = compose(&inverse(&before), &pose);
                    if norm(moved.1) < self.p.reassociate_m
                        && norm(log(&moved.0)) < self.p.reassociate_deg.to_radians()
                    {
                        continue;
                    }
                }
                associated[i] = Some(pose);
                let assoc = self.associate(k);
                self.set_associations(k, assoc);
            }
            self.stats.profile.assoc_ms += clock.elapsed().as_secs_f64() * 1e3;
            self.stats.iterations = it + 1;
            match self.iterate(true) {
                Some(step) if step > 1e-5 => {}
                _ => break,
            }
        }
        let st = self.est();
        let (sum, n) = active
            .iter()
            .flat_map(|&k| self.groups[k].assoc.iter())
            .fold((0., 0usize), |(s, n), a| {
                let q = local_point(st, a);
                (s + dot(a.normal, sub(q, a.center)).powi(2), n + 1)
            });
        self.stats.correspondences = n;
        self.stats.point_rmse_m = (sum / n.max(1) as f64).sqrt();
    }

    // ----------------------------------------------------- window and map
    /// Freeze the groups ending at or before `cutoff`: collapse their LiDAR
    /// information into an anchored square-root factor, insert their returns
    /// into the current submap and emit their trajectory samples. Starts a
    /// new submap (and looks for a loop closure) when the current one is
    /// complete.
    fn deactivate(&mut self, cutoff: f64) {
        loop {
            let k = self.groups.partition_point(|g| !g.active);
            if k >= self.groups.len() || self.groups[k].t1 > cutoff {
                break;
            }
            let (t0, t1) = (self.groups[k].t0, self.groups[k].t1);
            let clock = std::time::Instant::now();
            let collapsed = self.collapse(k);
            self.stats.profile.collapse_ms += clock.elapsed().as_secs_f64() * 1e3;
            let clock = std::time::Instant::now();
            let g = &mut self.groups[k];
            g.collapsed = collapsed;
            g.active = false;
            g.assoc = Vec::new();
            self.isam.touch_factor(self.groups[k].lidar);
            // Returns whose factors were just frozen become map geometry.
            let spline = &self.est.as_ref().unwrap().spline;
            let returns: Vec<(f64, V3)> = self
                .sweeps
                .iter()
                .filter(|s| !s.mapped)
                .flat_map(|s| s.points.iter())
                .filter(|(t, _)| *t >= t0 && *t < t1)
                .copied()
                .collect();
            let world: Vec<V3> = returns
                .par_chunks(512)
                .flat_map_iter(|chunk| {
                    let mut cache = None;
                    chunk
                        .iter()
                        .map(move |&(t, x)| act(&spline.pose_with(t, &mut cache), x))
                        .collect::<Vec<_>>()
                })
                .collect();
            let current = self.submaps.len() - 1;
            let correction = inverse(&self.to_odom());
            while self.next_output < t1 {
                let t = self.next_output;
                let pose = spline.pose(t);
                self.odom_trajectory.push((t, pose, current));
                let (r, p) = compose(&correction, &pose);
                self.trajectory.push((self.ns(t), r, p));
                self.next_output += self.p.output_interval_s;
            }
            self.insert_points(&world);
            self.stats.profile.insert_ms += clock.elapsed().as_secs_f64() * 1e3;
            self.horizon = t1;
            self.maybe_new_submap();
        }
        let horizon = self.horizon;
        while self.sweeps.front().is_some_and(|s| s.t1 < horizon) {
            self.sweeps.pop_front();
        }
        let clock = std::time::Instant::now();
        self.refresh_tracking(false);
        self.stats.profile.tracking_ms += clock.elapsed().as_secs_f64() * 1e3;
        let clock = std::time::Instant::now();
        self.marginalize(self.horizon - self.p.marginalize_lag_s);
        self.retire_anchors();
        self.stats.profile.marginalize_ms += clock.elapsed().as_secs_f64() * 1e3;
    }

    /// Odometry-frame placement of the map frame: `O_r A_r⁻¹` of the most
    /// recently retired submap `r` (identity before any): frozen submaps are
    /// placed where the back end puts them relative to it.
    fn to_odom(&self) -> Pose {
        match self.reference {
            Some(r) => compose(&self.graph.odom[r], &inverse(&self.graph.anchors[r])),
            None => (I3, [0.; 3]),
        }
    }

    /// Fold `removed` (and every other factor touching a key that
    /// `eliminated` selects) into the marginal prior: linearize them at the
    /// estimate, eliminate the selected keys by a Schur complement and keep
    /// the rest as the new marginal prior. Returns false (changing nothing)
    /// if the eliminated block is singular.
    fn fold(&mut self, mut removed: Vec<FactorId>, eliminated: impl Fn(&Key) -> bool) -> bool {
        removed.extend(self.marginal_id);
        // Each factor once: the caller's list may already hold the marginal.
        removed.sort_unstable();
        removed.dedup();
        let (gone, kept) = loop {
            let mut keys: Vec<Key> = Vec::new();
            for &f in &removed {
                for &key in self.isam.factor_keys(f).unwrap_or(&[]) {
                    if !keys.contains(&key) {
                        keys.push(key);
                    }
                }
            }
            let (gone, kept): (Vec<Key>, Vec<Key>) = keys.into_iter().partition(|k| eliminated(k));
            let mut more = false;
            for key in &gone {
                for &f in self.isam.factors_of(*key) {
                    if !removed.contains(&f) {
                        removed.push(f);
                        more = true;
                    }
                }
            }
            if !more {
                break (gone, kept);
            }
        };
        let layout = Layout::new(gone.iter().chain(&kept).copied().collect());
        let model = self.model(self.est());
        let mut normal = Normal::new(layout.n);
        for &f in &removed {
            let lin = model.linearize(f);
            embed(&mut normal, &layout, &lin.normal, &lin.layout);
        }
        let m: usize = gone.iter().map(|k| k.dim()).sum();
        let Some(info) = problem::schur(&normal, m).and_then(|h| problem::sqrt_info(&h)) else {
            return false;
        };
        let st = self.est();
        let prior = Prior {
            x0: kept.iter().map(|b| value(st, *b)).collect(),
            blocks: kept,
            info,
        };
        for f in removed {
            self.isam.remove_factor(f);
        }
        self.marginal = Some(prior);
        self.marginal_id = Some(self.add_factor(Factor::Marginal));
        true
    }

    /// Retire the anchors of submaps older than `loop_min_age_s` that no
    /// factor but the marginal (and the gauge) touches any more: they are
    /// marginalized from the front end, and their final estimate becomes
    /// the back end's odometry pose. From then on the back end places them.
    fn retire_anchors(&mut self) {
        let now = self.horizon;
        let current = self.submaps.len() - 1;
        let members: HashSet<usize> = self.tracking.members.iter().map(|m| m.0).collect();
        for s in 0..current {
            if !self.submaps[s].live
                || now - self.submaps[s + 1].t < self.p.loop_min_age_s
                || members.contains(&s)
            {
                continue;
            }
            let factors = self.isam.factors_of(Key::Anchor(s)).to_vec();
            if factors
                .iter()
                .any(|&f| !matches!(self.factors[f], Factor::Marginal | Factor::Fixed(..)))
            {
                continue;
            }
            // The gauge (if this is the first anchor) is folded in too: the
            // marginal keeps holding position and yaw.
            if !self.fold(factors, |k| *k == Key::Anchor(s)) {
                continue;
            }
            self.graph.odom[s] = self.est().anchors[s];
            self.submaps[s].live = false;
            self.reference = Some(self.reference.map_or(s, |r| r.max(s)));
            self.stats.retired_anchors += 1;
        }
    }

    /// Marginalize the inactive groups ending at or before `cutoff`, one at
    /// a time: their factors and the previous marginal are linearized at
    /// the estimate, the states only they touch are eliminated by a Schur
    /// complement, and the result becomes the new marginal prior on the
    /// states they shared with the live part (boundary control points, the
    /// last bias block, gravity).
    fn marginalize(&mut self, cutoff: f64) {
        while self.first_live + 1 < self.groups.len() {
            let k = self.first_live;
            let g = &self.groups[k];
            if g.active || g.t1 > cutoff {
                break;
            }
            let removed = vec![g.local, g.lidar];
            let boundary = self.groups[k + 1].cps.start;
            let eliminated = |key: &Key| match *key {
                Key::Cp(i) => i < boundary,
                Key::Bias(b) => b < k,
                _ => false,
            };
            if !self.fold(removed, eliminated) {
                eprintln!("marginalization: singular block, keeping group {k}");
                break;
            }
            let g = &mut self.groups[k];
            g.assoc = Vec::new();
            g.collapsed = None;
            self.first_live += 1;
            self.stats.marginalized += 1;
        }
        // IMU samples only the marginalized groups used.
        let t0 = self.groups[self.first_live].t0 - 1.;
        let old = self.imu.partition_point(|s| s.t < t0);
        if old > 4096 {
            self.imu.drain(..old);
        }
    }

    /// Odometry-frame points into the current submap and the tracking map.
    fn insert_points(&mut self, world: &[V3]) {
        let s = self.submaps.len() - 1;
        let member = self.tracking.members.iter().position(|m| m.0 == s);
        let (r, p) = match member {
            Some(i) => self.tracking.members[i].1,
            None => self.est().anchors[s],
        };
        let local: Vec<V3> = world.iter().map(|w| mtv(&r, sub(*w, p))).collect();
        self.submaps[s].insert(&local, self.p.map_resolution_m, self.p.export_voxel_m);
        if let Some(i) = member {
            self.tracking
                .map
                .insert_tagged(world.iter().map(|w| (*w, i as u32)));
        }
    }

    /// Close the current submap when the pose has moved far enough from its
    /// anchor, start the next one and look for a loop closure.
    fn maybe_new_submap(&mut self) {
        let s = self.submaps.len() - 1;
        let t = self.horizon;
        let anchor = self.est().anchors[s];
        let pose = self.est().spline.pose(t);
        let rel = compose(&inverse(&anchor), &pose);
        if norm(rel.1) < self.p.submap_distance_m
            && norm(log(&rel.0)) < self.p.submap_angle_deg.to_radians()
            && t - self.submaps[s].t < self.p.submap_duration_s
        {
            return;
        }
        self.close_submap(s);
        self.describe(s);
        self.new_submap(t);
        self.sync_graph();
        self.graph.optimize(5);
        let clock = std::time::Instant::now();
        self.join_loops();
        self.detect_loop(s);
        self.stats.profile.loop_ms += clock.elapsed().as_secs_f64() * 1e3;
    }

    /// Whether submap `s` may be tracked against now.
    fn trusted(&self, s: usize, now: f64) -> bool {
        let m = &self.submaps[s];
        m.linked || m.fixed || now - m.t < self.p.loop_min_age_s
    }

    /// Rebuild the tracking map when its set of submaps changes or their
    /// placement moved since it was built. A live submap is placed by its
    /// front-end anchor; a frozen one where the back end puts it relative to
    /// the most recently retired submap ([`Self::to_odom`]).
    fn refresh_tracking(&mut self, force: bool) {
        let st = self.est.as_ref().unwrap();
        let now = self.horizon;
        let here = st.spline.pose(now.min(st.spline.end_time())).1;
        let current = self.submaps.len() - 1;
        let to_odom = self.to_odom();
        let place = |s: usize| -> (Pose, bool) {
            if self.submaps[s].live {
                (st.anchors[s], true)
            } else {
                (compose(&to_odom, &self.graph.anchors[s]), false)
            }
        };
        let wanted: Vec<usize> = (0..self.submaps.len())
            .filter(|&s| {
                s == current
                    || (self.trusted(s, now)
                        && norm(sub(place(s).0.1, here)) <= self.p.tracking_radius_m)
            })
            .collect();
        let same = wanted.len() == self.tracking.members.len()
            && wanted
                .iter()
                .zip(&self.tracking.members)
                .all(|(s, m)| *s == m.0 && place(*s).1 == m.2);
        let moved = self.tracking.members.iter().any(|(s, (r, p), _)| {
            let ((ra, pa), _) = place(*s);
            norm(sub(pa, *p)) > 0.02 || norm(log(&mtm(r, &ra))) > 0.1f64.to_radians()
        });
        if same && !moved && !force {
            return;
        }
        // Incremental update when nothing moved and the members only gained
        // newer submaps (a rebuild inserts older submaps first, so appending
        // them gives the same map) or had live anchors retired in place (the
        // points stay where they are; only the frame of the stored planes
        // changes).
        let n = self.tracking.members.len();
        if !moved
            && !force
            && wanted.len() >= n
            && wanted
                .iter()
                .zip(&self.tracking.members)
                .all(|(s, m)| *s == m.0)
        {
            let flags: Vec<bool> = self.tracking.members.iter().map(|m| place(m.0).1).collect();
            let added: Vec<(usize, Pose, bool)> = wanted[n..]
                .iter()
                .map(|&s| {
                    let (pose, live) = place(s);
                    (s, pose, live)
                })
                .collect();
            let mut members = std::mem::take(&mut self.tracking.members);
            for (m, live) in members.iter_mut().zip(flags) {
                m.2 = live;
            }
            let mut map = std::mem::replace(&mut self.tracking.map, PointMap::new(1., 1.));
            for (s, pose, live) in added {
                let i = members.len() as u32;
                map.insert_tagged(
                    self.submaps[s]
                        .points()
                        .iter()
                        .map(|q| (act(&pose, q.map(f64::from)), i)),
                );
                members.push((s, pose, live));
            }
            self.tracking = Tracking { map, members };
            self.stats.tracked_submaps = wanted.len();
            return;
        }
        let members: Vec<(usize, Pose, bool)> = wanted
            .iter()
            .map(|&s| {
                let (pose, live) = place(s);
                (s, pose, live)
            })
            .collect();
        let mut map = PointMap::new(self.p.map_voxel_m, self.p.map_resolution_m);
        // Older submaps first: a region keeps the submap that saw it first,
        // so revisits associate against the old geometry (map reuse).
        for (i, (s, pose, _)) in members.iter().enumerate() {
            map.insert_tagged(
                self.submaps[*s]
                    .points()
                    .iter()
                    .map(|q| (act(pose, q.map(f64::from)), i as u32)),
            );
        }
        self.tracking = Tracking { map, members };
        self.stats.tracking_rebuilds += 1;
        self.stats.tracked_submaps = wanted.len();
    }

    /// Place descriptor of completed submap `s`, in the gravity-levelled
    /// orientation of the odometry frame around its anchor.
    fn describe(&mut self, s: usize) {
        if self.submaps[s].points().len() < 100 {
            return;
        }
        let level = mm(&self.leveling(), &self.est().anchors[s].0);
        let points: Vec<V3> = self.submaps[s]
            .points()
            .iter()
            .map(|q| mv(&level, q.map(f64::from)))
            .collect();
        self.submaps[s].descriptor = Some(super::place::Descriptor::new(&points));
    }

    /// Look for a loop closure of completed submap `s`: the nearest old
    /// submap within a radius that grows with the distance travelled since
    /// it (pose proximity), then the best place-descriptor match anywhere
    /// (place recognition). The first verified match becomes a graph factor.
    fn detect_loop(&mut self, s: usize) {
        if !self.p.enable_loops {
            return;
        }
        if self.submaps[s].points().len() < 100 {
            return;
        }
        let g = &self.graph;
        let t = self.submaps[s].t;
        let here = g.anchors[s];
        let tracked: HashSet<usize> = self.tracking.members.iter().map(|m| m.0).collect();
        let lev = self.leveling();
        let eligible: Vec<usize> = (0..s)
            .filter(|&j| {
                !self.submaps[j].fixed
                    && t - self.submaps[j].t >= self.p.loop_min_age_s
                    && !tracked.contains(&j)
                    && self.submaps[j].points().len() >= 100
            })
            .collect();
        let travelled = |j: usize| (g.path_m[s] - g.path_m[j]).abs();
        let mut attempts: Vec<(usize, Pose, f64, bool)> = Vec::new();
        // Proximity: the nearest old submap, and the one with the most path
        // in between (it carries the most information about the drift).
        let near: Vec<(usize, f64)> = eligible
            .iter()
            .map(|&j| (j, norm(sub(g.anchors[j].1, here.1))))
            .filter(|&(j, d)| {
                d <= (self.p.loop_radius_m + self.p.loop_drift * travelled(j))
                    .min(self.p.loop_radius_max_m)
            })
            .collect();
        let nearest = near.iter().min_by(|a, b| a.1.total_cmp(&b.1)).map(|a| a.0);
        let farthest = near
            .iter()
            .max_by(|a, b| travelled(a.0).total_cmp(&travelled(b.0)))
            .map(|a| a.0);
        for c in [nearest, farthest].into_iter().flatten() {
            if attempts.iter().any(|a| a.0 == c) {
                continue;
            }
            let search = (self.p.loop_drift * travelled(c))
                .clamp(self.p.loop_search_m, self.p.loop_search_max_m);
            attempts.push((c, compose(&inverse(&g.anchors[c]), &here), search, false));
        }
        if self.p.place_max_distance > 0.
            && let Some(desc) = &self.submaps[s].descriptor
            && let Some((c, distance, yaw)) = desc.best(
                eligible
                    .iter()
                    .filter(|&&j| attempts.iter().all(|a| a.0 != j))
                    .filter_map(|&j| self.submaps[j].descriptor.as_ref().map(|d| (j, d))),
            )
            && distance <= self.p.place_max_distance
        {
            // x_c = (L R_Oc)ᵀ Rz(−ψ) (L R_Os) x_s, translation unknown.
            let ls = mm(&lev, &g.odom[s].0);
            let lc = mm(&lev, &g.odom[c].0);
            let rot = mtm(&lc, &mm(&exp([0., 0., -yaw]), &ls));
            if std::env::var_os("SLAM_DEBUG").is_some() {
                eprintln!(
                    "Place candidate: submap {s} ↔ {c}, descriptor distance {distance:.3}, yaw {:.1}°",
                    yaw.to_degrees()
                );
            }
            attempts.push((c, (rot, [0.; 3]), self.p.loop_search_max_m, true));
        }
        // The registrations run in the background; their results are
        // judged when the next submap completes (or at the end).
        let attempts: Vec<LoopAttempt> = attempts
            .into_iter()
            .map(|(c, init, search, by_place)| LoopAttempt {
                c,
                init,
                search,
                by_place,
                lo: c.saturating_sub(self.p.loop_neighbors),
                hi: (c + self.p.loop_neighbors + 1).min(s),
            })
            .collect();
        if attempts.is_empty() {
            return;
        }
        let inputs: Vec<LoopInput> = attempts.iter().map(|a| self.loop_input(s, a)).collect();
        let handle = std::thread::spawn(move || run_loop_search(inputs));
        self.pending = Some(PendingLoops {
            s,
            attempts,
            handle,
        });
    }

    /// Wait for the background loop search and add what it verified: every
    /// verified proximity candidate becomes a factor; place recognition
    /// only when proximity found none.
    fn join_loops(&mut self) {
        let Some(pending) = self.pending.take() else {
            return;
        };
        let results = pending.handle.join().expect("loop search thread");
        let mut closed = false;
        for (a, (found, target_ms, search_ms)) in pending.attempts.iter().zip(results) {
            self.stats.profile.loop_target_ms += target_ms;
            self.stats.profile.loop_search_ms += search_ms;
            if a.by_place && closed {
                break;
            }
            if self.accept_loop(pending.s, a, found) {
                closed = true;
                if a.by_place {
                    self.stats.loop_by_place += 1;
                }
            }
        }
    }

    /// The data of a loop search of submap `s` against `a.c` (± `loop_neighbors`).
    fn loop_input(&self, s: usize, a: &LoopAttempt) -> LoopInput {
        let g = &self.graph;
        let inv_c = inverse(&g.anchors[a.c]);
        let target = (a.lo..a.hi)
            .filter(|&j| !self.submaps[j].fixed)
            .map(|j| {
                (
                    compose(&inv_c, &g.anchors[j]),
                    self.submaps[j].points().to_vec(),
                )
            })
            .collect();
        // Hypotheses on a horizontal (gravity-levelled) grid around `init`.
        let step = LOOP_RADII[0];
        let k = (a.search / step).floor() as i32;
        let to_c = mtm(&g.anchors[a.c].0, &self.est().gravity_rot);
        let offsets: Vec<V3> = (-k..=k)
            .flat_map(|i| (-k..=k).map(move |j| [step * i as f64, step * j as f64, 0.]))
            .filter(|d| norm(*d) <= a.search + 1e-9)
            .map(|d| mv(&to_c, d))
            .collect();
        LoopInput {
            target,
            source: self.submaps[s].points().to_vec(),
            init: a.init,
            offsets,
        }
    }

    /// Judge the registration `found` of submap `s` against attempt `a`
    /// and add it as a loop factor if it passes. Returns whether it did.
    fn accept_loop(
        &mut self,
        s: usize,
        a: &LoopAttempt,
        found: Option<registration::Search>,
    ) -> bool {
        self.stats.loop_attempts += 1;
        let (c, init, search, lo, hi) = (a.c, a.init, a.search, a.lo, a.hi);
        let g = &self.graph;
        let here = g.anchors[s];
        let inv_c = inverse(&g.anchors[c]);
        let Some(found) = found else {
            return false;
        };
        let fit = found.fit;
        let correction = compose(&inverse(&compose(&inv_c, &here)), &fit.pose);
        let path = (g.path_m[s] - g.path_m[c]).abs();
        let max_m = self.p.loop_gate_m + self.p.loop_drift * path;
        let max_deg = (self.p.loop_gate_deg + self.p.loop_drift_deg_per_m * path)
            .min(self.p.loop_max_rotation_deg);
        // How far the match moved from where the search was centred: a
        // corridor slide converges well outside the searched region.
        let moved = compose(&inverse(&init), &fit.pose);
        if std::env::var_os("SLAM_DEBUG").is_some() {
            eprintln!(
                "Loop candidate: submap {s} ↔ {c}, inliers {:.0}% rms {:.3} m, margin {} points, conditioning {:.3}, correction {:.2} m / {:.2}°",
                100. * fit.inliers,
                fit.rmse,
                found.margin,
                fit.conditioning,
                norm(correction.1),
                norm(log(&correction.0)).to_degrees()
            );
        }
        if fit.inliers < self.p.icp_min_inliers
            || fit.rmse > self.p.icp_max_rmse_m
            || found.margin < self.p.loop_min_margin_points
            || fit.conditioning < self.p.loop_min_conditioning
            || norm(log(&correction.0)) > max_deg.to_radians()
            || norm(correction.1) > max_m.min(self.p.loop_radius_max_m)
            || norm(moved.1) > search + LOOP_RADII[0]
        {
            return false;
        }
        // Pairwise consistency: a recent accepted loop into the same
        // neighbourhood, chained with the (short, accurate) current
        // estimates on both sides, predicts this measurement. A revisit
        // continues along the old path, so a match that disagrees with
        // every such loop is a wrong alignment (repetitive structure), not
        // new drift.
        let mut related = 0;
        let mut agrees = false;
        for (l, prior) in g.loops.iter().enumerate() {
            if !g.loop_active[l]
                || prior.a + 2 * self.p.loop_neighbors < lo
                || prior.a > hi + 2 * self.p.loop_neighbors
                || s - prior.b > self.p.loop_consistency_submaps
            {
                continue;
            }
            related += 1;
            let predicted = compose(
                &compose(&compose(&inv_c, &g.anchors[prior.a]), &prior.z),
                &compose(&inverse(&g.anchors[prior.b]), &here),
            );
            let gap = compose(&inverse(&predicted), &fit.pose);
            if norm(gap.1) <= self.p.loop_consistency_m
                && norm(log(&gap.0)) <= self.p.loop_consistency_deg.to_radians()
            {
                agrees = true;
            }
        }
        if related > 0 && !agrees {
            self.stats.loop_rejected_inconsistent += 1;
            if std::env::var_os("SLAM_DEBUG").is_some() {
                eprintln!("  rejected: inconsistent with {related} recent loop(s)");
            }
            return false;
        }
        self.graph.add_loop(Loop {
            a: c,
            b: s,
            z: fit.pose,
            sqrt_info: loop_information(&fit, self.p.loop_sigma_m),
        });
        self.sync_graph();
        self.graph.optimize(30);
        let l = self.graph.loops.len() - 1;
        self.stats.loops = self.graph.loop_active.iter().filter(|a| **a).count();
        self.stats.loop_outvoted = self.graph.loops.len() - self.stats.loops;
        if !self.graph.loop_active[l] {
            eprintln!("Loop closure {s} ↔ {c} outvoted by the graph");
            return false;
        }
        for j in lo..hi {
            self.submaps[j].linked = true;
        }
        eprintln!(
            "Loop closure: submap {s} ↔ {c} ({:.0} s apart), ICP inliers {:.0}% rms {:.3} m, correction {:.2} m / {:.2}°",
            self.submaps[s].t - self.submaps[c].t,
            100. * fit.inliers,
            fit.rmse,
            norm(correction.1),
            norm(log(&correction.0)).to_degrees()
        );
        true
    }

    /// The LiDAR information of group `k` as a square-root factor anchored
    /// at the current estimate.
    fn collapse(&self, k: usize) -> Option<Prior> {
        let g = &self.groups[k];
        if g.assoc.is_empty() {
            return None;
        }
        let st = self.est();
        let layout = self.lidar_layout(k);
        let mut normal = Normal::new(layout.n);
        add_lidar(
            self.p.cauchy,
            self.p.lidar_info_scale,
            st,
            g,
            &g.assoc,
            &layout,
            &mut normal,
        );
        let info = problem::sqrt_info(&normal)?;
        Some(Prior {
            x0: layout.keys.iter().map(|b| value(st, *b)).collect(),
            blocks: layout.keys,
            info,
        })
    }

    /// Propagate the update into old states (wildfire, or complete every
    /// `full_backsub_s` / when `full`) and relinearize those past the
    /// threshold, scheduling them for the next update.
    fn settle(&mut self, now: f64, full: bool) {
        let full = full || now - self.last_full >= self.p.full_backsub_s;
        let wildfire = (!full).then_some(self.p.wildfire);
        let written = self.isam.propagate(&mut self.delta, wildfire);
        for key in written {
            self.apply(key);
        }
        if !full {
            return;
        }
        self.last_full = now;
        let active: HashSet<FactorId> = self
            .groups
            .iter()
            .filter(|g| g.active)
            .flat_map(|g| [g.local, g.lidar])
            .collect();
        let first = self.groups[self.first_live].cps.start;
        let mut keys: Vec<Key> = (first..self.lin().spline.len()).map(Key::Cp).collect();
        keys.extend(
            (0..self.submaps.len())
                .filter(|&s| self.submaps[s].live)
                .map(Key::Anchor),
        );
        keys.push(Key::Gravity);
        for key in keys {
            if self.exceeds(key) && !self.isam.factors_of(key).iter().all(|f| active.contains(f)) {
                self.relinearize(key);
                self.isam.touch_key(key);
                self.stats.relinearized += 1;
            }
        }
    }

    /// End of recording: bring every state to its smoothed estimate
    /// (relinearizing what moved past the threshold) and replace the
    /// trajectory with the smoothed one.
    pub fn finish(&mut self) {
        if self.est.is_none() {
            return;
        }
        let now = self.groups.last().map_or(0., |g| g.t1);
        for _ in 0..6 {
            if self.isam.has_marked() {
                self.iterate(true);
            }
            self.settle(now, true);
            if !self.isam.has_marked() {
                break;
            }
        }
        let end = self
            .sweeps
            .back()
            .map_or(self.est().spline.end_time(), |s| s.t1);
        let current = self.submaps.len() - 1;
        let mut t = self.next_output;
        while t <= end {
            let pose = self.est().spline.pose(t);
            self.odom_trajectory.push((t, pose, current));
            t += self.p.output_interval_s;
        }
        self.next_output = t;
        // The last submap never completed: search it for a loop now, so a
        // recording that ends where it started (a landing, a parked
        // vehicle) closes that loop.
        let last = self.submaps.len() - 1;
        let clock = std::time::Instant::now();
        self.join_loops();
        if !self.submaps[last].fixed {
            self.close_submap(last);
            self.describe(last);
            self.sync_graph();
            self.graph.optimize(5);
            self.detect_loop(last);
            self.join_loops();
        }
        self.stats.profile.loop_ms += clock.elapsed().as_secs_f64() * 1e3;
        self.sync_graph();
        self.graph.optimize(50);
        // Each sample is corrected by its submap's anchor correction,
        // blended towards the next submap's over the submap's time span, so
        // the trajectory is continuous across submap boundaries.
        let corrections: Vec<Pose> = (0..self.graph.len())
            .map(|s| self.graph.correction(s))
            .collect();
        self.trajectory = self
            .odom_trajectory
            .iter()
            .map(|&(t, pose, s)| {
                let c = if s + 1 < self.submaps.len() {
                    let (ta, tb) = (self.submaps[s].t, self.submaps[s + 1].t);
                    let f = ((t - ta) / (tb - ta).max(1e-9)).clamp(0., 1.);
                    let (a, b) = (&corrections[s], &corrections[s + 1]);
                    (
                        mm(&a.0, &exp(scale(log(&mtm(&a.0, &b.0)), f))),
                        add(a.1, scale(sub(b.1, a.1), f)),
                    )
                } else {
                    corrections[s]
                };
                let (r, p) = compose(&c, &pose);
                (self.ns(t), r, p)
            })
            .collect();
    }

    /// Keep completed submaps' points in files under `dir` instead of the
    /// heap (see [`Spill`]).
    pub fn page_submaps_to(&mut self, dir: &std::path::Path) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        self.spill = Some(Spill {
            dir: dir.to_path_buf(),
        });
        Ok(())
    }

    /// Complete submap `s`: release its voxel sets and page its points out.
    fn close_submap(&mut self, s: usize) {
        self.submaps[s].close();
        if let Some(sp) = &self.spill
            && self.submaps[s].paged.is_none()
        {
            let path = sp.dir.join(format!("submap_{s:05}.bin"));
            if let Err(e) = self.submaps[s].page_out(&path) {
                eprintln!("Keeping submap {s} in memory: {e}");
            }
        }
    }

    /// The map: every submap's export points (anchor frame) with its
    /// smoothed anchor.
    pub fn map_submaps(&self) -> Vec<(Pose, &[[f32; 3]])> {
        self.submaps
            .iter()
            .enumerate()
            .map(|(s, m)| (self.graph.anchors[s], m.export()))
            .collect()
    }

    /// Remove the paged submap files (after the map was written).
    pub fn drop_spill(&mut self) {
        if let Some(sp) = self.spill.take() {
            for m in &mut self.submaps {
                m.paged = None;
            }
            let _ = std::fs::remove_dir_all(&sp.dir);
        }
    }
}

/// Square-root information of a loop measurement from the registration's
/// Gauss–Newton information, in the residual coordinates of the graph
/// (`[δθ, R_zᵀ δp]`). Point residuals share planes and are not independent,
/// so the scale is set by `sigma_m` on the best-observed translation; the
/// shape (which directions the geometry observes, and how rotation relates
/// to translation) is the registration's.
fn loop_information(fit: &registration::Fit, sigma_m: f64) -> Option<Vec<[f64; 6]>> {
    let h = &fit.information;
    let r = fit.pose.0;
    // e_t = R_zᵀ δp  ⇒  δp = R_z e_t:  H_e = Tᵀ H T, T = diag(I, R_z).
    let t = |i: usize, j: usize| -> f64 {
        match (i < 3, j < 3) {
            (true, true) => f64::from(i == j),
            (false, false) => r[i - 3][j - 3],
            _ => 0.,
        }
    };
    let mut he = Normal::new(6);
    for a in 0..6 {
        for b in 0..6 {
            he.h[a * 6 + b] = (0..6)
                .flat_map(|i| (0..6).map(move |j| (i, j)))
                .map(|(i, j)| t(i, a) * h[i][j] * t(j, b))
                .sum();
        }
    }
    let ht: [[f64; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| he.h[(3 + i) * 6 + 3 + j]));
    let (e, _) = crate::io::math::eigen3(ht);
    let top = e[2];
    if !(top > 0.) {
        return None;
    }
    let k = 1. / (sigma_m * sigma_m * top);
    for v in &mut he.h {
        *v *= k;
    }
    let info = problem::sqrt_info(&he)?;
    Some(
        (0..info.rows)
            .map(|row| std::array::from_fn(|c| info.j[row * 6 + c]))
            .collect(),
    )
}

fn imu_range(imu: &[ImuSample], t0: f64, t1: f64) -> &[ImuSample] {
    let a = imu.partition_point(|s| s.t < t0);
    let b = imu.partition_point(|s| s.t < t1);
    &imu[a..b.max(a)]
}

fn local_layout(g: &Group, k: usize) -> Layout {
    let mut keys: Vec<Key> = g.cps.clone().map(Key::Cp).collect();
    if k > 0 {
        keys.push(Key::Bias(k - 1));
    }
    keys.push(Key::Bias(k));
    keys.push(Key::Gravity);
    Layout::new(keys)
}

fn lidar_layout(g: &Group) -> Layout {
    let mut keys: Vec<Key> = g.cps.clone().map(Key::Cp).collect();
    keys.extend(g.anchors.iter().map(|&s| Key::Anchor(s)));
    Layout::new(keys)
}

/// A return in the frame its plane is stored in: the live anchor's frame,
/// or the odometry frame.
fn local_point(st: &State, a: &Assoc) -> V3 {
    local_point_with(st, a, &mut None)
}

fn local_point_with(st: &State, a: &Assoc, cache: &mut Option<SpanCache>) -> V3 {
    let w = act(&st.spline.pose_with(a.t, cache), a.x);
    match a.submap {
        Some(s) => act(&inverse(&st.anchors[s]), w),
        None => w,
    }
}

/// Add `src` (over `from`) into `dst` (over `to`, a superset).
fn embed(dst: &mut Normal, to: &Layout, src: &Normal, from: &Layout) {
    let cols = to.cols(&from.keys);
    let (n, m) = (dst.n, src.n);
    for a in 0..m {
        dst.g[cols[a]] += src.g[a];
        for b in 0..m {
            dst.h[cols[a] * n + cols[b]] += src.h[a * m + b];
        }
    }
    dst.cost += src.cost;
}

fn value(st: &State, key: Key) -> Value {
    match key {
        Key::Cp(g) => Value::Pose(*st.spline.rot(g), *st.spline.pos(g)),
        Key::Bias(k) => Value::Bias(st.bias[k]),
        Key::Gravity => Value::Gravity(st.gravity_rot),
        Key::Anchor(s) => Value::Pose(st.anchors[s].0, st.anchors[s].1),
    }
}

/// Point-to-plane rows of `assoc` at `st` into `normal` over `layout`.
fn add_lidar(
    c: f64,
    scale: f64,
    st: &State,
    g: &Group,
    assoc: &[Assoc],
    layout: &Layout,
    normal: &mut Normal,
) {
    let n = normal.n;
    let lo = g.cps.start;
    let lidar = assoc
        .par_chunks(256)
        .fold(
            || Normal::new(n),
            |mut acc, chunk| {
                let mut cache = None;
                for a in chunk {
                    let e = st.spline.eval_pose(a.t, &mut cache);
                    match a.submap {
                        Some(s) => {
                            let (r, j) = factors::anchored_point_plane(
                                &e,
                                a.x,
                                &st.anchors[s],
                                a.normal,
                                a.center,
                                a.sigma,
                            );
                            let (w, cost) = factors::cauchy(r * r, c);
                            let (w, cost) = (w * scale, cost * scale);
                            let jc: [f64; 24] = j[..24].try_into().unwrap();
                            let ja: [f64; 6] = j[24..].try_into().unwrap();
                            acc.add_row_split(
                                r,
                                &jc,
                                6 * (e.first - lo),
                                &ja,
                                layout.col(Key::Anchor(s)),
                                w,
                                cost,
                            );
                        }
                        None => {
                            let (r, j) = factors::point_plane(&e, a.x, a.normal, a.center, a.sigma);
                            let (w, cost) = factors::cauchy(r * r, c);
                            let (w, cost) = (w * scale, cost * scale);
                            acc.add_row_split::<24, 0>(r, &j, 6 * (e.first - lo), &[], 0, w, cost);
                        }
                    }
                }
                acc
            },
        )
        .reduce(|| Normal::new(n), Normal::merge);
    *normal = std::mem::replace(normal, Normal::new(0)).merge(lidar);
}

impl Linearize for Model<'_> {
    fn linearize(&self, f: FactorId) -> Linear {
        match self.factors[f] {
            Factor::Local(k) => self.local(k),
            Factor::Lidar(k) => {
                let g = &self.groups[k];
                let layout = lidar_layout(g);
                let mut normal = Normal::new(layout.n);
                if g.active {
                    if self.lidar {
                        add_lidar(
                            self.p.cauchy,
                            1.,
                            self.st,
                            g,
                            &g.assoc,
                            &layout,
                            &mut normal,
                        );
                    }
                } else if let Some(prior) = &g.collapsed {
                    self.add_prior(prior, &layout, &mut normal);
                }
                Linear { layout, normal }
            }
            Factor::Marginal => {
                let prior = self.marginal.unwrap();
                let layout = Layout::new(prior.blocks.clone());
                let mut normal = Normal::new(layout.n);
                self.add_prior(prior, &layout, &mut normal);
                Linear { layout, normal }
            }
            Factor::Tie(s) => {
                let e = self.st.spline.eval(self.submaps[s].t);
                let (r, ja, jb) = between(&self.st.anchors[s], &(e.rot, e.pos), &(I3, [0.; 3]));
                let jcp = through_spline(&e, &jb);
                let w = self.tie_weights();
                let mut keys = vec![Key::Anchor(s)];
                keys.extend((e.first..e.first + 4).map(Key::Cp));
                let layout = Layout::new(keys);
                let mut normal = Normal::new(layout.n);
                let mut rr = [0.; 6];
                let mut jj = [[0.; MAXC]; 6];
                for row in 0..6 {
                    rr[row] = r[row] * w[row];
                    for c in 0..6 {
                        jj[row][c] = ja[row][c] * w[row];
                    }
                    for c in 0..24 {
                        jj[row][6 + c] = jcp[row][c] * w[row];
                    }
                }
                let cols: Vec<usize> = (0..30).collect();
                let cost = 0.5 * rr.iter().map(|v| v * v).sum::<f64>();
                normal.add(&rr, &jj, &cols, 1., cost);
                Linear { layout, normal }
            }
            Factor::Fixed(s, pose) => {
                let layout = Layout::new(vec![Key::Anchor(s)]);
                let mut normal = Normal::new(6);
                self.add_prior(&fixed_prior(s, pose), &layout, &mut normal);
                Linear { layout, normal }
            }
        }
    }
}

fn fixed_prior(s: usize, pose: Pose) -> Prior {
    let mut j = vec![0.; 36];
    for i in 0..6 {
        j[i * 6 + i] = 1e6;
    }
    Prior {
        blocks: vec![Key::Anchor(s)],
        x0: vec![Value::Pose(pose.0, pose.1)],
        info: SqrtInfo {
            j,
            r0: vec![0.; 6],
            rows: 6,
            n: 6,
        },
    }
}

impl Model<'_> {
    fn tie_weights(&self) -> [f64; 6] {
        let (a, m) = (
            1. / self.p.anchor_sigma_deg.to_radians(),
            1. / self.p.anchor_sigma_m,
        );
        [a, a, a, m, m, m]
    }
    /// IMU, bias walk, jerk and (group 0) the initial prior of group `k`.
    fn local(&self, k: usize) -> Linear {
        let st = self.st;
        let g = &self.groups[k];
        let layout = local_layout(g, k);
        let lo = g.cps.start;
        let spline = &st.spline;
        let end = spline.end_time();
        let mut normal = Normal::new(layout.n);
        let (cb, cg) = (layout.col(Key::Bias(k)), layout.col(Key::Gravity));
        let mut cols = [0usize; MAXC];
        for s in imu_range(self.imu, g.t0, g.t1)
            .iter()
            .filter(|s| s.t <= end)
        {
            let e = spline.eval(s.t);
            let (r, j) = factors::imu(
                &e,
                s.gyro,
                s.accel,
                &st.bias[k],
                &st.gravity_rot,
                self.gravity0,
                self.sigma.0.max(s.hf.0),
                self.sigma.1.max(s.hf.1),
            );
            let c0 = 6 * (e.first - lo);
            for i in 0..24 {
                cols[i] = c0 + i;
            }
            for i in 0..6 {
                cols[24 + i] = cb + i;
            }
            for i in 0..3 {
                cols[30 + i] = cg + i;
            }
            let cost = 0.5 * r.iter().map(|v| v * v).sum::<f64>();
            normal.add(&r, &j, &cols, 1., cost);
        }
        if k > 0 {
            let (r, j) = self.walk(k);
            let ca = layout.col(Key::Bias(k - 1));
            for i in 0..6 {
                cols[i] = ca + i;
                cols[6 + i] = cb + i;
            }
            let cost = 0.5 * r.iter().map(|v| v * v).sum::<f64>();
            normal.add(&r, &j, &cols[..12], 1., cost);
        }
        for c in self.jerk_range(k) {
            let (r, j) = self.jerk(c);
            let c0 = 6 * (c - lo);
            for i in 0..24 {
                cols[i] = c0 + i;
            }
            let cost = 0.5 * r.iter().map(|v| v * v).sum::<f64>();
            normal.add(&r, &j, &cols[..24], 1., cost);
        }
        if k == 0
            && let Some(prior) = self.init_prior
        {
            self.add_prior(prior, &layout, &mut normal);
        }
        Linear { layout, normal }
    }

    /// Robust cost of factor `f` at the model's values (no Jacobians).
    fn cost(&self, f: FactorId) -> f64 {
        match self.factors[f] {
            Factor::Local(k) => self.local_cost(k),
            Factor::Lidar(k) => {
                let g = &self.groups[k];
                if g.active {
                    if !self.lidar {
                        return 0.;
                    }
                    let st = self.st;
                    let c = self.p.cauchy;
                    g.assoc
                        .par_chunks(256)
                        .map(|chunk| {
                            let mut cache = None;
                            chunk
                                .iter()
                                .map(|a| {
                                    let q = local_point_with(st, a, &mut cache);
                                    let res = dot(a.normal, sub(q, a.center)) / a.sigma;
                                    factors::cauchy(res * res, c).1
                                })
                                .sum::<f64>()
                        })
                        .sum::<f64>()
                } else {
                    g.collapsed.as_ref().map_or(0., |p| self.prior_cost(p))
                }
            }
            Factor::Marginal => self.prior_cost(self.marginal.unwrap()),
            Factor::Tie(s) => {
                let pose = self.st.spline.pose(self.submaps[s].t);
                let (r, _, _) = between(&self.st.anchors[s], &pose, &(I3, [0.; 3]));
                let w = self.tie_weights();
                (0..6).map(|i| 0.5 * (r[i] * w[i]).powi(2)).sum()
            }
            Factor::Fixed(s, pose) => self.prior_cost(&fixed_prior(s, pose)),
        }
    }

    fn local_cost(&self, k: usize) -> f64 {
        let st = self.st;
        let g = &self.groups[k];
        let spline = &st.spline;
        let end = spline.end_time();
        let mut cost = 0.;
        for s in imu_range(self.imu, g.t0, g.t1)
            .iter()
            .filter(|s| s.t <= end)
        {
            let (r, _) = factors::imu(
                &spline.eval(s.t),
                s.gyro,
                s.accel,
                &st.bias[k],
                &st.gravity_rot,
                self.gravity0,
                self.sigma.0.max(s.hf.0),
                self.sigma.1.max(s.hf.1),
            );
            cost += 0.5 * r.iter().map(|v| v * v).sum::<f64>();
        }
        if k > 0 {
            cost += 0.5 * self.walk(k).0.iter().map(|v| v * v).sum::<f64>();
        }
        for c in self.jerk_range(k) {
            cost += 0.5 * self.jerk(c).0.iter().map(|v| v * v).sum::<f64>();
        }
        if k == 0
            && let Some(prior) = self.init_prior
        {
            cost += self.prior_cost(prior);
        }
        cost
    }

    /// Whitened bias random walk `k − 1 → k`.
    fn walk(&self, k: usize) -> ([f64; 6], [[f64; MAXC]; 6]) {
        let st = self.st;
        let (a, b) = (&self.groups[k - 1], &self.groups[k]);
        let dt = 0.5 * ((b.t1 - b.t0) + (a.t1 - a.t0));
        let sg = self.noise.gyro_walk * dt.max(1e-3).sqrt();
        let sa = self.noise.accel_walk * dt.max(1e-3).sqrt();
        let mut r = [0.; 6];
        let mut j = [[0.; MAXC]; 6];
        for i in 0..6 {
            let s = if i < 3 { sg } else { sa };
            r[i] = (st.bias[k][i] - st.bias[k - 1][i]) / s;
            j[i][i] = -1. / s;
            j[i][6 + i] = 1. / s;
        }
        (r, j)
    }

    /// Jerk factors of group `k`: control points `c..c+4` with `u_{c+3}` in
    /// the group interval.
    fn jerk_range(&self, k: usize) -> Range<usize> {
        let g = &self.groups[k];
        let spline = &self.st.spline;
        // Knot indices i = c + 3 with u_i ∈ [t0, t1) and c + 4 ≤ len.
        let end = spline.len() - 3;
        let lo = (spline.knots_below(g.t0).max(3) - 3).min(end);
        let hi = (spline.knots_below(g.t1).max(3) - 3).clamp(lo, end);
        lo..hi
    }

    fn jerk(&self, k: usize) -> ([f64; 6], [[f64; MAXC]; 6]) {
        let spline = &self.st.spline;
        // Third differences scale with the local knot spacing cubed.
        let dt3 = ((spline.knot(k + 4) - spline.knot(k + 1)) / 3.).powi(3);
        factors::jerk(
            std::array::from_fn(|i| spline.rot(k + i)),
            std::array::from_fn(|i| spline.pos(k + i)),
            self.p.jerk_rad_s3 * dt3,
            self.p.jerk_m_s3 * dt3,
        )
    }

    /// Prior coordinates `x ⊟ x₀` and, per block, `Jr⁻¹` of its rotation part.
    fn prior_delta(&self, prior: &Prior) -> (Vec<f64>, Vec<M3>) {
        prior_delta(self.st, self.gravity0, prior)
    }

    fn add_prior(&self, prior: &Prior, layout: &Layout, normal: &mut Normal) {
        let (delta, jr) = self.prior_delta(prior);
        let (rows, m) = (prior.info.rows, prior.info.n);
        // Jacobian w.r.t. right perturbations of the blocks.
        let mut jac = prior.info.j.clone();
        let mut base = 0;
        for (b, block) in prior.blocks.iter().enumerate() {
            if !matches!(block, Key::Bias(_)) {
                for row in 0..rows {
                    let at = row * m + base;
                    let v = [jac[at], jac[at + 1], jac[at + 2]];
                    for l in 0..3 {
                        jac[at + l] = (0..3).map(|i| v[i] * jr[b][i][l]).sum();
                    }
                }
            }
            base += block.dim();
        }
        let cols = layout.cols(&prior.blocks);
        let n = normal.n;
        for row in 0..rows {
            let jr_row = &prior.info.j[row * m..(row + 1) * m];
            let r = prior.info.r0[row] + (0..m).map(|i| jr_row[i] * delta[i]).sum::<f64>();
            let jrow = &jac[row * m..(row + 1) * m];
            for a in 0..m {
                normal.g[cols[a]] += jrow[a] * r;
                let ha = &mut normal.h[cols[a] * n..cols[a] * n + n];
                for b in 0..m {
                    ha[cols[b]] += jrow[a] * jrow[b];
                }
            }
            normal.cost += 0.5 * r * r;
        }
    }

    fn prior_cost(&self, prior: &Prior) -> f64 {
        let (delta, _) = self.prior_delta(prior);
        let m = prior.info.n;
        (0..prior.info.rows)
            .map(|row| {
                let j = &prior.info.j[row * m..(row + 1) * m];
                let r = prior.info.r0[row] + (0..m).map(|i| j[i] * delta[i]).sum::<f64>();
                0.5 * r * r
            })
            .sum()
    }
}

/// Prior coordinates `x ⊟ x₀` and, per block, the Jacobian of its rotation
/// chart.
fn prior_delta(st: &State, gravity0: V3, prior: &Prior) -> (Vec<f64>, Vec<M3>) {
    let mut delta = Vec::with_capacity(prior.info.n);
    let mut jr = Vec::new();
    for (block, x0) in prior.blocks.iter().zip(&prior.x0) {
        match (value(st, *block), x0) {
            (Value::Pose(r, p), Value::Pose(r0, p0)) => {
                let d = log(&mtm(r0, &r));
                delta.extend(d);
                delta.extend(sub(p, *p0));
                jr.push(jr_inv(d));
            }
            (Value::Bias(b), Value::Bias(b0)) => {
                delta.extend((0..6).map(|i| b[i] - b0[i]));
                jr.push(I3);
            }
            (Value::Gravity(r), Value::Gravity(r0)) => {
                // Gravity lives on S²: right rotation about gravity0 is a
                // gauge, not a state coordinate. This direction chart has
                // identity tangent Jacobian at the prior anchor and is
                // invariant to that gauge.
                let axis = scale(gravity0, 1. / norm(gravity0));
                let relative = mtm(r0, &r);
                delta.extend(cross(axis, mv(&relative, axis)));
                let axis_cross = skew(axis);
                jr.push(mscale(&mm(&axis_cross, &mm(&relative, &axis_cross)), -1.));
            }
            _ => unreachable!(),
        }
    }
    (delta, jr)
}

/// One return per voxel (the first in time), evenly thinned to `limit`.
fn downsample(points: &[(f64, V3)], voxel: f64, limit: usize) -> Vec<usize> {
    let mut seen = CellSet::default();
    let mut out: Vec<usize> = (0..points.len())
        .filter(|&i| seen.insert(points[i].1.map(|v| (v / voxel).floor() as i64)))
        .collect();
    if out.len() > limit {
        out = (0..limit).map(|i| out[i * out.len() / limit]).collect();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(gravity_rot: M3) -> State {
        State {
            spline: Spline::uniform(0., 0.1, 1, I3, [0.; 3]),
            bias: vec![[0.; 6]],
            gravity_rot,
            anchors: Vec::new(),
        }
    }

    #[test]
    fn gravity_prior_ignores_yaw_and_matches_tilt_retraction() {
        let g0 = [0., 0., -9.81];
        let anchor = exp([0.15, -0.12, 0.]);
        let original = mm(&anchor, &exp([0.08, 0.05, 0.]));
        let prior = Prior {
            blocks: vec![Key::Gravity],
            x0: vec![Value::Gravity(anchor)],
            info: SqrtInfo {
                j: vec![],
                r0: vec![],
                rows: 0,
                n: 3,
            },
        };
        let (delta, jac) = prior_delta(&state(original), g0, &prior);
        assert_eq!(delta[2], 0.);
        // The same gravity direction can have an arbitrary stored yaw.
        let (equivalent, _) = prior_delta(&state(mm(&original, &exp([0., 0., 1.7]))), g0, &prior);
        assert!(
            norm(sub(
                delta.clone().try_into().unwrap(),
                equivalent.try_into().unwrap()
            )) < 1e-12
        );
        for axis in 0..3 {
            let mut d = [0.; 3];
            d[axis] = 1e-6;
            let plus = prior_delta(&state(retract(&original, d)), g0, &prior).0;
            let minus = prior_delta(&state(retract(&original, scale(d, -1.))), g0, &prior).0;
            for row in 0..3 {
                let numeric = (plus[row] - minus[row]) / 2e-6;
                assert!(
                    (numeric - jac[0][row][axis]).abs() < 1e-8,
                    "gravity prior row {row} axis {axis}: {numeric} vs {}",
                    jac[0][row][axis]
                );
            }
        }
    }
}
