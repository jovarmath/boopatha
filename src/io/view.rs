use crate::Result;
use lie::{UnitQuaternion, se3::pose::SE3, so3::rotation::SO3};
use std::{
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

pub struct View {
    rec: rerun::RecordingStream,
    /// True when a live viewer sink is connected (replay pacing applies);
    /// a file-only recording is not "live".
    live: bool,
}

/// A message for the viewer thread. Visualization must never block the
/// estimator: if a live viewer cannot drain fast enough, snapshots are
/// dropped rather than stalling SLAM.
pub enum ViewMsg {
    Snapshot {
        state: serde_json::Value,
        origin: i64,
        now: i64,
    },
    Final {
        output: std::path::PathBuf,
        origin: i64,
    },
    Finish {
        done: std::sync::mpsc::SyncSender<()>,
    },
}

/// Owns the rerun stream on a dedicated thread with a small bounded queue.
pub struct Viewer {
    tx: std::sync::mpsc::SyncSender<ViewMsg>,
    rec: rerun::RecordingStream,
    live: bool,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Viewer {
    /// True when the recording stream is active (live viewer and/or file
    /// recording); all logging is a no-op when false.
    pub fn enabled(&self) -> bool {
        self.rec.store_info().is_some()
    }
    /// True when a live viewer is connected; only then is replay paced to
    /// source time. A file-only recording processes as fast as possible.
    pub fn live(&self) -> bool {
        self.live
    }
    /// `record`, when given and not headless, is the `.rrd` path the whole
    /// visualization (trajectory, map, submap anchors, loop closures) is
    /// saved to, so the result can be reviewed after the run finishes with
    /// `rerun <path>`.
    pub fn spawn(headless: bool, record: Option<PathBuf>) -> Result<Self> {
        let view = View::open(headless, record)?;
        let rec = view.rec.clone();
        let live = view.live;
        let (tx, rx) = std::sync::mpsc::sync_channel::<ViewMsg>(4);
        let handle = std::thread::spawn(move || {
            while let Ok(msg) = rx.recv() {
                let result = match msg {
                    ViewMsg::Snapshot { state, origin, now } => view.snapshot(&state, origin, now),
                    ViewMsg::Final { output, origin } => view.final_output(&output, origin),
                    ViewMsg::Finish { done } => {
                        view.finish();
                        let _ = done.send(());
                        return;
                    }
                };
                if let Err(error) = result {
                    eprintln!("Viewer message failed: {error}");
                }
            }
        });
        Ok(Self {
            tx,
            rec,
            live,
            handle: Some(handle),
        })
    }
    /// Returns false when the viewer queue is full and the snapshot was dropped.
    pub fn snapshot(&self, state: serde_json::Value, origin: i64, now: i64) -> bool {
        self.tx
            .try_send(ViewMsg::Snapshot { state, origin, now })
            .is_ok()
    }
    pub fn final_output(&self, output: &Path, origin: i64) {
        for _ in 0..100 {
            if self
                .tx
                .try_send(ViewMsg::Final {
                    output: output.to_path_buf(),
                    origin,
                })
                .is_ok()
            {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        eprintln!("Viewer queue is backed up; the final view frame was dropped");
    }
    pub fn finish(mut self) {
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let mut sent = false;
        for _ in 0..100 {
            if self
                .tx
                .try_send(ViewMsg::Finish {
                    done: done_tx.clone(),
                })
                .is_ok()
            {
                sent = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        if sent && done_rx.recv_timeout(Duration::from_secs(20)).is_ok() {
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
            return;
        }
        // The viewer thread is stuck on a sink that stopped draining. Flush
        // and finalize the live stream directly, with a watchdog, so the
        // process can still exit cleanly.
        eprintln!("Viewer did not drain in time; finalizing the live stream directly");
        let rec = self.rec.clone();
        let (flush_tx, flush_rx) = std::sync::mpsc::channel::<()>();
        std::thread::spawn(move || {
            let _ = rec.flush_with_timeout(Duration::from_secs(5));
            rec.finalize_deferred_sinks();
            let _ = flush_tx.send(());
        });
        let _ = flush_rx.recv_timeout(Duration::from_secs(20));
    }
}

impl View {
    /// Non-headless runs always record the visualization to `record` (an
    /// `.rrd` file), so the result stays reviewable after the run;
    /// a live Rerun viewer is additionally connected when a desktop or
    /// `RERUN_URL` is available. Headless disables the stream entirely and
    /// all logging becomes a no-op.
    pub fn open(headless: bool, record: Option<PathBuf>) -> Result<Self> {
        if headless {
            eprintln!("Headless run: no viewer is opened and no recording is saved");
            return Ok(Self::disabled());
        }
        let mut sinks: Vec<Box<dyn rerun::sink::LogSink>> = Vec::new();
        if let Some(path) = &record {
            eprintln!(
                "Recording visualization to {}",
                crate::slam::run::public_path(&path).display()
            );
            sinks.push(Box::new(rerun::sink::FileSink::new(path)?));
        }
        let url = std::env::var("RERUN_URL")
            .ok()
            .filter(|v| !v.is_empty())
            .or_else(|| match spawn_viewer() {
                Ok(url) => url,
                Err(error) => {
                    eprintln!("Live viewer unavailable ({error}); recording only");
                    None
                }
            });
        let live = if let Some(url) = &url {
            eprintln!("Live map view: {url}");
            sinks.push(Box::new(rerun::sink::GrpcSink::new(url.parse()?)));
            true
        } else {
            eprintln!("No desktop and no RERUN_URL; saving the recording only");
            false
        };
        if sinks.is_empty() {
            eprintln!("No viewer and no recording target; continuing without visualization");
            return Ok(Self::disabled());
        }
        let rec = rerun::RecordingStreamBuilder::new("boopatha-slam")
            .batcher_config(rerun::log::ChunkBatcherConfig::LOW_LATENCY)
            .set_sinks(sinks)?;
        rec.set_log_time_enabled(false);
        rec.set_duration_secs("time", 0.);
        blueprint_layout(&rec, [0.; 3], 20., true)?;
        rec.log_static("world", &rerun::ViewCoordinates::RIGHT_HAND_Z_UP())?;
        Ok(Self { rec, live })
    }

    fn disabled() -> Self {
        Self {
            rec: rerun::RecordingStream::disabled(),
            live: false,
        }
    }

    pub fn snapshot(&self, state: &serde_json::Value, origin: i64, now: i64) -> Result<()> {
        self.rec
            .set_duration_secs("time", (now - origin) as f64 * 1e-9);
        if let Some(p) = state["pose"].as_array() {
            if p.len() != 8 {
                return Err("invalid SLAM pose shape".into());
            }
            let values = p[1..]
                .iter()
                .map(|v| v.as_f64().ok_or("invalid SLAM pose number"))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            if values.iter().any(|v| !v.is_finite()) {
                return Err("non-finite SLAM pose".into());
            }
            let body = SE3::from_parts(
                SO3(
                    UnitQuaternion::new([values[6], values[3], values[4], values[5]])
                        .to_rotation_matrix(),
                ),
                [values[0], values[1], values[2]],
            );
            self.pose("world/body", body)?;
        }
        if state["clear_map"] == true {
            self.rec.log("world/map", &rerun::Clear::flat())?;
        }
        if let Some(points) = state.get("map") {
            let colors = state
                .get("map_colors")
                .map(|c| serde_json::from_value(c.clone()))
                .transpose()?;
            self.map(serde_json::from_value(points.clone())?, colors)?;
        }
        if let Some(scan) = state.get("scan") {
            let points: Vec<[f32; 3]> = serde_json::from_value(scan.clone())?;
            if !points.is_empty() && points.iter().flatten().all(|v| v.is_finite()) {
                self.rec.log(
                    "world/scan",
                    &rerun::Points3D::new(points)
                        .with_colors([[255, 255, 255]])
                        .with_radii([rerun::Radius::new_ui_points(2.0)]),
                )?;
            }
        }
        if let Some(submaps) = state.get("submaps") {
            let points: Vec<[f32; 3]> = serde_json::from_value(submaps.clone())?;
            if !points.is_empty() && points.iter().flatten().all(|v| v.is_finite()) {
                self.rec.log(
                    "world/submaps",
                    &rerun::Points3D::new(points)
                        .with_colors([[255, 176, 32]])
                        .with_radii([rerun::Radius::new_ui_points(3.0)]),
                )?;
            }
        }
        if let Some(path) = state.get("trajectory") {
            let path: Vec<[f32; 3]> = serde_json::from_value(path.clone())?;
            if !path.is_empty() {
                self.rec.log(
                    "world/trajectory",
                    &rerun::LineStrips3D::new([path])
                        .with_colors([[80, 255, 150]])
                        .with_radii([rerun::Radius::new_ui_points(2.5)]),
                )?;
            }
        }
        self.loops(state)?;
        for name in [
            "correspondences",
            "point_rmse_m",
            "submaps",
            "tracked_submaps",
            "loop_closures",
        ] {
            if let Some(value) = state[name].as_f64() {
                self.rec
                    .log(format!("tracking/{name}"), &rerun::Scalars::single(value))?;
            }
        }
        self.rec.flush_async()?;
        Ok(())
    }

    /// Loop closures as segments between the two submap anchors.
    fn loops(&self, state: &serde_json::Value) -> Result<()> {
        let Some(loops) = state.get("loops") else {
            return Ok(());
        };
        let segments: Vec<[[f32; 3]; 2]> = serde_json::from_value(loops.clone())?;
        if segments.is_empty() {
            return Ok(());
        }
        if segments.iter().flatten().flatten().any(|v| !v.is_finite()) {
            return Err("non-finite loop closure".into());
        }
        self.rec.log(
            "world/loops",
            &rerun::LineStrips3D::new(segments.iter().map(|s| s.to_vec()))
                .with_colors([[255, 60, 60]])
                .with_radii([rerun::Radius::new_ui_points(2.0)]),
        )?;
        Ok(())
    }

    fn pose(&self, entity: &str, pose: SE3) -> Result<()> {
        let q = *UnitQuaternion::from(pose.rot).as_array();
        self.rec.log(
            entity,
            &rerun::Transform3D::from_translation_rotation(
                pose.trans.map(|v| v as f32),
                rerun::Quaternion::from_wxyz(q.map(|v| v as f32)),
            ),
        )?;
        Ok(())
    }

    fn map(&self, points: Vec<[f32; 3]>, colors: Option<Vec<[u8; 3]>>) -> Result<()> {
        if points.iter().flatten().any(|v| !v.is_finite()) {
            return Err("non-finite map preview".into());
        }
        if points.is_empty() {
            return Ok(());
        }
        // Color by height over the map's own range with a jet-style ramp:
        // dark blue low, through green and yellow, to dark red high.
        let colors = match colors {
            Some(colors) if colors.len() == points.len() => colors,
            _ => {
                let (lo, hi) = z_range(&points);
                points
                    .iter()
                    .map(|p| height_color(p[2] as f64, lo, hi))
                    .collect()
            }
        };
        self.rec.log(
            "world/map",
            &rerun::Points3D::new(points)
                .with_colors(colors)
                .with_radii([rerun::Radius::new_scene_units(0.035)]),
        )?;
        Ok(())
    }

    pub fn final_output(&self, output: &Path, origin: i64) -> Result<()> {
        if self.rec.store_info().is_none() {
            return Ok(());
        }
        let trajectory = load_trajectory(&output.join("trajectory.tum"))?;
        let last = trajectory.last().ok_or("empty trajectory")?;
        self.rec
            .set_duration_secs("time", (last[0] - origin as f64 * 1e-9).max(0.));
        let path = trajectory
            .iter()
            .map(|p| [p[1] as f32, p[2] as f32, p[3] as f32])
            .collect::<Vec<_>>();
        self.rec.log(
            "world/trajectory",
            &rerun::LineStrips3D::new([path.clone()])
                .with_colors([[80, 255, 150]])
                .with_radii([rerun::Radius::new_ui_points(2.5)]),
        )?;
        let (points, colors) = load_map(&output.join("map.ply"))?;
        let lo: [f32; 3] = std::array::from_fn(|i| {
            points
                .iter()
                .chain(&path)
                .map(|p| p[i])
                .fold(f32::INFINITY, f32::min)
        });
        let hi: [f32; 3] = std::array::from_fn(|i| {
            points
                .iter()
                .chain(&path)
                .map(|p| p[i])
                .fold(f32::NEG_INFINITY, f32::max)
        });
        self.map(points, colors)?;
        let body = SE3::from_parts(
            SO3(UnitQuaternion::new([last[7], last[4], last[5], last[6]]).to_rotation_matrix()),
            [last[1], last[2], last[3]],
        );
        self.pose("world/body", body)?;
        // Loop closures at the final anchors.
        if let Ok(text) = fs::read_to_string(output.join("loops.json")) {
            let loops: serde_json::Value = serde_json::from_str(&text)?;
            self.loops(&serde_json::json!({ "loops": loops["segments"] }))?;
        }
        blueprint_layout(
            &self.rec,
            std::array::from_fn(|i| (lo[i] + hi[i]) * 0.5),
            (0..3)
                .map(|i| (hi[i] - lo[i]).powi(2))
                .sum::<f32>()
                .sqrt()
                .max(12.),
            false,
        )?;
        Ok(())
    }

    pub fn finish(&self) {
        if let Err(error) = self.rec.flush_with_timeout(Duration::from_secs(5)) {
            eprintln!("Viewer flush: {error}");
        }
        self.rec.finalize_deferred_sinks();
    }
}

fn spawn_viewer() -> Result<Option<String>> {
    if std::env::var_os("DISPLAY").is_none() && std::env::var_os("WAYLAND_DISPLAY").is_none() {
        return Ok(None);
    }
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0))?;
    let port = listener.local_addr()?.port();
    drop(listener);
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let options = rerun::SpawnOptions {
        port,
        wait_for_bind: false,
        detach_process: true,
        hide_welcome_screen: true,
        memory_limit: "1GiB".into(),
        server_memory_limit: "256MiB".into(),
        executable_path: Some(root.join(".tools/rerun").to_string_lossy().into_owned()),
        extra_args: vec!["--bind".into(), "127.0.0.1".into()],
        ..Default::default()
    };
    // The SDK detaches the window from the replay's process group. Its
    // debug-mode bind assertion is avoided by checking readiness here.
    let info = rerun::spawn(&options)?;
    let started = Instant::now();
    while started.elapsed() < Duration::from_secs(10) {
        if std::net::TcpStream::connect_timeout(
            &format!("127.0.0.1:{}", info.port).parse()?,
            Duration::from_millis(50),
        )
        .is_ok()
        {
            return Ok(Some(format!("rerun+http://127.0.0.1:{}/proxy", info.port)));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Err("Rerun did not become ready within ten seconds".into())
}

fn load_trajectory(path: &Path) -> Result<Vec<[f64; 8]>> {
    let mut points = Vec::new();
    for line in fs::read_to_string(path)?
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
    {
        let row = line
            .split_whitespace()
            .map(str::parse::<f64>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let row: [f64; 8] = row.try_into().map_err(|_| "invalid corrected pose row")?;
        if row.iter().any(|v| !v.is_finite())
            || points.last().is_some_and(|p: &[f64; 8]| p[0] >= row[0])
            || (row[4..].iter().map(|v| v * v).sum::<f64>() - 1.).abs() > 1e-3
        {
            return Err("invalid corrected trajectory".into());
        }
        points.push(row);
    }
    if points.len() < 3 {
        return Err("too few corrected poses".into());
    }
    Ok(points)
}

/// Height range of a point cloud, used to normalize the colormap. Uses the
/// 1st–99th percentile of z so a few outlier returns cannot compress the
/// ramp; falls back to the full range when the percentile band collapses.
pub(crate) fn z_range(points: &[[f32; 3]]) -> (f64, f64) {
    let mut zs: Vec<f64> = points
        .iter()
        .map(|p| p[2] as f64)
        .filter(|z| z.is_finite())
        .collect();
    if zs.is_empty() {
        return (0., 1.);
    }
    zs.sort_by(|a, b| a.total_cmp(b));
    let pick = |quantile: f64| {
        let position = (quantile * (zs.len() - 1) as f64).clamp(0., (zs.len() - 1) as f64);
        let lower = position.floor() as usize;
        let upper = position.ceil() as usize;
        zs[lower] + (zs[upper] - zs[lower]) * (position - lower as f64)
    };
    let (lo, hi) = (pick(0.01), pick(0.99));
    if hi > lo {
        (lo, hi)
    } else if zs.len() > 1 && zs[zs.len() - 1] > zs[0] {
        (zs[0], zs[zs.len() - 1])
    } else {
        (zs[0], zs[0] + 1.)
    }
}

/// Jet-style height ramp: dark blue low, cyan, green, yellow, dark red high.
pub(crate) fn height_color(z: f64, min: f64, max: f64) -> [u8; 3] {
    let t = if max > min {
        ((z - min) / (max - min)).clamp(0., 1.)
    } else {
        0.5
    };
    let channel = |c: f64| ((1.5 - (4. * t - c).abs()).clamp(0., 1.) * 255.) as u8;
    [channel(3.), channel(2.), channel(1.)]
}

/// A loaded map cloud: positions plus optional per-point RGB colors.
type LoadedMap = (Vec<[f32; 3]>, Option<Vec<[u8; 3]>>);

/// Reads a binary little-endian PLY vertex cloud with float x/y/z and
/// optional uchar red/green/blue, returning positions and colors.
pub(crate) fn load_map(path: &Path) -> Result<LoadedMap> {
    let data = fs::read(path)?;
    let marker = b"end_header\n";
    let start = data
        .windows(marker.len())
        .position(|v| v == marker)
        .ok_or("invalid map PLY")?
        + marker.len();
    let header = std::str::from_utf8(&data[..start])?;
    if !header
        .lines()
        .any(|line| line == "format binary_little_endian 1.0")
    {
        return Err("unsupported map PLY encoding".into());
    }
    let count: usize = header
        .lines()
        .find_map(|l| l.strip_prefix("element vertex "))
        .ok_or("missing map point count")?
        .parse()?;
    let mut stride = 0usize;
    let mut xyz = [None; 3];
    let mut rgb = [None; 3];
    for line in header.lines() {
        let Some(rest) = line.strip_prefix("property ") else {
            continue;
        };
        let mut fields = rest.split_whitespace();
        let (ty, name) = (fields.next(), fields.next());
        let size = match ty {
            Some("float") | Some("float32") => 4,
            Some("uchar") | Some("uint8") => 1,
            _ => return Err("unsupported map PLY property type".into()),
        };
        match (ty, name) {
            (Some("float"), Some("x")) => xyz[0] = Some(stride),
            (Some("float"), Some("y")) => xyz[1] = Some(stride),
            (Some("float"), Some("z")) => xyz[2] = Some(stride),
            (Some("uchar"), Some("red")) => rgb[0] = Some(stride),
            (Some("uchar"), Some("green")) => rgb[1] = Some(stride),
            (Some("uchar"), Some("blue")) => rgb[2] = Some(stride),
            _ => {}
        }
        stride += size;
    }
    if xyz.iter().any(Option::is_none) {
        return Err("map PLY is missing float x/y/z".into());
    }
    let has_rgb = rgb.iter().all(|o| o.is_some());
    if rgb.iter().any(|o| o.is_some()) && !has_rgb {
        return Err("map PLY has partial color channels".into());
    }
    if count.checked_mul(stride) != Some(data.len() - start) || count < 100 {
        return Err("invalid map PLY point data".into());
    }
    let n = count.min(2_000_000);
    let mut points = Vec::with_capacity(n);
    let mut colors = has_rgb.then(|| Vec::with_capacity(n));
    for i in 0..n {
        let at = start + i * count / n * stride;
        let point = std::array::from_fn(|j| {
            let o = xyz[j].unwrap();
            f32::from_le_bytes(data[at + o..at + o + 4].try_into().unwrap())
        });
        if has_rgb {
            colors
                .as_mut()
                .unwrap()
                .push(std::array::from_fn(|j| data[at + rgb[j].unwrap()]));
        }
        points.push(point);
    }
    if points.iter().flatten().any(|v| !v.is_finite()) {
        return Err("non-finite map".into());
    }
    Ok((points, colors))
}

fn blueprint_layout(
    rec: &rerun::RecordingStream,
    center: [f32; 3],
    span: f32,
    live: bool,
) -> Result<()> {
    use re_sdk_types::blueprint::{
        archetypes::{
            ContainerBlueprint, EyeControls3D, TimePanelBlueprint, ViewBlueprint, ViewContents,
            ViewportBlueprint,
        },
        components::{
            AutoLayout, AutoViews, ContainerKind, IncludedContent, PanelState, PlayState,
            QueryExpression, RootContainer, ViewClass,
        },
    };
    use rerun::external::re_log_types::BlueprintActivationCommand;
    let application_id = rec
        .store_info()
        .ok_or("recording stream is disabled")?
        .application_id()
        .clone();
    let (bp, storage) = rerun::RecordingStreamBuilder::new(application_id)
        .blueprint()
        .memory()?;
    bp.set_time_sequence("blueprint", 0);
    let views = [
        (
            "view/22222222-2222-2222-2222-222222222222",
            "3D",
            "/world",
            "LiDAR–inertial SLAM · metres",
            "+ /world/**",
        ),
        (
            "view/44444444-4444-4444-4444-444444444444",
            "2D",
            "/tracking",
            "Tracking",
            "+ /tracking/**",
        ),
    ];
    for &(id, class, origin, name, query) in &views {
        bp.log(
            id,
            &ViewBlueprint::new(ViewClass::from(class))
                .with_space_origin(origin)
                .with_display_name(name),
        )?;
        bp.log(
            format!("{id}/ViewContents"),
            &ViewContents::new([QueryExpression::from(query)]),
        )?;
    }
    let mut eye = EyeControls3D::new()
        .with_kind(rerun::blueprint::components::Eye3DKind::Orbital)
        .with_position([
            center[0] - 0.65 * span,
            center[1] - 0.9 * span,
            center[2] + 0.7 * span,
        ])
        .with_look_target(center);
    if live {
        eye = eye.with_tracking_entity("/world/body");
    }
    bp.log(
        "view/22222222-2222-2222-2222-222222222222/EyeControls3D",
        &eye,
    )?;
    bp.log(
        "container/11111111-1111-1111-1111-111111111111",
        &ContainerBlueprint::new(ContainerKind::Horizontal)
            .with_contents(views.iter().map(|v| IncludedContent::from(v.0)))
            .with_col_shares(vec![0.8_f32, 0.2]),
    )?;
    bp.log(
        "viewport",
        &ViewportBlueprint::new()
            .with_root_container(RootContainer::from([0x11; 16]))
            .with_auto_layout(AutoLayout::from(false))
            .with_auto_views(AutoViews::from(false)),
    )?;
    bp.log(
        "time_panel",
        &TimePanelBlueprint::new()
            .with_state(PanelState::Collapsed)
            .with_timeline("time")
            .with_play_state(PlayState::Following),
    )?;
    let messages = storage.take();
    let id = messages
        .first()
        .ok_or("empty blueprint")?
        .store_id()
        .clone();
    rec.send_blueprint(
        messages,
        BlueprintActivationCommand {
            blueprint_id: id,
            make_active: true,
            make_default: true,
        },
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "reviews an existing corrected map and trajectory in a live Rerun viewer"]
    fn saved_map_review() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let source = std::env::var_os("BOOPATHA_EVALUATION_OUTPUT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| root.join("output/rust_direct_full_route/checkpoints/0120"));
        let view = View::open(false, None).unwrap();
        let path = load_trajectory(&source.join("trajectory.tum")).unwrap();
        view.final_output(&source, (path[0][0] * 1e9).round() as i64)
            .unwrap();
        view.finish();
        println!("Live map review of {}", source.display());
    }
    #[test]
    fn height_ramp_spans_blue_to_red_over_the_maps_own_range() {
        assert_eq!(height_color(0., 0., 10.), [0, 0, 127]);
        assert_eq!(height_color(10., 0., 10.), [127, 0, 0]);
        let mid = height_color(5., 0., 10.);
        assert!(mid[1] > 200 && mid[0] < 200 && mid[2] < 200, "{mid:?}");
        // A flat cloud stays mid-ramp instead of saturating.
        assert_eq!(height_color(3., 3., 3.), height_color(5., 0., 10.));
        let points = [[0., 0., -1.], [1., 0., 2.], [2., 0., 5.]];
        let (lo, hi) = z_range(&points);
        assert!(lo >= -1. && hi <= 5. && hi > lo, "({lo}, {hi})");
        // Returns outside the 1–99 percentile band do not stretch the ramp.
        let mut many: Vec<[f32; 3]> = (0..100).map(|i| [i as f32, 0., i as f32 * 0.1]).collect();
        many.push([0., 0., 1000.]);
        let (lo, hi) = z_range(&many);
        assert!(lo >= 0. && hi < 20., "({lo}, {hi})");
        // A flat cloud still gets a usable range.
        let flat = vec![[0., 0., 3.]; 50];
        let (lo, hi) = z_range(&flat);
        assert!(hi > lo && lo == 3.);
    }
    #[test]
    fn load_map_reads_colored_and_legacy_plain_binary_ply() {
        let dir = std::env::temp_dir().join(format!("boopatha-ply-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mut colored = Vec::new();
        colored.extend_from_slice(
            b"ply\nformat binary_little_endian 1.0\nelement vertex 100\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n",
        );
        for i in 0..100u32 {
            for v in [i as f32, 0., 1.] {
                colored.extend_from_slice(&v.to_le_bytes());
            }
            colored.extend_from_slice(&[i as u8, 255 - i as u8, 7]);
        }
        let path = dir.join("colored.ply");
        fs::write(&path, &colored).unwrap();
        let (points, colors) = load_map(&path).unwrap();
        assert_eq!(points.len(), 100);
        assert_eq!(points[42], [42., 0., 1.]);
        let colors = colors.expect("colored PLY must load colors");
        assert_eq!(colors[42], [42, 213, 7]);
        let mut plain = Vec::new();
        plain.extend_from_slice(
            b"ply\nformat binary_little_endian 1.0\nelement vertex 100\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
        );
        for i in 0..100u32 {
            for v in [i as f32, 2., 3.] {
                plain.extend_from_slice(&v.to_le_bytes());
            }
        }
        let path = dir.join("plain.ply");
        fs::write(&path, &plain).unwrap();
        let (points, colors) = load_map(&path).unwrap();
        assert_eq!(points.len(), 100);
        assert!(colors.is_none());
        fs::remove_dir_all(&dir).unwrap();
    }
    #[test]
    fn file_sink_writes_a_valid_rrd_recording() {
        let dir = std::env::temp_dir().join(format!("boopatha-rrd-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("visual_output.rrd");
        let rec = rerun::RecordingStreamBuilder::new("rrd-test")
            .set_sinks(vec![Box::new(rerun::sink::FileSink::new(&path).unwrap())
                as Box<dyn rerun::sink::LogSink>])
            .unwrap();
        assert!(
            rec.store_info().is_some(),
            "a file sink activates the stream"
        );
        rec.set_duration_secs("time", 1.0);
        rec.log("world/test", &rerun::Scalars::single(42.0))
            .unwrap();
        rec.flush_with_timeout(Duration::from_secs(5)).unwrap();
        rec.finalize_deferred_sinks();
        drop(rec);
        // The writer thread finishes the footer when the sink is dropped.
        let mut header = Vec::new();
        for _ in 0..100 {
            if let Ok(data) = fs::read(&path)
                && data.len() > 8
            {
                header = data[..4].to_vec();
                if header == b"RRF2" {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert_eq!(header, b"RRF2", "the recording must be a valid .rrd file");
        fs::remove_dir_all(&dir).unwrap();
    }
    #[test]
    fn snapshot_logs_loop_closures_and_tracking_scalars() {
        use rerun::log::{Chunk, LogMsg};
        let (rec, storage) = rerun::RecordingStreamBuilder::new("loop-snapshot-test")
            .memory()
            .unwrap();
        let view = View { rec, live: false };
        let state = serde_json::json!({
            "pose": [1.0, 0., 0., 0., 0., 0., 0., 1.],
            "loops": [[[0., 0., 0.], [1., 0., 0.]], [[2., 0., 0.], [3., 1., 0.]]],
            "submaps": [[0., 0., 0.], [5., 0., 0.]],
            "loop_closures": 2,
            "trajectory": [[0., 0., 0.], [1., 0., 0.]]
        });
        view.snapshot(&state, 0, 1_000_000_000).unwrap();
        view.rec.flush_blocking().unwrap();
        let (mut loop_rows, mut scalar_rows) = (0, 0);
        for message in storage.take() {
            let LogMsg::ArrowMsg(_, arrow) = message else {
                continue;
            };
            let chunk = Chunk::from_arrow_msg(&arrow).unwrap();
            let path = chunk.entity_path().to_string();
            let path = path.trim_start_matches('/');
            if path == "world/loops" {
                loop_rows += chunk.num_rows();
            } else if path.starts_with("tracking/") {
                scalar_rows += chunk.num_rows();
            }
        }
        // One LineStrips3D batch with both loops, one scalar.
        assert_eq!(loop_rows, 1);
        assert_eq!(scalar_rows, 1);
    }
    #[test]
    fn map_updates_replace_one_timed_entity_instead_of_adding_layers() {
        use rerun::log::{Chunk, LogMsg};
        let (rec, storage) = rerun::RecordingStreamBuilder::new("map-replacement-test")
            .memory()
            .unwrap();
        let view = View { rec, live: false };
        for i in 0..2 {
            view.snapshot(&serde_json::json!({"pose":null,"map":[[i as f32,2.,3.]],"trajectory":[[0.,0.,0.],[1.,0.,0.]]}),0,i*1_000_000_000).unwrap();
        }
        view.rec.flush_blocking().unwrap();
        let mut rows = 0;
        for message in storage.take() {
            let LogMsg::ArrowMsg(_, arrow) = message else {
                continue;
            };
            let chunk = Chunk::from_arrow_msg(&arrow).unwrap();
            if chunk.entity_path().to_string().trim_start_matches('/') == "world/map" {
                assert!(!chunk.is_static());
                assert!(chunk.timelines().keys().any(|t| t.as_str() == "time"));
                rows += chunk.num_rows();
            }
        }
        assert_eq!(rows, 2);
    }
}
