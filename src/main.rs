//! LiDAR–inertial SLAM: one incremental smoother over a continuous-time
//! trajectory, IMU biases, gravity and anchored submaps, with loop closure.
mod io;
mod slam;
use clap::Parser;
use std::{
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
static STOP: AtomicBool = AtomicBool::new(false);

#[derive(Parser, Debug)]
#[command(version, about = "Rust LiDAR + IMU SLAM")]
struct Args {
    /// Sensor profile JSON; defaults to config/demo.json.
    #[arg(long)]
    profile: Option<PathBuf>,
    /// Override the recording in the profile.
    #[arg(long)]
    bag: Option<PathBuf>,
    /// A fresh output directory; omitted creates a unique directory under slam-output/.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Zero processes the complete recording.
    #[arg(long, default_value_t = 0.0)]
    max_duration_s: f64,
    #[arg(long, default_value_t = 1.0)]
    replay_speed: f64,
    /// Run without opening a viewer and without saving any visualization.
    #[arg(long)]
    headless: bool,
    /// Disable loop detection while keeping the same local tracking window.
    #[arg(long)]
    no_loops: bool,
    /// Offline reference (CSV t,x,y,z or .traj) for accuracy evaluation;
    /// never used for estimation.
    #[arg(long)]
    reference: Option<PathBuf>,
    /// Alignment prefix of the forward-accuracy evaluation (default: one
    /// third of the run).
    #[arg(long)]
    reference_prefix_s: Option<f64>,
}

impl Args {
    pub fn profile_path(&self) -> PathBuf {
        self.profile
            .clone()
            .unwrap_or_else(|| PathBuf::from("config/demo.json"))
    }
}

#[cfg(feature = "heap-profiling")]
#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

fn main() {
    #[cfg(feature = "heap-profiling")]
    let _heap = dhat::Profiler::new_heap();
    let args = Args::parse();
    if let Err(error) = ctrlc::set_handler(|| STOP.store(true, Ordering::SeqCst)) {
        eprintln!("Cannot install stop handler: {error}");
        std::process::exit(1);
    }
    #[cfg(feature = "profiling")]
    let profiler = std::env::var_os("SLAM_PPROF").map(|out| {
        let guard = pprof::ProfilerGuardBuilder::default()
            .frequency(250)
            .build()
            .expect("profiler");
        (guard, out)
    });
    let result = slam::run::run(args);
    #[cfg(feature = "profiling")]
    if let Some((guard, out)) = profiler
        && let Ok(report) = guard.report().build()
    {
        // Folded stacks, one line per distinct stack: `a;b;c count`.
        let mut lines: Vec<String> = report
            .data
            .iter()
            .map(|(frames, count)| {
                let stack: Vec<String> = frames
                    .frames
                    .iter()
                    .rev()
                    .map(|f| f.first().map_or("?".into(), |s| s.name()))
                    .collect();
                format!("{} {count}", stack.join(";"))
            })
            .collect();
        lines.sort();
        let _ = std::fs::write(out, lines.join("\n"));
    }
    if let Err(error) = result {
        eprintln!("SLAM failed: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn default_is_live_slam_on_demo() {
        let args = Args::try_parse_from(["boopatha"]).unwrap();
        assert!(!args.headless);
        assert_eq!(args.profile_path(), PathBuf::from("config/demo.json"));
        for removed in ["--inference", "--train-drl", "lic", "--mode"] {
            assert!(Args::try_parse_from(["boopatha", removed]).is_err());
        }
    }
}
