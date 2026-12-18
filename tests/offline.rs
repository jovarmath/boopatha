use std::{fs, process::Command};

#[test]
fn generated_room_maps_and_scores_without_downloads() {
    let dir = std::env::temp_dir().join(format!(
        "boopatha-demo-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let run = dir.join("result");
    let reference = dir.join("truth.csv");
    assert!(
        Command::new(env!("CARGO_BIN_EXE_demo"))
            .arg(&dir)
            .env_remove("SIM_STILL")
            .status()
            .unwrap()
            .success()
    );
    let regenerate = || {
        Command::new(env!("CARGO_BIN_EXE_demo"))
            .arg(&dir)
            .env_remove("SIM_STILL")
            .output()
            .unwrap()
    };
    let repeated = regenerate();
    assert!(repeated.status.success(), "{:?}", repeated.stderr);
    assert!(String::from_utf8_lossy(&repeated.stdout).contains("Reusing"));
    let replay = || {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_boopatha"));
        cmd.args([
            "--headless",
            "--no-loops",
            "--profile",
            "config/demo.json",
            "--bag",
        ])
        .arg(dir.join("room.mcap"))
        .arg("--reference")
        .arg(&reference);
        cmd
    };
    assert!(
        replay()
            .arg("--output")
            .arg(&run)
            .status()
            .unwrap()
            .success()
    );
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(run.join("run_manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["recording"], "room.mcap");
    let summary: serde_json::Value =
        serde_json::from_slice(&fs::read(run.join("slam_summary.json")).unwrap()).unwrap();
    assert_eq!(summary["loops_enabled"], false);
    assert_eq!(summary["loop_attempts"], 0);
    assert!(summary["map_points"].as_u64().unwrap() > 1000);
    assert!(summary["push_sweep_ms"]["p99"].is_number());
    let score = Command::new(env!("CARGO_BIN_EXE_score"))
        .arg(&run)
        .arg("--reference")
        .arg(&reference)
        .args(["--prefix-s", "3"])
        .output()
        .unwrap();
    assert!(score.status.success(), "{:?}", score.stderr);
    let report: serde_json::Value = serde_json::from_slice(&score.stdout).unwrap();
    assert!(report["common_reference_samples"].as_u64().unwrap() > 60);
    assert!(
        report["runs"][run.to_str().unwrap()]["full_ate"]["rmse_m"]
            .as_f64()
            .unwrap()
            < 0.03
    );
    assert!(
        !replay()
            .arg("--output")
            .arg(&run)
            .status()
            .unwrap()
            .success()
    );
    let short = replay()
        .args(["--max-duration-s", "0.01", "--output"])
        .arg(dir.join("short"))
        .output()
        .unwrap();
    assert!(!short.status.success());
    assert!(String::from_utf8_lossy(&short.stderr).contains("no usable sweeps"));
    fs::write(&reference, "keep this").unwrap();
    assert!(!regenerate().status.success());
    fs::remove_file(dir.join("room.mcap")).unwrap();
    assert!(!regenerate().status.success());
    assert!(!dir.join("room.mcap").exists());
    assert_eq!(fs::read_to_string(reference).unwrap(), "keep this");
    fs::remove_dir_all(dir).unwrap();
}
