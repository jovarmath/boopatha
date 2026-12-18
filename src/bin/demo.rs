//! Generate a small, reproducible ROS1 MCAP for offline smoke tests.
#[path = "../slam/m3.rs"]
mod m3;
#[path = "../slam/room.rs"]
mod room;
use m3::*;
use mcap::records::MessageHeader;
use room::*;
use std::{
    fs::{self, File},
    io::{Cursor, Write},
};
fn header(t: u64) -> Vec<u8> {
    [0, (t / 1_000_000_000) as u32, (t % 1_000_000_000) as u32, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args_os()
        .nth(1)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/demo"));
    fs::create_dir_all(&dir)?;
    let label = dir
        .strip_prefix(env!("CARGO_MANIFEST_DIR"))
        .unwrap_or_else(|_| std::path::Path::new("the selected directory"));
    let mut w = mcap::WriteOptions::new()
        .profile("ros1")
        .create(Cursor::new(Vec::new()))?;
    let mut reference = Vec::new();
    writeln!(reference, "t,x,y,z")?;
    let mut channels = [0; 2];
    for (i, (topic, kind)) in [
        ("/imu", "sensor_msgs/Imu"),
        ("/points", "sensor_msgs/PointCloud2"),
    ]
    .into_iter()
    .enumerate()
    {
        let schema = w.add_schema(kind, "ros1msg", &[])?;
        channels[i] = w.add_channel(schema, topic, "ros1", &Default::default())?;
    }
    for tick in 0..=3200u32 {
        let ns = ORIGIN_NS as u64 + u64::from(tick) * 2_500_000;
        let t = tick as f64 / 400.;
        let (r, p) = truth(t);
        let (gyro, acc) = derivatives(t);
        let mut imu = header(ns);
        let mut values = [0.; 37];
        values[3] = 1.;
        values[13..16].copy_from_slice(&gyro);
        values[25..28].copy_from_slice(&mtv(&r, sub(acc, [0., 0., -9.81])));
        imu.extend(values.into_iter().flat_map(f64::to_le_bytes));
        w.write_to_known_channel(
            &MessageHeader {
                channel_id: channels[0],
                sequence: tick,
                log_time: ns,
                publish_time: ns,
            },
            &imu,
        )?;
        if tick % 40 != 0 {
            continue;
        }
        writeln!(
            reference,
            "{}.{:09},{},{},{}",
            ns / 1_000_000_000,
            ns % 1_000_000_000,
            p[0],
            p[1],
            p[2]
        )?;
        if tick == 3200 {
            break;
        }
        let mut scan = header(ns);
        let count = 360u32 * 16;
        scan.extend([1, count, 4].into_iter().flat_map(u32::to_le_bytes));
        for (i, name) in b"xyzt".iter().enumerate() {
            scan.extend(1u32.to_le_bytes());
            scan.push(*name);
            scan.extend((i as u32 * 4).to_le_bytes());
            scan.push(if i == 3 { 6 } else { 7 });
            scan.extend(1u32.to_le_bytes());
        }
        scan.push(0);
        scan.extend(
            [16, count * 16, count * 16]
                .into_iter()
                .flat_map(u32::to_le_bytes),
        );
        for az in 0..360 {
            let f = az as f64 / 360.;
            let a = f * std::f64::consts::TAU;
            let (r, p) = truth(t + 0.1 * f);
            for ring in 0..16 {
                let el = (-15. + 2. * ring as f64).to_radians();
                let d = [el.cos() * a.cos(), el.cos() * a.sin(), el.sin()];
                let point = scale(d, raycast(p, mv(&r, d)).ok_or("ray missed room")?);
                scan.extend(point.into_iter().flat_map(|x| (x as f32).to_le_bytes()));
                scan.extend(((f * 1e8) as u32).to_le_bytes());
            }
        }
        scan.push(1);
        w.write_to_known_channel(
            &MessageHeader {
                channel_id: channels[1],
                sequence: tick / 40,
                log_time: ns,
                publish_time: ns,
            },
            &scan,
        )?;
    }
    w.finish()?;
    let recording = w.into_inner().into_inner();
    let bag = dir.join("room.mcap");
    let csv = dir.join("truth.csv");
    if bag.try_exists()? || csv.try_exists()? {
        let matches = bag.is_file()
            && csv.is_file()
            && fs::metadata(&csv)?.len() == reference.len() as u64
            && fs::read(&csv)? == reference
            && fs::metadata(&bag)?.len() == recording.len() as u64
            && same_recording(&fs::read(&bag)?, &recording);
        if !matches {
            return Err(format!("Incomplete or different demo in {}. Move the existing room.mcap and/or truth.csv aside and rerun. No files were changed.", label.display()).into());
        }
        println!(
            "Reusing existing room.mcap and truth.csv in {}",
            label.display()
        );
        return Ok(());
    }
    File::create_new(bag)?.write_all(&recording)?;
    File::create_new(csv)?.write_all(&reference)?;
    println!("Generated room.mcap and truth.csv in {}", label.display());
    Ok(())
}

// MCAP summary records may be written in a different order between runs.
fn same_recording(actual: &[u8], expected: &[u8]) -> bool {
    if !matches!(mcap::Summary::read(actual), Ok(Some(_))) {
        return false;
    }
    let (Ok(mut actual), Ok(mut expected)) = (
        mcap::MessageStream::new(actual),
        mcap::MessageStream::new(expected),
    ) else {
        return false;
    };
    loop {
        match (actual.next(), expected.next()) {
            (None, None) => return true,
            (Some(Ok(a)), Some(Ok(b))) if a == b => (),
            _ => return false,
        }
    }
}
