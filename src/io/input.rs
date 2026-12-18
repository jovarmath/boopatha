//! Streaming ROS1/ROS2 MCAP decoding of the SLAM sensors: IMU and LiDAR.
use super::config::Config;
use crate::Result;
use std::{collections::BTreeMap, fs::File, path::Path};

#[derive(Clone)]
pub struct Imu {
    pub stamp: i64,
    pub gyro: [f64; 3],
    pub accel: [f64; 3],
}
#[derive(Clone)]
pub struct Point {
    pub xyz: [f32; 3],
    /// Decoded for completeness; registration is purely geometric.
    #[allow(dead_code)]
    pub intensity: f32,
    pub offset_ns: u32,
}
#[derive(Clone)]
pub struct Scan {
    pub start: i64,
    pub end: i64,
    pub points: Vec<Point>,
}
const EMPTY_SCAN: &str = "LiDAR scan contains no valid returns";

#[derive(Clone)]
pub enum Measurement {
    Imu(Imu),
    Lidar(Scan),
}
impl Measurement {
    pub fn available_at(&self) -> i64 {
        match self {
            Self::Imu(m) => m.stamp,
            Self::Lidar(s) => s.end,
        }
    }
}

/// Bounded reordering handles scan-end offsets and ordinary bag arrival jitter.
/// Only the selected topics are decoded; unrelated streams cannot enter estimation.
pub fn visit(
    path: &Path,
    config: &Config,
    mut consume: impl FnMut(Measurement) -> Result<bool>,
) -> Result<()> {
    let file = File::open(path)?;
    let mapped = unsafe { memmap2::Mmap::map(&file)? };
    if let Some(summary) = mcap::Summary::read(&mapped)? {
        for topic in [&config.imu.topic, &config.lidar.topic] {
            if !summary.channels.values().any(|c| c.topic == *topic) {
                return Err(format!("required sensor topic is missing: {topic}").into());
            }
        }
    }
    let mut pending = BTreeMap::new();
    let mut latest = i64::MIN;
    let mut sequence = 0u64;
    let mut delivered = i64::MIN;
    let mut seen = [0usize; 2];
    let mut empty_scans = 0usize;
    for message in mcap::MessageStream::new(&mapped)? {
        let message = message?;
        let topic = &message.channel.topic;
        let kind = if topic == &config.imu.topic {
            0
        } else if topic == &config.lidar.topic {
            1
        } else {
            continue;
        };
        let schema = message
            .channel
            .schema
            .as_ref()
            .ok_or("selected sensor has no ROS schema")?;
        let measurement = match decode(
            kind,
            &schema.name,
            &message.channel.message_encoding,
            &message.data,
            message.log_time,
            config,
        ) {
            Ok(m) => m,
            // A scan whose returns are all out of range or excluded carries
            // nothing to register; the next scan covers its interval.
            Err(e) if e.to_string() == EMPTY_SCAN => {
                empty_scans += 1;
                continue;
            }
            Err(e) => return Err(e),
        };
        seen[kind] += 1;
        let stamp = measurement.available_at();
        latest = latest.max(stamp);
        pending.insert((stamp, sequence), measurement);
        sequence += 1;
        while pending
            .first_key_value()
            .is_some_and(|(key, _)| key.0 <= latest.saturating_sub(250_000_000))
        {
            let ((stamp, _), measurement) = pending.pop_first().unwrap();
            if stamp < delivered {
                return Err("sensor arrivals exceed the 250 ms reorder buffer".into());
            }
            delivered = stamp;
            if !consume(measurement)? {
                return Ok(());
            }
        }
    }
    for ((stamp, _), measurement) in pending {
        if stamp < delivered {
            return Err("sensor timestamps are not ordered".into());
        }
        delivered = stamp;
        if !consume(measurement)? {
            return Ok(());
        }
    }
    if seen.contains(&0) {
        return Err("recording must contain IMU and LiDAR messages".into());
    }
    if empty_scans > 0 {
        eprintln!("Skipped {empty_scans} LiDAR scans without valid returns");
    }
    Ok(())
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    origin: usize,
    cdr: bool,
    le: bool,
}
impl<'a> Reader<'a> {
    fn new(data: &'a [u8], encoding: &str) -> Result<Self> {
        match encoding {
            "ros1" => Ok(Self {
                data,
                pos: 0,
                origin: 0,
                cdr: false,
                le: true,
            }),
            "cdr" if data.len() >= 4 && data[0] == 0 && data[1] <= 1 => Ok(Self {
                data,
                pos: 4,
                origin: 4,
                cdr: true,
                le: data[1] == 1,
            }),
            _ => Err("unsupported ROS encoding; expected ros1 or plain CDR".into()),
        }
    }
    fn take(&mut self, count: usize, alignment: usize) -> Result<&'a [u8]> {
        if self.cdr {
            let relative = self.pos - self.origin;
            self.pos = self.origin + relative.div_ceil(alignment) * alignment;
        }
        let end = self.pos.checked_add(count).ok_or("ROS size overflow")?;
        let bytes = self
            .data
            .get(self.pos..end)
            .ok_or("truncated ROS sensor message")?;
        self.pos = end;
        Ok(bytes)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1, 1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4, 4)?.try_into()?;
        Ok(if self.le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    }
    fn f64(&mut self) -> Result<f64> {
        let b = self.take(8, 8)?.try_into()?;
        Ok(if self.le {
            f64::from_le_bytes(b)
        } else {
            f64::from_be_bytes(b)
        })
    }
    fn numbers<const N: usize>(&mut self) -> Result<[f64; N]> {
        let mut values = [0.; N];
        for v in &mut values {
            *v = self.f64()?;
        }
        Ok(values)
    }
    fn string(&mut self) -> Result<&'a str> {
        let count = self.u32()? as usize;
        let cdr = self.cdr;
        let bytes = self.take(count, 1)?;
        let bytes = if cdr {
            bytes
                .strip_suffix(&[0])
                .ok_or("CDR string lacks terminator")?
        } else {
            bytes
        };
        Ok(std::str::from_utf8(bytes)?)
    }
    fn header(&mut self, fallback: u64) -> Result<i64> {
        if !self.cdr {
            self.u32()?;
        }
        let sec = self.u32()?;
        let nanos = self.u32()?;
        if nanos >= 1_000_000_000 {
            return Err("invalid ROS nanosecond timestamp".into());
        }
        self.string()?;
        if sec == 0 && nanos == 0 {
            return Ok(i64::try_from(fallback)?);
        }
        let sec = if self.cdr {
            i64::from(sec as i32)
        } else {
            i64::from(sec)
        };
        Ok(sec * 1_000_000_000 + i64::from(nanos))
    }
}

fn decode(
    kind: usize,
    schema: &str,
    encoding: &str,
    data: &[u8],
    log_ns: u64,
    config: &Config,
) -> Result<Measurement> {
    let expected = ["/Imu", "/PointCloud2"][kind];
    if !schema.ends_with(expected) {
        return Err(format!("expected {expected}, found {schema}").into());
    }
    let mut r = Reader::new(data, encoding)?;
    let stamp = r.header(log_ns)?;
    match kind {
        0 => {
            r.numbers::<4>()?;
            r.numbers::<9>()?;
            let gyro = r.numbers::<3>()?;
            let gyro_cov = r.numbers::<9>()?;
            let accel = r.numbers::<3>()?;
            let accel_cov = r.numbers::<9>()?;
            if gyro_cov[0] == -1.
                || accel_cov[0] == -1.
                || gyro.iter().chain(accel.iter()).any(|v| !v.is_finite())
            {
                return Err(
                    "IMU acceleration and angular velocity must be present and finite".into(),
                );
            }
            Ok(Measurement::Imu(Imu { stamp, gyro, accel }))
        }
        1 => {
            let mut scan = decode_scan(r, stamp, config)?;
            let offset = (config.lidar.time_offset_s * 1e9).round() as i64;
            scan.start = scan
                .start
                .checked_add(offset)
                .ok_or("LiDAR clock overflow")?;
            scan.end = scan.end.checked_add(offset).ok_or("LiDAR clock overflow")?;
            Ok(Measurement::Lidar(scan))
        }
        _ => unreachable!(),
    }
}

struct Field {
    name: String,
    offset: usize,
    datatype: u8,
}
fn number(bytes: &[u8], field: &Field, le: bool) -> Option<f64> {
    let b = bytes.get(field.offset..)?;
    Some(match field.datatype {
        2 => f64::from(*b.first()?),
        4 => {
            let b = b.get(..2)?.try_into().ok()?;
            f64::from(if le {
                u16::from_le_bytes(b)
            } else {
                u16::from_be_bytes(b)
            })
        }
        5 => {
            let b = b.get(..4)?.try_into().ok()?;
            f64::from(if le {
                i32::from_le_bytes(b)
            } else {
                i32::from_be_bytes(b)
            })
        }
        6 => {
            let b = b.get(..4)?.try_into().ok()?;
            f64::from(if le {
                u32::from_le_bytes(b)
            } else {
                u32::from_be_bytes(b)
            })
        }
        7 => {
            let b = b.get(..4)?.try_into().ok()?;
            f64::from(if le {
                f32::from_le_bytes(b)
            } else {
                f32::from_be_bytes(b)
            })
        }
        8 => {
            let b = b.get(..8)?.try_into().ok()?;
            if le {
                f64::from_le_bytes(b)
            } else {
                f64::from_be_bytes(b)
            }
        }
        _ => return None,
    })
}
fn point_stamp(point: &[u8], time: &Field, le: bool, header: i64) -> Option<i64> {
    let v = number(point, time, le)?;
    let nanos = if matches!(time.datatype, 5 | 6) {
        v
    } else {
        v * 1e9
    };
    if !nanos.is_finite() || nanos < i64::MIN as f64 || nanos >= i64::MAX as f64 {
        return None;
    }
    let ns = nanos.round() as i64;
    if time.name == "timestamp" && matches!(time.datatype, 7 | 8) {
        Some(ns)
    } else {
        header.checked_add(ns)
    }
}
fn decode_scan(mut r: Reader<'_>, stamp: i64, config: &Config) -> Result<Scan> {
    let height = r.u32()? as usize;
    let width = r.u32()? as usize;
    let count = r.u32()? as usize;
    if count > 128 {
        return Err("too many PointCloud2 fields".into());
    }
    let mut fields = Vec::new();
    for _ in 0..count {
        let name = r.string()?.to_owned();
        let offset = r.u32()? as usize;
        let datatype = r.u8()?;
        if r.u32()? != 1 {
            return Err("PointCloud2 fields must be scalar".into());
        }
        fields.push(Field {
            name,
            offset,
            datatype,
        });
    }
    let le = r.u8()? == 0;
    let point_step = r.u32()? as usize;
    let mut row_step = r.u32()? as usize;
    let bytes = r.u32()? as usize;
    // This recording's unorganized Velodyne messages leave row_step zero.
    // Recover only the unambiguous tightly packed single-row case.
    if height == 1 && row_step == 0 && width.checked_mul(point_step) == Some(bytes) {
        row_step = bytes;
    }
    if point_step == 0
        || width.checked_mul(height).is_none_or(|n| n > 2_000_000)
        || width.checked_mul(point_step).is_none_or(|n| n > row_step)
        || height.checked_mul(row_step).is_none_or(|n| n != bytes)
    {
        return Err(format!("invalid PointCloud2 dimensions or strides: height={height}, width={width}, point_step={point_step}, row_step={row_step}, payload={bytes}").into());
    }
    let data = r.take(bytes, 1)?;
    r.u8()?;
    let field = |name: &str| {
        fields
            .iter()
            .find(|f| f.name == name)
            .ok_or_else(|| format!("LiDAR field {name} is missing"))
    };
    let x = field("x")?;
    let y = field("y")?;
    let z = field("z")?;
    let intensity = fields.iter().find(|f| f.name == "intensity");
    let time = ["offset_time", "timestamp", "time", "t"]
        .iter()
        .find_map(|name| fields.iter().find(|f| f.name == *name))
        .ok_or("LiDAR per-point timing is required for motion compensation")?;
    let mut raw = Vec::new();
    let mut start = stamp;
    let mut end = stamp;
    for row in 0..height {
        for column in 0..width {
            let at = row * row_step + column * point_step;
            let p = &data[at..at + point_step];
            let xyz = [number(p, x, le), number(p, y, le), number(p, z, le)];
            let [Some(px), Some(py), Some(pz)] = xyz else {
                return Err("truncated XYZ field".into());
            };
            let range2 = px * px + py * py + pz * pz;
            if !range2.is_finite()
                || range2 < config.lidar.min_range_m.powi(2)
                || range2 > config.lidar.max_range_m.powi(2)
            {
                continue;
            }
            // Self-exclusion box around the LiDAR origin (the person carrying
            // the instrument): drop returns inside it before they can enter
            // registration or the map. An axis with extent 0 is unconstrained
            // (e.g. [0.5, 0.5, 0] is a vertical column); all zeros disables.
            let ex = &config.lidar.exclusion_box_m;
            let inside = ex.iter().any(|v| *v > 0.)
                && ex
                    .iter()
                    .zip([px, py, pz])
                    .all(|(e, p)| *e <= 0. || p.abs() <= *e);
            if inside {
                continue;
            }
            let ns = point_stamp(p, time, le, stamp).ok_or("invalid LiDAR point time")?;
            if ns.abs_diff(stamp) > 1_000_000_000 {
                return Err("LiDAR point clock differs from header by more than one second".into());
            }
            start = start.min(ns);
            end = end.max(ns);
            let value = intensity.and_then(|f| number(p, f, le)).unwrap_or(1.);
            raw.push((
                ns,
                [px as f32, py as f32, pz as f32],
                if value.is_finite() { value as f32 } else { 1. },
            ));
        }
    }
    if raw.is_empty() {
        return Err(EMPTY_SCAN.into());
    }
    raw.sort_by_key(|p| p.0);
    let points = raw
        .into_iter()
        .map(|(ns, xyz, intensity)| Point {
            xyz,
            intensity,
            offset_ns: (ns - start) as u32,
        })
        .collect();
    Ok(Scan { start, end, points })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "inspects recorded IMU attitude availability and covariance without estimating a trajectory"]
    fn recorded_imu_attitude_diagnostics() -> Result<()> {
        use std::io::Write;
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let config = Config::load(&root.join("config/lvi_sam_handheld.json"))?;
        let destination = std::path::PathBuf::from(
            std::env::var_os("BOOPATHA_ATTITUDE_CSV").ok_or("set BOOPATHA_ATTITUDE_CSV")?,
        );
        assert!(!destination.exists());
        let mut output = std::io::BufWriter::new(File::create(destination)?);
        writeln!(
            output,
            "timestamp,qx,qy,qz,qw,cov_x,cov_y,cov_z,gx,gy,gz,ax,ay,az"
        )?;
        let file = File::open(root.join(&config.bag))?;
        let mapped = unsafe { memmap2::Mmap::map(&file)? };
        let mut next = i64::MIN;
        let mut valid = 0;
        let mut total = 0;
        for message in mcap::MessageStream::new(&mapped)? {
            let message = message?;
            if message.channel.topic != config.imu.topic {
                continue;
            }
            let mut r = Reader::new(&message.data, &message.channel.message_encoding)?;
            let stamp = r.header(message.log_time)?;
            let q = r.numbers::<4>()?;
            let covariance = r.numbers::<9>()?;
            let gyro = r.numbers::<3>()?;
            r.numbers::<9>()?;
            let accel = r.numbers::<3>()?;
            total += 1;
            valid += usize::from(
                covariance[0] != -1. && (q.iter().map(|v| v * v).sum::<f64>() - 1.).abs() < 0.01,
            );
            if stamp < next {
                continue;
            }
            next = stamp + 100_000_000;
            write!(output, "{:.9}", stamp as f64 * 1e-9)?;
            for v in q
                .into_iter()
                .chain([covariance[0], covariance[4], covariance[8]])
                .chain(gyro)
                .chain(accel)
            {
                write!(output, ",{v:.12}")?;
            }
            writeln!(output)?;
        }
        output.flush()?;
        println!("Recorded IMU attitude: {valid}/{total} valid quaternions");
        Ok(())
    }
    fn string(bytes: &mut Vec<u8>, s: &str) {
        bytes.extend_from_slice(&(s.len() as u32).to_le_bytes());
        bytes.extend_from_slice(s.as_bytes());
    }
    fn header() -> Vec<u8> {
        let mut bytes = Vec::new();
        for value in [0u32, 100, 10] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        string(&mut bytes, "lidar");
        bytes
    }
    fn cloud(big: bool, time: &str) -> Vec<u8> {
        let mut b = header();
        for v in [2u32, 1, 5] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for (i, name) in ["x", "y", "z", "intensity", time].iter().enumerate() {
            string(&mut b, name);
            b.extend_from_slice(&(i as u32 * 4).to_le_bytes());
            b.push(7);
            b.extend_from_slice(&1u32.to_le_bytes());
        }
        b.push(u8::from(big));
        for v in [20u32, 24, 48] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for point in [[1f32, 2., 3., 4., -0.05], [2., 3., 4., 5., 0.]] {
            for value in point {
                b.extend_from_slice(&if big {
                    value.to_be_bytes()
                } else {
                    value.to_le_bytes()
                });
            }
            b.extend_from_slice(&[0; 4]);
        }
        b.push(1);
        b
    }
    #[test]
    fn scan_end_offsets_row_padding_and_point_endianness_are_preserved() {
        let cfg: Config =
            serde_json::from_str(include_str!("../../config/lvi_sam_handheld.json")).unwrap();
        for big in [false, true] {
            let data = cloud(big, "time");
            let Measurement::Lidar(scan) =
                decode(1, "sensor_msgs/PointCloud2", "ros1", &data, 0, &cfg).unwrap()
            else {
                panic!()
            };
            assert_eq!(scan.points.len(), 2);
            assert_eq!(scan.points[0].xyz, [1., 2., 3.]);
            assert_eq!(scan.points[1].xyz, [2., 3., 4.]);
            assert!(scan.start.abs_diff(99_950_000_010) < 3);
            assert_eq!(scan.end, 100_000_000_010);
            assert_eq!(scan.points[0].offset_ns, 0);
            assert!(scan.points[1].offset_ns.abs_diff(50_000_000) < 3);
        }
    }
    #[test]
    fn exclusion_box_drops_only_returns_around_the_lidar_origin() {
        let mut cfg: Config =
            serde_json::from_str(include_str!("../../config/lvi_sam_handheld.json")).unwrap();
        let data = cloud(false, "time"); // points (1,2,3) and (2,3,4)
        // Disabled by default: both returns survive.
        assert_eq!(cfg.lidar.exclusion_box_m, [0.; 3]);
        let Measurement::Lidar(scan) =
            decode(1, "sensor_msgs/PointCloud2", "ros1", &data, 0, &cfg).unwrap()
        else {
            panic!()
        };
        assert_eq!(scan.points.len(), 2);
        // Box covering (1,2,3) but not (2,3,4): only the far point survives.
        cfg.lidar.exclusion_box_m = [1.5, 2.5, 3.5];
        let Measurement::Lidar(scan) =
            decode(1, "sensor_msgs/PointCloud2", "ros1", &data, 0, &cfg).unwrap()
        else {
            panic!()
        };
        assert_eq!(scan.points.len(), 1);
        assert_eq!(scan.points[0].xyz, [2., 3., 4.]);
        // A zero extent leaves that axis unconstrained: [1.5, 2.5, 0] is a
        // vertical column, so (1,2,3) is still excluded despite z = 3.
        cfg.lidar.exclusion_box_m = [1.5, 2.5, 0.];
        let Measurement::Lidar(scan) =
            decode(1, "sensor_msgs/PointCloud2", "ros1", &data, 0, &cfg).unwrap()
        else {
            panic!()
        };
        assert_eq!(scan.points.len(), 1);
        // z extent 2.9 does not cover z = 3: both survive again.
        cfg.lidar.exclusion_box_m = [1.5, 2.5, 2.9];
        let Measurement::Lidar(scan) =
            decode(1, "sensor_msgs/PointCloud2", "ros1", &data, 0, &cfg).unwrap()
        else {
            panic!()
        };
        assert_eq!(scan.points.len(), 2);
    }
    #[test]
    fn malformed_or_untimed_scans_are_rejected() {
        let cfg: Config =
            serde_json::from_str(include_str!("../../config/lvi_sam_handheld.json")).unwrap();
        assert!(
            decode(
                1,
                "sensor_msgs/PointCloud2",
                "ros1",
                &cloud(false, "unused"),
                0,
                &cfg
            )
            .is_err()
        );
        let b = cloud(false, "time");
        assert!(
            decode(
                1,
                "sensor_msgs/PointCloud2",
                "ros1",
                &b[..b.len() - 10],
                0,
                &cfg
            )
            .is_err()
        );
    }
    #[test]
    fn unorganized_velodyne_zero_row_stride_is_unambiguous() {
        let cfg: Config =
            serde_json::from_str(include_str!("../../config/lvi_sam_handheld.json")).unwrap();
        let mut bytes = cloud(false, "time");
        let dimensions = header().len();
        bytes[dimensions..dimensions + 4].copy_from_slice(&1u32.to_le_bytes());
        bytes[dimensions + 4..dimensions + 8].copy_from_slice(&2u32.to_le_bytes());
        let payload = bytes.len() - 49;
        bytes[payload - 8..payload - 4].copy_from_slice(&0u32.to_le_bytes());
        bytes[payload - 4..payload].copy_from_slice(&40u32.to_le_bytes());
        let first = bytes[payload..payload + 20].to_vec();
        let second = bytes[payload + 24..payload + 44].to_vec();
        bytes.truncate(payload);
        bytes.extend(first);
        bytes.extend(second);
        bytes.push(1);
        let Measurement::Lidar(scan) =
            decode(1, "sensor_msgs/PointCloud2", "ros1", &bytes, 0, &cfg).unwrap()
        else {
            panic!()
        };
        assert_eq!(scan.points.len(), 2);
        assert_eq!(scan.points[1].xyz, [2., 3., 4.]);
    }
    /// Synthetic `sensor_msgs/NavSatFix`: header, status 2, service 1,
    /// lat 48.7357, lon 7.0997, alt 70.5, diagonal covariance, type 2.
    #[test]
    fn ros1_and_ros2_clock_headers_agree() {
        let raw = header();
        assert_eq!(
            Reader::new(&raw, "ros1").unwrap().header(0).unwrap(),
            100_000_000_010
        );
        for little in [false, true] {
            let mut b = vec![0, u8::from(little), 0, 0];
            for v in [100u32, 10, 2] {
                b.extend_from_slice(&if little {
                    v.to_le_bytes()
                } else {
                    v.to_be_bytes()
                });
            }
            b.extend_from_slice(b"x\0");
            assert_eq!(
                Reader::new(&b, "cdr").unwrap().header(0).unwrap(),
                100_000_000_010
            );
        }
    }
    #[test]
    #[ignore = "prints acquisition metadata from the real recording"]
    fn recording_sensor_frame_audit() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let file = File::open(root.join("data/lvi_sam/handheld.mcap")).unwrap();
        let mapped = unsafe { memmap2::Mmap::map(&file).unwrap() };
        let mut start = None;
        let mut next = std::collections::HashMap::new();
        for message in mcap::MessageStream::new(&mapped).unwrap() {
            let message = message.unwrap();
            let origin = *start.get_or_insert(message.log_time);
            if message.log_time - origin > 5_000_000_000 {
                break;
            }
            let topic = &message.channel.topic;
            if topic == "/imu_correct" || topic == "/imu_raw" {
                let mut r = Reader::new(&message.data, &message.channel.message_encoding).unwrap();
                let stamp = r.header(message.log_time).unwrap();
                let target = next.entry(topic.clone()).or_insert(0_i64);
                if stamp < *target {
                    continue;
                }
                *target = stamp + 900_000_000;
                let q = r.numbers::<4>().unwrap();
                r.numbers::<9>().unwrap();
                let gyro = r.numbers::<3>().unwrap();
                r.numbers::<9>().unwrap();
                let accel = r.numbers::<3>().unwrap();
                println!(
                    "{topic} {} q={q:?} gyro={gyro:?} accel={accel:?}",
                    stamp as f64 * 1e-9
                );
            }
        }
    }
}
