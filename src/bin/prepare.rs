//! Convert the LiDAR and IMU channels of indexed ROS1 v2 bags to MCAP.
//! No imagery or ground truth is included in the estimator input.
use clap::Parser;
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::PathBuf,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const LIMIT: usize = 256 * 1024 * 1024;
#[derive(Parser)]
struct Args {
    bag: PathBuf,
    /// New directory for sensors.mcap and optional leica_reference.csv.
    destination: PathBuf,
    #[arg(long)]
    profile: PathBuf,
    /// Extract NTU Leica positions separately and regularize Ouster timestamps.
    #[arg(long)]
    ntu: bool,
}
fn number(b: &[u8]) -> Result<u32> {
    Ok(u32::from_le_bytes(b.try_into()?))
}
fn time(b: &[u8]) -> Result<u64> {
    let sec = number(b.get(..4).ok_or("short time")?)?;
    let ns = number(&b[4..])?;
    if ns >= 1_000_000_000 {
        return Err("invalid nanoseconds".into());
    }
    Ok(u64::from(sec) * 1_000_000_000 + u64::from(ns))
}
fn block<'a>(b: &mut &'a [u8]) -> Result<&'a [u8]> {
    let n = number(b.get(..4).ok_or("short length")?)? as usize;
    let (data, rest) = b[4..].split_at_checked(n).ok_or("truncated block")?;
    *b = rest;
    Ok(data)
}
fn field<'a>(mut b: &'a [u8], name: &str) -> Result<&'a [u8]> {
    while !b.is_empty() {
        if let Some(value) = block(&mut b)?
            .strip_prefix(name.as_bytes())
            .and_then(|v| v.strip_prefix(b"="))
        {
            return Ok(value);
        }
    }
    Err(format!("missing ROS field {name}").into())
}
fn read_block(r: &mut impl Read) -> Result<Vec<u8>> {
    let mut size = [0; 4];
    r.read_exact(&mut size)?;
    let n = number(&size)? as usize;
    if n > LIMIT {
        return Err("ROS block exceeds 256 MiB".into());
    }
    let mut v = vec![0; n];
    r.read_exact(&mut v)?;
    Ok(v)
}
struct Bag {
    file: BufReader<File>,
    index: u64,
    channels: HashMap<u32, (usize, u16)>,
}
impl Bag {
    fn visit(
        &mut self,
        mut callback: impl FnMut(usize, u16, u64, u64, &[u8]) -> Result<()>,
    ) -> Result<()> {
        self.file.seek(SeekFrom::Start(13))?;
        while self.file.stream_position()? < self.index {
            let h = read_block(&mut self.file)?;
            let raw = read_block(&mut self.file)?;
            if field(&h, "op")? != [5] {
                continue;
            }
            let size = number(field(&h, "size")?)? as usize;
            if size > LIMIT {
                return Err("decompressed chunk too large".into());
            }
            let chunk = match field(&h, "compression")? {
                b"none" => raw,
                b"lz4" => {
                    let mut data = Vec::with_capacity(size);
                    lz4_flex::frame::FrameDecoder::new(raw.as_slice())
                        .take(size as u64 + 1)
                        .read_to_end(&mut data)?;
                    data
                }
                _ => return Err("only uncompressed and LZ4 bags are supported".into()),
            };
            if chunk.len() != size {
                return Err("bad chunk length".into());
            }
            let mut records = chunk.as_slice();
            while !records.is_empty() {
                let h = block(&mut records)?;
                let msg = block(&mut records)?;
                if field(h, "op")? != [2] {
                    continue;
                }
                if let Some(&(kind, id)) = self.channels.get(&number(field(h, "conn")?)?) {
                    callback(
                        kind,
                        id,
                        time(field(h, "time")?)?,
                        time(msg.get(4..12).ok_or("short ROS header")?)?,
                        msg,
                    )?;
                }
            }
        }
        Ok(())
    }
}
fn main() -> Result<()> {
    let a = Args::parse();
    let config: serde_json::Value = serde_json::from_slice(&fs::read(a.profile)?)?;
    let topics = [
        config["imu"]["topic"].as_str().ok_or("missing imu topic")?,
        config["lidar"]["topic"]
            .as_str()
            .ok_or("missing lidar topic")?,
        "/leica/pose/relative",
    ];
    let mut file = BufReader::new(File::open(a.bag)?);
    let mut magic = [0; 13];
    file.read_exact(&mut magic)?;
    if &magic != b"#ROSBAG V2.0\n" {
        return Err("expected ROS bag v2".into());
    }
    let header = read_block(&mut file)?;
    let index = u64::from_le_bytes(field(&header, "index_pos")?.try_into()?);
    if index == 0 || index >= file.get_ref().metadata()?.len() {
        return Err("missing bag index".into());
    }
    file.seek(SeekFrom::Start(index))?;
    fs::create_dir(&a.destination)?;
    let mut writer = mcap::WriteOptions::new()
        .profile("ros1")
        .create(BufWriter::new(File::create_new(
            a.destination.join("sensors.mcap"),
        )?))?;
    let mut channels = HashMap::new();
    for _ in 0..number(field(&header, "conn_count")?)? {
        let h = read_block(&mut file)?;
        let data = read_block(&mut file)?;
        let topic = std::str::from_utf8(field(&h, "topic")?)?;
        let Some(k) = topics.iter().position(|&s| s == topic) else {
            continue;
        };
        if k == 2 && !a.ntu {
            continue;
        }
        let typ = std::str::from_utf8(field(&data, "type")?)?;
        if typ
            != [
                "sensor_msgs/Imu",
                "sensor_msgs/PointCloud2",
                "geometry_msgs/PoseStamped",
            ][k]
        {
            return Err(format!("unexpected type {typ} on {topic}").into());
        }
        let id = if k == 2 {
            0
        } else {
            let schema = writer.add_schema(typ, "ros1msg", field(&data, "message_definition")?)?;
            writer.add_channel(schema, topic, "ros1", &Default::default())?
        };
        channels.insert(number(field(&h, "conn")?)?, (k, id));
    }
    let mut bag = Bag {
        file,
        index,
        channels,
    };
    let mut clock = (0, 0, 0u64);
    let mut reference = None;
    if a.ntu {
        bag.visit(|k, _, _, t, _| {
            if k == 1 {
                if clock.2 == 0 {
                    clock.0 = t;
                }
                clock.1 = t;
                clock.2 += 1;
            }
            Ok(())
        })?;
        if clock.2 < 2 || clock.1 <= clock.0 {
            return Err("invalid Ouster clock".into());
        }
        let mut csv = BufWriter::new(File::create_new(a.destination.join("leica_reference.csv"))?);
        writeln!(csv, "t,x,y,z")?;
        reference = Some(csv);
    }
    let mut counts = [0u32; 3];
    bag.visit(|k, id, mut log, mut stamp, msg| {
        let seq = counts[k];
        counts[k] += 1;
        if k == 2 {
            let mut pose = msg.get(12..).ok_or("short pose")?;
            block(&mut pose)?;
            let csv = reference.as_mut().ok_or("missing CSV")?;
            write!(
                csv,
                "{}.{:09}",
                stamp / 1_000_000_000,
                stamp % 1_000_000_000
            )?;
            for v in pose.get(..24).ok_or("short position")?.as_chunks::<8>().0 {
                write!(csv, ",{}", f64::from_le_bytes(*v))?;
            }
            writeln!(csv)?;
            return Ok(());
        }
        let mut corrected;
        let payload = if k == 1 && a.ntu {
            stamp = clock.0
                + ((seq as f64 * (clock.1 - clock.0) as f64) / (clock.2 - 1) as f64)
                    .round_ties_even() as u64;
            log = stamp + 1_000_000;
            corrected = msg.to_vec();
            corrected[4..8].copy_from_slice(&((stamp / 1_000_000_000) as u32).to_le_bytes());
            corrected[8..12].copy_from_slice(&((stamp % 1_000_000_000) as u32).to_le_bytes());
            &corrected[..]
        } else {
            msg
        };
        writer.write_to_known_channel(
            &mcap::records::MessageHeader {
                channel_id: id,
                sequence: seq,
                log_time: log,
                publish_time: stamp,
            },
            payload,
        )?;
        Ok(())
    })?;
    if counts[..if a.ntu { 3 } else { 2 }].contains(&0) {
        return Err(format!("missing selected data: {counts:?}").into());
    }
    writer.finish()?;
    writer.into_inner().flush()?;
    if let Some(mut f) = reference {
        f.flush()?
    }
    println!(
        "IMU {}, LiDAR {}, reference {}",
        counts[0], counts[1], counts[2]
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_truncated_records() {
        assert!(block(&mut &b"\x05\0\0\0abc"[..]).is_err());
        assert!(time(&[0; 7]).is_err());
        assert_eq!(field(b"\x04\0\0\0op=\x05", "op").unwrap(), [5]);
    }
}
