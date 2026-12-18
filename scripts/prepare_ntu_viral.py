#!/usr/bin/env python3
"""Convert NTU VIRAL ROS1 bags to MCAP, optionally regularizing the LiDAR clock.

Requires rosbags and mcap (see requirements-datasets.txt). Leica positions are
exported separately for offline evaluation and never used by the estimator.
"""
import argparse
import csv
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path

from mcap.writer import CompressionType, Writer
from rosbags.rosbag1 import Reader

TOPICS = {
    "/imu/imu": "sensor_msgs/msg/Imu",
    "/left/image_raw": "sensor_msgs/msg/Image",
    "/os1_cloud_node1/points": "sensor_msgs/msg/PointCloud2",
    "/leica/pose/relative": "geometry_msgs/msg/PoseStamped",
}


def prepare(bag, destination, regularize_lidar_clock=False):
    destination.mkdir(parents=True, exist_ok=True)
    mcap = destination / f"{bag.stem}.mcap"
    reference = destination / "leica_reference.csv"
    if any(p.exists() for p in [mcap, reference, destination / "conversion.json"]):
        raise FileExistsError("choose a destination without existing conversion outputs")
    counts = Counter()
    first, last, previous = {}, {}, {}
    backwards = Counter()
    lidar_clock = None
    maximum_shift_ns = 0
    with Reader(bag) as reader:
        connections = [c for c in reader.connections if c.topic in TOPICS]
        if {c.topic for c in connections} != set(TOPICS):
            raise ValueError("bag does not contain all four NTU VIRAL sensor/reference topics")
        if any(c.msgtype != TOPICS[c.topic] for c in connections):
            raise ValueError("unexpected sensor message type")
        if regularize_lidar_clock:
            # The dataset authors' utils/restamp.py uses the first/last Ouster
            # header stamps and message count to make a uniform sensor clock.
            stamps = []
            lidar_connections = [c for c in connections if c.topic == "/os1_cloud_node1/points"]
            for _, _, raw in reader.messages(connections=lidar_connections):
                sec, nano = struct.unpack_from("<II", raw, 4)
                stamps.append(sec * 1_000_000_000 + nano)
            if len(stamps) < 2:
                raise ValueError("at least two LiDAR sweeps are needed for clock regularization")
            lidar_clock = (stamps[0], stamps[-1], len(stamps))
        with mcap.open("xb") as output, reference.open("x", newline="") as gt:
            writer = Writer(output, compression=CompressionType.ZSTD)
            writer.start(profile="ros1", library="boopatha NTU VIRAL preparation")
            channels = {}
            for c in connections:
                schema = writer.register_schema(
                    name=c.msgtype.replace("/msg/", "/"),
                    encoding="ros1msg", data=c.msgdef.data.encode(),
                )
                channels[c.id] = writer.register_channel(
                    topic=c.topic, message_encoding="ros1", schema_id=schema,
                )
            csv_writer = csv.writer(gt)
            csv_writer.writerow(["t", "x", "y", "z"])
            for c, log_time, raw in reader.messages(connections=connections):
                sec, nano = struct.unpack_from("<II", raw, 4)
                stamp = sec * 1_000_000_000 + nano
                if lidar_clock is not None and c.topic == "/os1_cloud_node1/points":
                    start, end, count = lidar_clock
                    corrected = start + round(counts[c.topic] * (end - start) / (count - 1))
                    maximum_shift_ns = max(maximum_shift_ns, abs(corrected - stamp))
                    stamp = corrected
                    raw = bytearray(raw)
                    struct.pack_into("<II", raw, 4, *divmod(stamp, 1_000_000_000))
                    log_time = stamp + 1_000_000
                if stamp < previous.get(c.topic, stamp):
                    backwards[c.topic] += 1
                previous[c.topic] = stamp
                first[c.topic] = min(first.get(c.topic, stamp), stamp)
                last[c.topic] = max(last.get(c.topic, stamp), stamp)
                writer.add_message(
                    channel_id=channels[c.id], log_time=log_time,
                    publish_time=stamp, data=bytes(raw), sequence=counts[c.topic],
                )
                counts[c.topic] += 1
                if c.topic == "/leica/pose/relative":
                    frame_length = struct.unpack_from("<I", raw, 12)[0]
                    xyz = struct.unpack_from("<ddd", raw, 16 + frame_length)
                    csv_writer.writerow([f"{sec}.{nano:09d}", *xyz])
            writer.finish()
    with bag.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    report = {
        "dataset": "NTU VIRAL", "sequence": bag.stem,
        "source": "https://ntu-aris.github.io/ntu_viral_dataset/",
        "bag": str(bag), "bag_sha256": digest,
        "mcap": str(mcap), "reference": str(reference),
        "sensor_bytes_and_timestamps_preserved": not regularize_lidar_clock,
        "timestamp_processing": (
            "Ouster headers/log times regularized using the dataset authors' first/last/count method; "
            "per-point times and all other sensor bytes/times preserved"
            if regularize_lidar_clock else
            "none; sensor convention offsets are in the estimator profile"
        ),
        "clock_regularization_source": (
            "https://github.com/ntu-aris/ntu_viral_dataset/blob/7048138da75e00ee602dda361f4943ff51d0d127/utils/restamp.py"
            if regularize_lidar_clock else None
        ),
        "maximum_lidar_header_correction_ms": maximum_shift_ns / 1e6,
        "reference_used_for_estimation": False,
        "topics": {topic: {
            "messages": counts[topic], "first_stamp_ns": first[topic],
            "last_stamp_ns": last[topic], "backward_header_steps": backwards[topic],
        } for topic in TOPICS},
    }
    (destination / "conversion.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--regularize-lidar-clock", action="store_true")
    args = parser.parse_args()
    prepare(args.bag, args.destination, args.regularize_lidar_clock)
