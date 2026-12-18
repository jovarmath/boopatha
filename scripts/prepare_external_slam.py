#!/usr/bin/env python3
"""Prepare Hilti 2022 and Newer College 2021 camera/IMU/LiDAR recordings.

Only the selected fisheye image stream is transformed. Raw IMU and PointCloud2
messages, their header stamps, and bag log times are preserved. No reference
trajectory is accepted by this converter or written into the sensor MCAP.
"""
import argparse
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from mcap.writer import CompressionType, Writer
from rosbags.rosbag1 import Reader
from ruamel.yaml import YAML
from scipy.spatial.transform import Rotation

IMAGE_SCHEMA = """std_msgs/Header header
uint32 height
uint32 width
string encoding
uint8 is_bigendian
uint32 step
uint8[] data
================================================================================
MSG: std_msgs/Header
uint32 seq
time stamp
string frame_id
"""
RECTIFIED_TOPIC = "/camera/image_rect"


def header(raw):
    sec, ns = struct.unpack_from("<II", raw, 4)
    length = struct.unpack_from("<I", raw, 12)[0]
    return 16 + length, sec * 1_000_000_000 + ns


def decode_image(raw, compressed):
    at, _ = header(raw)
    if compressed:
        n = struct.unpack_from("<I", raw, at)[0]
        at += 4 + n
        length = struct.unpack_from("<I", raw, at)[0]
        pixels = np.frombuffer(raw, dtype=np.uint8, offset=at + 4, count=length)
        image = cv2.imdecode(pixels, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError("camera image cannot be decoded")
        return image
    height, width, length = struct.unpack_from("<III", raw, at)
    at += 12
    encoding = raw[at:at + length].decode()
    at += length + 1  # the uint8 endianness flag follows the encoding string
    step, size = struct.unpack_from("<II", raw, at)
    at += 8
    if encoding not in ["mono8", "8UC1"] or step < width or size != height * step:
        raise ValueError("expected a valid 8-bit monochrome camera image")
    return np.frombuffer(raw, np.uint8, count=size, offset=at).reshape(height, step)[:, :width]


def encode_image(original_header, image):
    height, width = image.shape
    return (original_header + struct.pack("<III", height, width, 5) + b"mono8" + b"\0"
            + struct.pack("<II", width, width * height) + image.tobytes())


def rectification(camera):
    if camera["camera_model"] != "pinhole" or camera["distortion_model"] != "equidistant":
        raise ValueError("expected the publisher's pinhole/equidistant camera model")
    width, height = camera["resolution"]
    fx, fy, cx, cy = camera["intrinsics"]
    original = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]], dtype=float)
    # A fixed 90-degree horizontal FoV crops the outer fisheye area while
    # retaining the original optical frame and image resolution.
    focal = width / 2
    pinhole = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1.]])
    distortion = np.array(camera["distortion_coeffs"], dtype=float)
    mx, my = cv2.fisheye.initUndistortRectifyMap(original, distortion, np.eye(3), pinhole,
                                              (width, height), cv2.CV_32FC1)
    valid = (mx >= 0) & (my >= 0) & (mx < width - 1) & (my < height - 1)
    if valid.mean() < 0.99:
        raise ValueError("rectified camera field of view has too many unsupported pixels")
    calibration = {"width": width, "height": height,
                   "intrinsics": [focal, focal, (width - 1) / 2, (height - 1) / 2],
                   "distortion": [0., 0., 0., 0.], "xi": 0.}
    return mx, my, calibration, float(valid.mean())


def transform(rotation, translation):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(rotation).as_matrix()
    result[:3, 3] = translation
    return result


def make_profiles(dataset, camera, lidar, mcap, base):
    profiles = json.loads(json.dumps(base))
    if dataset == "hilti2022":
        mounting = lidar["sensors"]["PandarXT-32"]["extrinsics"]
        t_body_lidar = transform(mounting["quaternion"], mounting["translation"])
        gravity = float(np.linalg.norm(lidar["sensors"]["imu"]["intrinsics"]["parameters"]["gravity"]))
        imu_topic, lidar_topic = "/alphasense/imu", "/hesai/pandar"
        t_body_reference = np.eye(4)
    elif dataset == "newer_college":
        mounting = lidar["os_sensor_to_as_imu"]
        t_body_lidar = transform(mounting["rotation"], mounting["translation"])
        mounting = lidar["as_imu_to_base"]
        t_body_reference = np.linalg.inv(transform(mounting["rotation"], mounting["translation"]))
        gravity = 9.80655  # norm of the gravity vector in the published calibration report
        imu_topic, lidar_topic = "/alphasense_driver_ros/imu", "/os_cloud_node/points"
    else:
        raise ValueError(dataset)
    inverse = np.linalg.inv(t_body_lidar)
    profiles["bag"] = str(mcap)
    # The profile is LiDAR + IMU only; the rectified camera stream is still
    # converted into the MCAP for other tools but never enters estimation.
    # Both publishers' camera/IMU calibration reports give these densities and
    # random walks. Actual IMU sample rate is measured by the Rust initializer.
    profiles["imu"] = {"topic": imu_topic, "gyro_noise_density": 0.019,
                       "accel_noise_density": 0.019, "gyro_bias_random_walk": 0.000266,
                       "accel_bias_random_walk": 0.0043, "gravity_m_s2": gravity}
    profiles["lidar"] = {"topic": lidar_topic,
                         "body_to_lidar": [*inverse[:3, 3].tolist(), *Rotation.from_matrix(inverse[:3, :3]).as_quat().tolist()],
                         "time_offset_s": 0., "min_range_m": 0.5, "max_range_m": 60.}
    return profiles, t_body_reference


def convert(bag, destination, camera_topic, imu_topic, lidar_topic, camera):
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "sensors.mcap"
    if output.exists() or (destination / "conversion.json").exists():
        raise FileExistsError("choose a fresh conversion destination")
    mx, my, calibration, valid = rectification(camera)
    counts, first, last = Counter(), {}, {}
    digest_in, digest_out = {}, {}
    selected = {camera_topic, imu_topic, lidar_topic}
    with Reader(bag) as reader:
        connections = [c for c in reader.connections if c.topic in selected]
        if {c.topic for c in connections} != selected:
            raise ValueError("bag is missing selected sensor topics")
        with output.open("xb") as stream:
            writer = Writer(stream, compression=CompressionType.ZSTD)
            writer.start(profile="ros1", library="boopatha external dataset preparation")
            channels = {}
            for c in connections:
                is_camera = c.topic == camera_topic
                if is_camera and c.msgtype not in ["sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"]:
                    raise ValueError("unsupported camera message type")
                name = "sensor_msgs/Image" if is_camera else c.msgtype.replace("/msg/", "/")
                definition = IMAGE_SCHEMA if is_camera else c.msgdef.data
                schema = writer.register_schema(name=name, encoding="ros1msg", data=definition.encode())
                channels[c.id] = writer.register_channel(topic=RECTIFIED_TOPIC if is_camera else c.topic,
                                                         message_encoding="ros1", schema_id=schema)
                digest_in[c.topic], digest_out[c.topic] = hashlib.sha256(), hashlib.sha256()
            for c, log_time, raw in reader.messages(connections=connections):
                at, stamp = header(raw)
                digest_in[c.topic].update(raw)
                converted = raw
                if c.topic == camera_topic:
                    image = decode_image(raw, c.msgtype.endswith("/CompressedImage"))
                    if image.shape != (calibration["height"], calibration["width"]):
                        raise ValueError("camera image shape disagrees with calibration")
                    rectified = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                    converted = encode_image(raw[:at], rectified)
                digest_out[c.topic].update(converted)
                writer.add_message(channel_id=channels[c.id], log_time=log_time,
                                   publish_time=stamp, data=converted, sequence=counts[c.topic])
                counts[c.topic] += 1
                first[c.topic] = min(first.get(c.topic, stamp), stamp)
                last[c.topic] = max(last.get(c.topic, stamp), stamp)
            writer.finish()
    for topic in [imu_topic, lidar_topic]:
        assert digest_in[topic].digest() == digest_out[topic].digest()
    with bag.open("rb") as source:
        bag_hash = hashlib.file_digest(source, "sha256").hexdigest()
    report = {"bag": str(bag), "bag_sha256": bag_hash, "mcap": str(output),
              "reference_used_for_estimation": False, "reference_in_sensor_mcap": False,
              "processing": "Selected cam0 rectified to a 90-degree pinhole view; raw IMU/LiDAR bytes and all header/log timestamps preserved",
              "rectified_calibration": calibration, "rectification_valid_fraction": valid,
              "topics": {topic: {"messages": counts[topic], "first_stamp_ns": first[topic],
                                  "last_stamp_ns": last[topic], "input_sha256": digest_in[topic].hexdigest(),
                                  "output_sha256": digest_out[topic].hexdigest()} for topic in selected}}
    (destination / "conversion.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["hilti2022", "newer_college"])
    parser.add_argument("bag", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--base-profile", type=Path, default=Path("config/ntu_viral_eee03_lio.json"))
    parser.add_argument("--profile-prefix", type=Path, required=True)
    args = parser.parse_args()
    yaml = YAML(typ="safe")
    camera = yaml.load((args.calibration / "camera.yaml").read_text())["cam0"]
    lidar = yaml.load((args.calibration / "lidar.yaml").read_text())
    base = json.loads(args.base_profile.read_text())
    profile, body_reference = make_profiles(args.dataset, camera, lidar, args.destination / "sensors.mcap", base)
    source_topic = camera["rostopic"] if args.dataset == "hilti2022" else camera["rostopic"] + "/compressed"
    result = convert(args.bag, args.destination, source_topic, profile["imu"]["topic"], profile["lidar"]["topic"], camera)
    path = args.profile_prefix.parent / f"{args.profile_prefix.name}_lio.json"
    with path.open("x") as target:
        target.write(json.dumps(profile, indent=2) + "\n")
    info = {"dataset": args.dataset, "T_body_reference": body_reference.tolist(),
            "reference_frame": "IMU" if args.dataset == "hilti2022" else "base",
            "calibration_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.calibration.glob("*.yaml")}}
    (args.destination / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
