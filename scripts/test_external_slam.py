import struct
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from mcap.reader import make_reader
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_typestore

from prepare_external_slam import convert, decode_image, encode_image, make_profiles, rectification
from evaluate_external_slam import compare, reference_point_positions


def camera():
    return {"camera_model": "pinhole", "distortion_model": "equidistant",
            "resolution": [32, 32], "intrinsics": [12., 12.1, 15.5, 15.5],
            "distortion_coeffs": [-0.04, 0.002, 0., 0.], "T_cam_imu": np.eye(4).tolist(),
            "timeshift_cam_imu": 0.0018}


def ros_header():
    return struct.pack("<IIII", 7, 123, 456, 3) + b"cam"


class PreparationTests(unittest.TestCase):
    def test_rectified_rays_project_to_the_recorded_fisheye_pixels(self):
        source = camera()
        mx, my, pinhole, fraction = rectification(source)
        pixels = np.array([[2, 2], [16, 5], [29, 29], [7, 24]])
        fx, fy, cx, cy = pinhole["intrinsics"]
        rays = np.column_stack([(pixels[:, 0] - cx) / fx, (pixels[:, 1] - cy) / fy, np.ones(len(pixels))])
        fx, fy, cx, cy = source["intrinsics"]
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
        predicted, _ = cv2.fisheye.projectPoints(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), k, np.array(source["distortion_coeffs"]))
        observed = np.column_stack([mx[pixels[:, 1], pixels[:, 0]], my[pixels[:, 1], pixels[:, 0]]])
        np.testing.assert_allclose(observed, predicted[:, 0], atol=2e-6)
        self.assertGreater(fraction, 0.99)

    def test_monochrome_row_padding_and_compressed_images(self):
        image = np.arange(32 * 32, dtype=np.uint8).reshape(32, 32)
        padded = np.pad(image, ((0, 0), (0, 4)), constant_values=231)
        raw = ros_header() + struct.pack("<III", 32, 32, 5) + b"mono8\0" + struct.pack("<II", 36, 32 * 36) + padded.tobytes()
        np.testing.assert_array_equal(decode_image(raw, False), image)
        ok, png = cv2.imencode(".png", image)
        self.assertTrue(ok)
        raw = ros_header() + struct.pack("<I", 3) + b"png" + struct.pack("<I", len(png)) + png.tobytes()
        np.testing.assert_array_equal(decode_image(raw, True), image)

    def test_base_reference_and_lidar_transform_directions(self):
        cam = camera()
        cam["T_cam_imu"][0][3] = 0.1
        lidar = {"os_sensor_to_as_imu": {"translation": [-0.037, -0.008, -0.026], "rotation": [1., 0, 0, 0]},
                 "as_imu_to_base": {"translation": [0.038, -0.008, 0.065], "rotation": [1., 0, 0, 0]}}
        base = {"slam": {"imu_noise_scale": 0.1}}
        profile, reference = make_profiles("newer_college", cam, lidar, Path("test.mcap"), base)
        self.assertNotIn("camera", profile)
        self.assertEqual(profile["slam"], {"imu_noise_scale": 0.1})
        np.testing.assert_allclose(reference[:3, 3], [-0.038, -0.008, 0.065])
        np.testing.assert_allclose(profile["lidar"]["body_to_lidar"][:3], [0.037, -0.008, -0.026])

    def test_conversion_preserves_imu_cloud_bytes_and_timestamps(self):
        store = get_typestore(Stores.ROS1_NOETIC)
        image = np.arange(32 * 32, dtype=np.uint8).reshape(32, 32)
        # Standard ROS1 encodings; no estimator or reference trajectory is involved.
        imu = ros_header() + struct.pack("<37d", *([0.] * 37))
        cloud = ros_header() + struct.pack("<III", 1, 1, 0) + b"\0" + struct.pack("<III", 16, 16, 16) + struct.pack("<fffI", 1., 2., 3., 1234) + b"\1"
        raw_image = encode_image(ros_header(), image)
        originals = {"/imu": imu, "/points": cloud, "/cam": raw_image}
        log_times = {"/imu": 123_000_001_000, "/points": 123_000_002_000, "/cam": 123_000_003_000}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bag = root / "source.bag"
            with Writer(bag) as writer:
                for topic, kind in [("/imu", "Imu"), ("/points", "PointCloud2"), ("/cam", "Image")]:
                    connection = writer.add_connection(topic, "sensor_msgs/msg/" + kind, typestore=store)
                    writer.write(connection, log_times[topic], originals[topic])
            result = convert(bag, root / "converted", "/cam", "/imu", "/points", camera())
            with Path(result["mcap"]).open("rb") as stream:
                messages = list(make_reader(stream).iter_messages())
            self.assertEqual(len(messages), 3)
            for schema, channel, message in messages:
                original_topic = "/cam" if channel.topic == "/camera/image_rect" else channel.topic
                self.assertEqual(message.log_time, log_times[original_topic])
                self.assertEqual(message.publish_time, 123_000_000_456)
                if original_topic != "/cam":
                    self.assertEqual(message.data, originals[original_topic])
                else:
                    self.assertEqual(schema.name, "sensor_msgs/Image")
                    decoded = store.deserialize_ros1(message.data, "sensor_msgs/msg/Image")
                    self.assertEqual(decoded.header.seq, 7)
                    self.assertEqual(decoded.encoding, "mono8")
                    self.assertEqual((decoded.width, decoded.height), (32, 32))
                    self.assertEqual(decoded.step, 32)
            self.assertFalse(result["reference_in_sensor_mcap"])
            for topic in ["/imu", "/points"]:
                self.assertEqual(result["topics"][topic]["input_sha256"], result["topics"][topic]["output_sha256"])


class ReferenceEvaluationTests(unittest.TestCase):
    @staticmethod
    def trajectory():
        t = np.arange(0, 30, 0.05)
        q = np.column_stack([np.zeros((len(t), 2)), np.sin(0.1 * t), np.cos(0.1 * t)])
        p = np.column_stack([np.sin(t / 3), np.cos(t / 4), t * 0.1])
        return np.column_stack([t, p, q])

    def test_reference_origin_is_rotated_with_the_body_once(self):
        trace = self.trajectory()
        offset = [0.4, 0.2, 0.3]
        points = reference_point_positions(trace, offset)
        rotation = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        reference = np.column_stack([trace[:, 0], points @ rotation.T + [3, 4, 5]])
        result, _ = compare({"run": trace}, reference, offset, 10)
        self.assertLess(result["runs"]["run"]["full_ate"]["rmse_m"], 1e-10)
        self.assertLess(result["runs"]["run"]["later_flight"]["rmse_m"], 1e-10)
        wrong, _ = compare({"run": trace}, reference, [0, 0, 0], 10)
        self.assertGreater(wrong["runs"]["run"]["full_ate"]["rmse_m"], 0.01)

    def test_methods_are_scored_on_the_same_reference_positions(self):
        trace = self.trajectory()
        reference = trace[:, :4].copy()
        result, _ = compare({"full": trace, "cropped": trace[50:-50]}, reference, [0, 0, 0], 10)
        self.assertEqual(result["runs"]["full"]["full_ate"]["samples"], result["runs"]["cropped"]["full_ate"]["samples"])
        self.assertGreater(result["excluded_reference_samples"], 0)
        self.assertEqual(result["scale"], 1)
        self.assertLess(result["runs"]["full"]["full_ate"]["rmse_m"], 1e-10)

    def test_stationary_prefix_is_flagged_without_a_false_drift_score(self):
        trace = self.trajectory()
        trace[trace[:, 0] <= 5, 1:4] = 0
        reference = trace[:, :4].copy()
        result, _ = compare({"run": trace}, reference, [0, 0, 0], 5)
        self.assertIsNotNone(result["prefix_alignment_warning"])
        self.assertIsNone(result["runs"]["run"]["later_flight"])
        self.assertLess(result["runs"]["run"]["full_ate"]["rmse_m"], 1e-10)


if __name__ == "__main__":
    unittest.main()
