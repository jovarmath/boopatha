import unittest

import numpy as np

from evaluate_ntu_viral import BODY_TO_PRISM, evaluate, prism_positions, rigid_alignment


class EvaluationTests(unittest.TestCase):
    def test_prism_rotates_about_body_origin(self):
        trajectory = np.array([[0, 0, 0, 0, 0, 0, 0, 1],
                               [1, 0, 0, 0, 0, 0, np.sqrt(0.5), np.sqrt(0.5)]])
        expected = np.array([BODY_TO_PRISM,
                             [-BODY_TO_PRISM[1], BODY_TO_PRISM[0], BODY_TO_PRISM[2]]])
        np.testing.assert_allclose(prism_positions(trajectory), expected, atol=1e-12)

    def test_rigid_fit_recovers_frame_and_does_not_fit_scale(self):
        rng = np.random.default_rng(8)
        points = rng.normal(size=(100, 3))
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        reference = points @ rotation.T + [3, -2, 5]
        r, t = rigid_alignment(points, reference)
        np.testing.assert_allclose(points @ r.T + t, reference, atol=1e-12)
        r, t = rigid_alignment(points * 2, reference)
        self.assertGreater(np.sqrt(np.mean((points * 2 @ r.T + t - reference) ** 2)), 0.5)

    def test_prefix_evaluation_exposes_drift_after_alignment(self):
        time = np.arange(0, 100, 0.05)
        xyz = np.column_stack([time * 0.1, np.sin(time / 5), np.cos(time / 7)])
        trajectory = np.column_stack([time, xyz, np.zeros((len(time), 3)), np.ones(len(time))])
        reference = np.column_stack([time, xyz + BODY_TO_PRISM])
        trajectory[time > 40, 1] += (time[time > 40] - 40) * 0.05
        result, _ = evaluate(trajectory, reference, 40)
        self.assertGreater(result["held_out"]["rmse_m"], 1.0)
        self.assertEqual(result["scale"], 1.0)

    def test_ten_hz_timestamp_jitter_does_not_drop_reference_pairs(self):
        time = np.arange(0, 100, 0.1)
        time += 0.0001 * np.sin(time)
        xyz = np.column_stack([time * 0.1, np.sin(time / 5), np.zeros(len(time))])
        trajectory = np.column_stack([time, xyz, np.zeros((len(time), 3)), np.ones(len(time))])
        gt_time = np.arange(0.025, 99.9, 0.05)
        gt_xyz = np.column_stack([gt_time * 0.1, np.sin(gt_time / 5), np.zeros(len(gt_time))])
        reference = np.column_stack([gt_time, gt_xyz + BODY_TO_PRISM])
        result, _ = evaluate(trajectory, reference, 40)
        self.assertEqual(result["full_ate"]["samples"], len(reference))
        self.assertLess(result["full_ate"]["rmse_m"], 0.001)


if __name__ == "__main__":
    unittest.main()
