#!/usr/bin/env python3
"""Compare body trajectories at shared reference timestamps and metric scale."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_ntu_viral import rigid_alignment, statistics


def reference_point_positions(trajectory, body_offset):
    if not np.isfinite(trajectory).all():
        raise ValueError("trajectory must contain finite poses")
    q = trajectory[:, 4:8]
    norms = np.linalg.norm(q, axis=1)
    if np.any(np.abs(norms - 1) > 1e-3):
        raise ValueError("trajectory quaternions must be unit length")
    q = q / norms[:, None]
    v = np.broadcast_to(np.asarray(body_offset, dtype=float), (len(q), 3))
    rotated = v + 2 * np.cross(q[:, :3], np.cross(q[:, :3], v) + q[:, 3, None] * v)
    return trajectory[:, 1:4] + rotated


def sampled_positions(trajectory, reference, body_offset, origin, max_gap_s):
    if len(trajectory) < 2 or np.any(np.diff(trajectory[:, 0]) <= 0):
        raise ValueError("trajectory times must be strictly increasing")
    points = reference_point_positions(trajectory, body_offset)
    times, query = trajectory[:, 0] - origin, reference[:, 0] - origin
    right = np.searchsorted(times, query, side="right")
    indices = np.flatnonzero((right > 0) & (right < len(times)))
    right = right[indices]
    keep = times[right] - times[right - 1] <= max_gap_s
    indices, right = indices[keep], right[keep]
    alpha = (query[indices] - times[right - 1]) / (times[right] - times[right - 1])
    return indices, points[right - 1] + alpha[:, None] * (points[right] - points[right - 1])


def compare(trajectories, reference, body_offset, cutoff_timestamp_s, max_gap_s=0.15):
    if not np.isfinite(reference).all() or np.any(np.diff(reference[:, 0]) <= 0):
        raise ValueError("reference must have finite, strictly increasing timestamps")
    if not trajectories or not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("require trajectories and a positive interpolation gap")
    origin = min(trace[0, 0] for trace in trajectories.values())
    sampled = {name: sampled_positions(trace, reference, body_offset, origin, max_gap_s)
               for name, trace in trajectories.items()}
    common = np.arange(len(reference))
    for indices, _ in sampled.values():
        common = np.intersect1d(common, indices)
    if len(common) < 3:
        raise ValueError("insufficient common reference overlap")
    truth = reference[common, 1:4]
    time = reference[common, 0] - origin
    training = reference[common, 0] <= cutoff_timestamp_s
    warning = None
    if training.sum() < 10 or (~training).sum() < 20:
        warning = "Insufficient samples for prefix-aligned evaluation"
    else:
        spread = truth[training] - truth[training].mean(axis=0)
        singular = np.linalg.svd(spread, compute_uv=False)
        rms_spread = float(np.sqrt(np.mean(np.sum(spread ** 2, axis=1))))
        if singular[1] < 0.01 or rms_spread < 0.05:
            warning = "Prefix has insufficient motion to determine rigid alignment reliably"
    report = {
        "reference_samples_available": len(reference), "common_reference_samples": len(common),
        "excluded_reference_samples": len(reference) - len(common),
        "common_reference_timestamp_range_s": [float(reference[common[0], 0]), float(reference[common[-1], 0])],
        "scale": 1., "alignment": "rigid SE(3), no scale fitting",
        "body_to_reference_point_m": list(map(float, body_offset)),
        "maximum_interpolation_gap_s": max_gap_s,
        "prefix_cutoff_timestamp_s": cutoff_timestamp_s, "prefix_reference_samples": int(training.sum()),
        "prefix_alignment_warning": warning, "runs": {},
    }
    plots = {}
    for name, (indices, estimate) in sampled.items():
        estimate = estimate[np.searchsorted(indices, common)]
        rotation, translation = rigid_alignment(estimate, truth)
        aligned = estimate @ rotation.T + translation
        prefix_aligned = None
        later = None
        if warning is None:
            rotation, translation = rigid_alignment(estimate[training], truth[training])
            prefix_aligned = estimate @ rotation.T + translation
            later = statistics((prefix_aligned - truth)[~training])
        report["runs"][name] = {"full_ate": statistics(aligned - truth), "later_flight": later,
                                "reference_pairs_before_common_intersection": len(indices),
                                "trajectory_duration_s": float(trajectories[name][-1, 0] - trajectories[name][0, 0])}
        plots[name] = time, truth, aligned, prefix_aligned, training
    return report, plots


def load_reference(path, kind):
    if kind == "tum":
        return np.loadtxt(path, comments="#")[:, :4]
    values = np.loadtxt(path, delimiter=",", skiprows=1)
    return np.column_stack([values[:, 0] + values[:, 1] * 1e-9, values[:, 2:5]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--reference-format", choices=["tum", "sec_nsec_csv"], default="tum")
    parser.add_argument("--dataset-info", required=True, type=Path)
    parser.add_argument("--prefix-s", required=True, type=float)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("choose a fresh report path")
    reference = load_reference(args.reference, args.reference_format)
    offset = np.array(json.loads(args.dataset_info.read_text())["T_body_reference"])[:3, 3]
    trajectories = {run.name: np.loadtxt(run / "trajectory.tum") for run in args.runs}
    cutoff = min(trace[0, 0] for trace in trajectories.values()) + args.prefix_s
    report, _ = compare(trajectories, reference, offset, cutoff)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
