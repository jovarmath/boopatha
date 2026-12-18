#!/usr/bin/env python3
"""Score body trajectories against NTU VIRAL's tracked Leica prism.

Uses the published body-to-prism offset, interpolates the estimated prism
position at reference timestamps, and fits a rigid transform with scale fixed
to one. Reports both whole-trajectory aligned ATE and a separate held-out
error after fitting on a fixed prefix. Ground truth never enters estimation.
"""
import argparse
import json
from pathlib import Path

import numpy as np

BODY_TO_PRISM = np.array([-0.293656, -0.012288, -0.273095])


def prism_positions(trajectory):
    q = trajectory[:, 4:8]
    norms = np.linalg.norm(q, axis=1)
    if not np.isfinite(trajectory).all() or np.any(np.abs(norms - 1) > 1e-3):
        raise ValueError("trajectory must contain finite poses with unit quaternions")
    q = q / norms[:, None]
    v = np.broadcast_to(BODY_TO_PRISM, (len(q), 3))
    rotated = v + 2 * np.cross(q[:, :3], np.cross(q[:, :3], v) + q[:, 3, None] * v)
    return trajectory[:, 1:4] + rotated


def rigid_alignment(estimate, reference):
    p, q = estimate.mean(axis=0), reference.mean(axis=0)
    u, singular, vt = np.linalg.svd((estimate - p).T @ (reference - q))
    if singular[1] < 1e-8:
        raise ValueError("alignment requires motion in at least two directions")
    fix = np.diag([1, 1, np.linalg.det(vt.T @ u.T)])
    rotation = vt.T @ fix @ u.T
    return rotation, q - rotation @ p


def statistics(error):
    distance = np.linalg.norm(error, axis=1)
    return {
        "samples": len(error), "rmse_m": float(np.sqrt(np.mean(distance ** 2))),
        "median_m": float(np.median(distance)), "p95_m": float(np.percentile(distance, 95)),
        "max_m": float(distance.max()),
    }


def evaluate(trajectory, reference, prefix_s, max_interpolation_gap_s=0.15):
    if not np.isfinite(max_interpolation_gap_s) or max_interpolation_gap_s <= 0:
        raise ValueError("maximum interpolation gap must be finite and positive")
    if len(trajectory) < 2 or np.any(np.diff(trajectory[:, 0]) <= 0):
        raise ValueError("trajectory timestamps must be strictly increasing")
    if not np.isfinite(reference).all() or np.any(np.diff(reference[:, 0]) <= 0):
        raise ValueError("reference timestamps must be finite and strictly increasing")
    prism = prism_positions(trajectory)
    # Subtract a common origin before interpolation to retain timestamp precision.
    origin = trajectory[0, 0]
    tt, gt = trajectory[:, 0] - origin, reference[:, 0] - origin
    right = np.searchsorted(tt, gt, side="right")
    keep = (right > 0) & (right < len(tt))
    gt, ref, right = gt[keep], reference[keep, 1:4], right[keep]
    # The published FAST-LIO2 sample is at 10 Hz with gaps up to 120 ms.
    # A strict 100 ms cutoff silently dropped almost half its reference pairs.
    keep = tt[right] - tt[right - 1] <= max_interpolation_gap_s
    gt, ref, right = gt[keep], ref[keep], right[keep]
    alpha = (gt - tt[right - 1]) / (tt[right] - tt[right - 1])
    estimated = prism[right - 1] + alpha[:, None] * (prism[right] - prism[right - 1])
    training = gt <= prefix_s
    if training.sum() < 10 or (~training).sum() < 20:
        raise ValueError("insufficient reference overlap for prefix and held-out evaluation")
    rotation, offset = rigid_alignment(estimated, ref)
    aligned = estimated @ rotation.T + offset
    prefix_rotation, prefix_offset = rigid_alignment(estimated[training], ref[training])
    prefix_aligned = estimated @ prefix_rotation.T + prefix_offset
    result = {
        "trajectory_duration_s": float(tt[-1]), "reference_overlap_s": [float(gt[0]), float(gt[-1])],
        "body_to_prism_m": BODY_TO_PRISM.tolist(), "scale": 1.0,
        "max_interpolation_gap_s": max_interpolation_gap_s,
        "full_alignment": "SE(3) fit on all overlapping prism positions; fixed scale",
        "full_ate": statistics(aligned - ref),
        "prefix_alignment": "SE(3) fit on reference samples within prefix; fixed scale",
        "alignment_prefix_s": prefix_s, "alignment_samples": int(training.sum()),
        "held_out": statistics((prefix_aligned - ref)[~training]),
    }
    return result, (gt, ref, aligned, prefix_aligned)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--reference", type=Path, default=Path("data/ntu_viral/leica_reference.csv"))
    parser.add_argument("--prefix-s", type=float, default=60.0)
    parser.add_argument("--max-interpolation-gap-s", type=float, default=0.15)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    if args.output.exists() or (args.plot and args.plot.exists()):
        raise FileExistsError("choose fresh result/plot paths")
    reference = np.loadtxt(args.reference, delimiter=",", skiprows=1)
    report = {
        "dataset": "NTU VIRAL eee_03", "reference": str(args.reference),
        "reference_used_for_estimation": False,
        "protocol": "prism-offset compensated; no scale fitting; all runs share the same prefix",
        "runs": {},
    }
    plots = []
    for run in args.runs:
        trajectory = np.loadtxt(run / "trajectory.tum", comments="#")
        result, plot = evaluate(trajectory, reference, args.prefix_s, args.max_interpolation_gap_s)
        result["profile"] = json.loads((run / "profile.json").read_text())
        result["summary"] = json.loads((run / "slam_summary.json").read_text())
        result["manifest"] = json.loads((run / "run_manifest.json").read_text())
        report["runs"][run.name] = result
        plots.append((run.name, plot))
    runs = list(report["runs"].values())
    profiles = [result["profile"] for result in runs]
    report["comparison_controls"] = {
        "same_estimator_source": len({r["manifest"]["source_fingerprint"] for r in runs}) == 1,
        "same_recording": len({r["manifest"]["recording"] for r in runs}) == 1,
        "profiles_match": all(p == profiles[0] for p in profiles),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        _, (gt, ref, _, _) = plots[0]
        axes[0].plot(ref[:, 0], ref[:, 1], "k--", label="Leica prism", linewidth=1.5)
        for name, (gt, ref, aligned, prefix_aligned) in plots:
            axes[0].plot(aligned[:, 0], aligned[:, 1], label=name, alpha=0.85)
            axes[1].plot(gt, np.linalg.norm(prefix_aligned - ref, axis=1), label=name)
        axes[0].set(xlabel="Leica frame x (m)", ylabel="Leica frame y (m)", title="Prism trajectories (XY) · full rigid alignment")
        axes[0].set_aspect("equal", adjustable="datalim")
        axes[1].axvline(args.prefix_s, color="gray", linestyle="--", label="End of alignment prefix")
        axes[1].set(xlabel="Time since first estimated pose (s)", ylabel="Position error (m)", title="Prefix-aligned position error")
        for ax in axes:
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=160)
        plt.close(fig)
    print(json.dumps({name: {"full_ate": r["full_ate"], "held_out": r["held_out"]} for name, r in report["runs"].items()}, indent=2))


if __name__ == "__main__":
    main()
