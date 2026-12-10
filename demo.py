import argparse
import csv
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from simulation import MAX_LINEAR_SPEED, POSE_ALPHA, Gains, simulate, wrap
from trajectory import build_trajectory


TRAINING_ROUTES = {
    "offset_turns": ([(0, 0), (1.45, 0), (2.65, 0.9), (3.85, 0.25), (5.0, 0.4)], 10),
    "wide_bend": ([(0, 0), (1.5, 0.25), (2.75, 1.15), (3.2, 2.45), (4.6, 2.7)], 21),
}
TEST_ROUTE = [(0, 0), (1.5, 0.05), (2.5, 1.05), (2.3, 2.4), (3.35, 3.4), (4.85, 3.15)]
TEST_SEED = 39
BASELINE = Gains(2.0, 0.12, 0.45)


def score(metrics):
    normalized_time = metrics["duration_s"] / (metrics["route_length_m"] / MAX_LINEAR_SPEED)
    return (
        10 * metrics["path_progress_fraction"]
        + metrics["waypoints_reached"] / metrics["waypoint_count"]
        - 7 * metrics["mean_cross_track_error_m"]
        - 0.2 * normalized_time
        - metrics["speed_std_m_s"]
    )


def tune():
    routes = [(build_trajectory(route), seed) for route, seed in TRAINING_ROUTES.values()]
    grid = product((0.7, 1.4, 2.0), (0.0, 0.04, 0.12), (0.22, 0.32, 0.45))
    trials = []
    for settings in grid:
        gains = Gains(*settings)
        runs = [simulate(route, gains, seed)[0] for route, seed in routes]
        completed_count = sum(run["completed"] for run in runs)
        trials.append({
            **asdict(gains),
            "completed_tuning_routes": completed_count,
            "mean_tuning_score": sum(score(run) for run in runs) / len(runs),
        })
    trials.sort(key=lambda trial: (trial["completed_tuning_routes"], trial["mean_tuning_score"]), reverse=True)
    winner = trials[0]
    gains = Gains(winner["heading_kp"], winner["heading_kd"], winner["lookahead_m"])
    return gains, trials


def plot(output_dir, trajectory, runs):
    fig = Figure(figsize=(12, 8), layout="constrained")
    route_axis, error_axis, speed_axis, filter_axis = fig.subplots(2, 2).flat
    color_by_run = {"Baseline": "#a64c27", "Tuned": "#005e79"}

    route_axis.plot(*np.array(TEST_ROUTE).T, linestyle=":", linewidth=1.2, color="#666666", label="Waypoint chain")
    route_axis.plot(*trajectory.points.T, linestyle="--", linewidth=1.5, color="#24282e", label="Bézier reference")
    route_axis.scatter(*np.array(TEST_ROUTE).T, color="#24282e", s=18, zorder=5)
    for name in ("Baseline", "Tuned"):
        _, trace = runs[name]
        color = color_by_run[name]
        route_axis.plot(trace["x_m"], trace["y_m"], label=name, color=color)
        error_axis.plot(trace["time_s"], trace["cross_track_m"] * 100, label=name, color=color)
        speed_axis.plot(trace["time_s"], trace["speed_m_s"], label=name, color=color)
    _, tuned_trace = runs["Tuned"]
    time = tuned_trace["time_s"]
    raw_heading_error = wrap(tuned_trace["raw_heading_rad"] - tuned_trace["heading_rad"])
    filtered_heading_error = wrap(tuned_trace["estimated_heading_rad"] - tuned_trace["heading_rad"])
    filter_axis.plot(time, np.rad2deg(raw_heading_error), label="Raw observation", color="#6d7376", alpha=0.55)
    filter_axis.plot(time, np.rad2deg(filtered_heading_error), label="Filtered estimate", color="#005e79")

    route_axis.set(title="Held-out route and realized trajectories", xlabel="x (m)", ylabel="y (m)", aspect="equal")
    error_axis.set(title="Cross-track distance", xlabel="Time (s)", ylabel="Distance (cm)")
    speed_axis.set(title="Linear speed", xlabel="Time (s)", ylabel="Speed (m/s)")
    filter_axis.set(title="Heading estimate error on the tuned run", xlabel="Time (s)", ylabel="Estimate − true (deg)")
    for axis in (route_axis, error_axis, speed_axis, filter_axis):
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8, loc="best")
    fig.savefig(output_dir / "tracking_summary.png", dpi=150)


def save_trace(path, trace):
    np.savetxt(path, np.column_stack(list(trace.values())), delimiter=",", fmt="%.9f",
               header=",".join(trace), comments="")


def main():
    parser = argparse.ArgumentParser(description="Tune and compare a differential-drive AGV in simulation.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/demo"))
    args = parser.parse_args()
    tuned, trials = tune()
    trajectory = build_trajectory(TEST_ROUTE)
    runs = {
        "Baseline": simulate(trajectory, BASELINE, TEST_SEED),
        "Tuned": simulate(trajectory, tuned, TEST_SEED),
        "Tuned with raw pose": simulate(trajectory, tuned, TEST_SEED, alpha=0.0),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot(args.output_dir, trajectory, runs)
    save_trace(args.output_dir / "baseline_trace.csv", runs["Baseline"][1])
    save_trace(args.output_dir / "tuned_trace.csv", runs["Tuned"][1])
    save_trace(args.output_dir / "tuned_raw_trace.csv", runs["Tuned with raw pose"][1])
    waypoint_flags = np.zeros(len(trajectory.points), dtype=int)
    waypoint_flags[trajectory.waypoint_indices] = 1
    np.savetxt(
        args.output_dir / "reference.csv", np.column_stack((trajectory.points, waypoint_flags)),
        delimiter=",", fmt=["%.9f", "%.9f", "%d"], header="x_m,y_m,is_waypoint", comments="",
    )
    with (args.output_dir / "tuning_trials.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(trials[0]))
        writer.writeheader()
        writer.writerows(trials)
    report = {
        "simulation": "differential drive with synthetic pose noise",
        "tuning_routes": {name: {"waypoints_m": route, "seed": seed} for name, (route, seed) in TRAINING_ROUTES.items()},
        "held_out_route": {"waypoints_m": TEST_ROUTE, "seed": TEST_SEED, "bezier_tensions": trajectory.tensions.tolist()},
        "pose_filter_alpha": POSE_ALPHA,
        "tuning_trials": len(trials),
        "baseline_gains": asdict(BASELINE),
        "tuned_gains": asdict(tuned),
        "held_out_results": {name: metrics for name, (metrics, _) in runs.items()},
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, (metrics, _) in runs.items():
        print(
            f"{name}: completed={metrics['completed']}, "
            f"mean cross-track={metrics['mean_cross_track_error_m'] * 100:.2f} cm, "
            f"time={metrics['duration_s']:.1f} s, "
            f"waypoints={metrics['waypoints_reached']}/{metrics['waypoint_count']}"
        )
    print(f"Evaluated {len(trials)} settings. Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
