from dataclasses import dataclass
from math import atan2, cos, hypot, pi, sin

import numpy as np


DT = 0.1
MAX_LINEAR_SPEED = 0.2
MAX_ANGULAR_SPEED = 0.5
MAX_LINEAR_ACCEL = 0.2
MAX_ANGULAR_ACCEL = 0.5
WAYPOINT_RADIUS = 0.10
STOP_RADIUS = 0.05
STOP_SPEED = 0.015
POSITION_NOISE = 0.018
HEADING_NOISE = 0.05
POSE_ALPHA = 0.85

TRACE_COLUMNS = (
    "time_s", "x_m", "y_m", "heading_rad", "raw_x_m", "raw_y_m", "raw_heading_rad",
    "estimated_x_m", "estimated_y_m", "estimated_heading_rad", "target_x_m", "target_y_m",
    "cross_track_m", "target_distance_m", "progress_m", "speed_m_s", "angular_speed_rad_s",
)


def wrap(angle):
    return (angle + pi) % (2 * pi) - pi


class PoseFilter:
    def __init__(self, alpha):
        self.alpha = alpha
        self.pose = None

    def update(self, observation):
        if self.pose is None:
            self.pose = observation.copy()
        else:
            delta = observation - self.pose
            delta[2] = wrap(delta[2])
            self.pose += (1 - self.alpha) * delta
        self.pose[2] = wrap(self.pose[2])
        return self.pose


@dataclass(frozen=True)
class Gains:
    heading_kp: float
    heading_kd: float
    lookahead_m: float


def simulate(trajectory, gains, seed, alpha=POSE_ALPHA):
    rng = np.random.default_rng(seed)
    estimator = PoseFilter(alpha)
    waypoints = trajectory.points[trajectory.waypoint_indices]
    goal = waypoints[-1]
    first_segment = trajectory.segments[0] / trajectory.lengths[0]
    lateral = np.array([-first_segment[1], first_segment[0]])
    pose = np.r_[waypoints[0] + 0.06 * lateral, atan2(first_segment[1], first_segment[0]) + 0.25]
    speed = angular_speed = 0.0
    last_error = None
    route_progress = 0.0
    reached = np.zeros(len(waypoints), dtype=bool)
    trace = []
    max_steps = int((2.3 * trajectory.length / MAX_LINEAR_SPEED + 12) / DT)

    for step in range(max_steps + 1):
        observation = pose + rng.normal(0.0, [POSITION_NOISE, POSITION_NOISE, HEADING_NOISE])
        observation[2] = wrap(observation[2])
        estimate = estimator.update(observation)
        estimated_progress, _ = trajectory.project(estimate[:2])
        route_progress = max(route_progress, estimated_progress)
        target = trajectory.at(route_progress + gains.lookahead_m)
        dx, dy = target - estimate[:2]
        estimated_distance = hypot(dx, dy)
        goal_distance = float(np.linalg.norm(pose[:2] - goal))
        progress, cross_track = trajectory.project(pose[:2])
        reached |= np.linalg.norm(waypoints - pose[:2], axis=1) <= WAYPOINT_RADIUS
        trace.append([
            step * DT, *pose, *observation, *estimate, *target,
            cross_track, np.linalg.norm(target - pose[:2]), progress, speed, angular_speed,
        ])
        complete = goal_distance <= STOP_RADIUS and speed <= STOP_SPEED and progress >= trajectory.length - WAYPOINT_RADIUS
        if complete or step == max_steps:
            break

        heading_error = wrap(atan2(dy, dx) - estimate[2])
        derivative = 0.0 if last_error is None else wrap(heading_error - last_error) / DT
        last_error = heading_error
        angular_command = np.clip(
            gains.heading_kp * heading_error + gains.heading_kd * derivative,
            -MAX_ANGULAR_SPEED, MAX_ANGULAR_SPEED,
        )
        speed_command = MAX_LINEAR_SPEED * max(0.0, cos(heading_error))**2
        if route_progress + gains.lookahead_m >= trajectory.length:
            speed_command = min(speed_command, 0.8 * estimated_distance)
            if estimated_distance < 0.035:
                speed_command = angular_command = 0.0

        speed += np.clip(speed_command - speed, -MAX_LINEAR_ACCEL * DT, MAX_LINEAR_ACCEL * DT)
        angular_speed += np.clip(
            angular_command - angular_speed, -MAX_ANGULAR_ACCEL * DT, MAX_ANGULAR_ACCEL * DT
        )
        middle_heading = pose[2] + angular_speed * DT / 2
        pose += [speed * DT * cos(middle_heading), speed * DT * sin(middle_heading), angular_speed * DT]
        pose[2] = wrap(pose[2])

    trace = dict(zip(TRACE_COLUMNS, np.array(trace).T))
    cross_track = trace["cross_track_m"]
    raw_position_error = np.hypot(trace["raw_x_m"] - trace["x_m"], trace["raw_y_m"] - trace["y_m"])
    filtered_position_error = np.hypot(trace["estimated_x_m"] - trace["x_m"], trace["estimated_y_m"] - trace["y_m"])
    metrics = {
        "completed": bool(complete),
        "duration_s": float(trace["time_s"][-1]),
        "route_length_m": float(trajectory.length),
        "path_progress_fraction": float(trace["progress_m"].max() / trajectory.length),
        "waypoints_reached": int(reached.sum()),
        "waypoint_count": len(waypoints),
        "final_position_error_m": goal_distance,
        "mean_cross_track_error_m": float(cross_track.mean()),
        "rms_cross_track_error_m": float(np.sqrt(np.mean(cross_track**2))),
        "mean_target_distance_m": float(trace["target_distance_m"].mean()),
        "mean_speed_m_s": float(trace["speed_m_s"].mean()),
        "speed_std_m_s": float(trace["speed_m_s"].std()),
        "raw_position_rmse_m": float(np.sqrt(np.mean(raw_position_error**2))),
        "filtered_position_rmse_m": float(np.sqrt(np.mean(filtered_position_error**2))),
    }
    return metrics, trace
