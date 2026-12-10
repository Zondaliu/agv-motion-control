from dataclasses import dataclass

import numpy as np


@dataclass
class Trajectory:
    points: np.ndarray
    waypoint_indices: np.ndarray
    tensions: np.ndarray

    def __post_init__(self):
        self.starts = self.points[:-1]
        self.segments = np.diff(self.points, axis=0)
        self.lengths = np.linalg.norm(self.segments, axis=1)
        if np.any(self.lengths < 1e-10):
            raise ValueError("The sampled curve contains a zero-length segment.")
        self.arc_lengths = np.r_[0.0, np.cumsum(self.lengths)]
        self.length = self.arc_lengths[-1]

    def at(self, distance):
        return np.array([np.interp(distance, self.arc_lengths, axis) for axis in self.points.T])

    def project(self, point):
        offsets = point - self.starts
        fractions = np.einsum("ij,ij->i", offsets, self.segments) / self.lengths**2
        fractions = fractions.clip(0.0, 1.0)
        residuals = offsets - fractions[:, None] * self.segments
        distance_squared = np.einsum("ij,ij->i", residuals, residuals)
        nearest = np.argmin(distance_squared)
        progress = self.arc_lengths[nearest] + fractions[nearest] * self.lengths[nearest]
        return float(progress), float(np.sqrt(distance_squared[nearest]))


def build_trajectory(waypoints, samples_per_segment=20):
    """Interpolate route waypoints with the coursework's cubic Bézier construction."""
    nodes = np.asarray(waypoints, dtype=float)
    if nodes.ndim != 2 or nodes.shape[1] != 2 or len(nodes) < 2:
        raise ValueError("Provide at least two (x, y) waypoints.")
    if not np.isfinite(nodes).all() or np.any(np.linalg.norm(np.diff(nodes, axis=0), axis=1) < 1e-10):
        raise ValueError("Waypoints must be finite and consecutive nodes must differ.")
    if samples_per_segment < 2:
        raise ValueError("Use at least two sample intervals per curve.")

    parameters = np.linspace(0, 1, samples_per_segment + 1)[:, None]
    points = [nodes[:1]]
    tensions = []
    for index, (start, end) in enumerate(zip(nodes[:-1], nodes[1:])):
        previous = nodes[max(0, index - 1)]
        following = nodes[min(index + 2, len(nodes) - 1)]
        incoming, outgoing = start - previous, end - start
        if index == 0:
            angle = np.pi  # The original computation uses this for a missing incoming segment.
        else:
            cosine = np.dot(incoming, outgoing) / (np.linalg.norm(incoming) * np.linalg.norm(outgoing))
            angle = np.arccos(np.clip(cosine, -1.0, 1.0))
        tension = 0.2 + 0.2 * angle / np.pi
        control_1 = start + tension * (end - previous)
        control_2 = end - tension * (following - start)
        t = parameters
        curve = (
            (1 - t)**3 * start + 3 * (1 - t)**2 * t * control_1
            + 3 * (1 - t) * t**2 * control_2 + t**3 * end
        )
        points.append(curve[1:])
        tensions.append(tension)
    waypoint_indices = np.arange(len(nodes)) * samples_per_segment
    return Trajectory(np.vstack(points), waypoint_indices, np.array(tensions))
